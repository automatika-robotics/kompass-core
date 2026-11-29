import logging
from copy import deepcopy
from typing import Callable, Optional, Dict

import numpy as np
from attrs import asdict, define, field, validators
from ...utils.common import BaseAttrs, base_validators

import omplpy as ompl
from ...models import Robot
from omplpy import base, geometric
from kompass_cpp.planning import OMPL2DGeometricPlanner

from .config import (
    CLEARANCE_INCOMPATIBLE_PLANNERS,
    OPTIMIZING_PLANNERS,
    create_config_class,
    initializePlanners,
    optimization_objectives,
)

logger = logging.getLogger(__name__)


@define
class OMPLGeometricConfig(BaseAttrs):
    """OMPL Geometric Setup Config."""

    planning_timeout: float = field(
        default=5.0, validator=base_validators.in_range(min_value=1e-6, max_value=1e6)
    )  # seconds

    # Planning time budget (seconds) of a replan: a new plan towards a goal that
    # already has a path, see OMPLGeometric.solve(replan=True). Optimizing
    # planners use their whole budget on every plan, so a shorter budget keeps
    # frequent replans cheap while the first plan towards a goal gets the full
    # planning_timeout. None: use planning_timeout
    replanning_timeout: Optional[float] = field(
        default=None,
        validator=validators.optional(
            base_validators.in_range(min_value=1e-6, max_value=1e6)
        ),
    )
    simplification_timeout: float = field(
        default=1.0, validator=base_validators.in_range(min_value=1e-6, max_value=1e6)
    )  # seconds
    goal_tolerance: float = field(
        default=1e-3, validator=base_validators.in_range(min_value=1e-9, max_value=1e3)
    )

    optimization_objective: str = field(
        default=optimization_objectives["length"],
        validator=base_validators.in_(list(optimization_objectives.values())),
    )

    planner_id: str = field(default="ompl.geometric.TRRT")

    optimization_objective_threshold: float = field(
        default=1.0, validator=base_validators.in_range(min_value=1e-9, max_value=1e3)
    )

    map_resolution: float = field(
        default=0.01, validator=base_validators.in_range(min_value=1e-9, max_value=1e9)
    )

    clearance_weight: float = field(
        default=0.5, validator=base_validators.in_range(min_value=0.0, max_value=1e3)
    )  # Weight of the clearance cost against the path length, used by the 'PathLengthAndClearanceObjective'


class OMPLGeometric:
    """OMPLGeometric."""

    def __init__(
        self,
        robot: Robot,
        log_level: str = "ERROR",
        use_fcl: bool = True,
        config: Optional[OMPLGeometricConfig] = None,
        config_file: Optional[str] = None,
    ):
        """
        Init Open Motion Planning Lib geometric handler

        :param use_fcl: To use collision checking with FCL, defaults to False
        :type use_fcl: bool, optional
        :param config: OMPL configuration
        :type config: OMPLGeometricConfig
        :param fcl_config: Collision checker configuration, defaults to None
        :type fcl_config: FCLConfig | None, optional
        :param map_3d: Planning space map (3D Point Cloud data), defaults to None
        :type map_3d: np.ndarray | None, optional
        """
        # Initialize available planners lists in ompl.geometric and ompl.control
        initializePlanners(log_level)

        self.solution = None

        self._robot = robot

        # Set default config if config is not provided
        if config:
            self._config = config
        else:
            self._config = OMPLGeometricConfig()

        self._use_fcl = use_fcl

        # Create SE2 state space for 2D planning
        self.state_space = base.SE2StateSpace()

        # Validity heck methods dict
        self._custom_validity_check: dict[str, Callable] = {}

        # Setup ompl
        self.available_planners = ompl.geometric.planners.getPlanners()

        # create a simple setup object
        self._ompl_setup = geometric.SimpleSetup(self.state_space)

        self._check_planner_objective(
            self._config.planner_id, self._config.optimization_objective
        )

        # Set the selected planner
        self._set_planner()

        # Setup Path Optimization Objective
        self._set_optimization_objective()

        # Last map given to the planner
        self._map_3d: Optional[np.ndarray] = None

        if config_file:
            self.configure(config_file)
        else:
            self._init_cpp_planner()

    def configure(
        self,
        config_file: str,
        root_name: Optional[str] = None,
        planner_id: Optional[str] = None,
    ):
        """
        Load config from a configuration file

        :param config_file: Path to file (yaml, json, toml)
        :type config_file: str
        :param root_name: Parent root name of the config in the file 'Parent.ompl' - config must be under 'ompl', defaults to None
        :type root_name: str | None, optional
        """
        if root_name:
            nested_root_name = root_name + ".ompl"
        else:
            nested_root_name = "ompl"
        # Load and check the new config on a copy: an invalid file raises and
        # leaves the planner as it was
        config = deepcopy(self._config)
        config.from_file(config_file, nested_root_name=nested_root_name)

        if not planner_id:
            planner_id = config.planner_id
        self._check_planner_supported(planner_id)
        config.planner_id = planner_id
        self._check_planner_objective(planner_id, config.optimization_objective)

        # configure the planner from file
        planner_name = planner_id.split(".")[-1]
        planner_config = self.available_planners[planner_id]
        planner_params = create_config_class(name=planner_name, conf=planner_config)()

        planner_params.from_file(config_file, nested_root_name + "." + planner_name)

        self._config = config
        self._set_planner(planner_params, planner_id)
        self._set_optimization_objective()

        # The C++ planner holds a copy of the OMPL setup, so it has to be rebuilt
        # for the new planner, objective and map resolution to take effect
        self._init_cpp_planner()

        self.start = False

    def _init_cpp_planner(self):
        """
        Create the C++ planner from the current OMPL setup and config
        """
        self._cpp_planner: Optional[OMPL2DGeometricPlanner] = OMPL2DGeometricPlanner(
            robot_shape=self._robot.geometry_type,
            robot_dimensions=self._robot.geometry_params,
            ompl_setup=self._ompl_setup,
            map_resolution=self._config.map_resolution,
        )
        if self._uses_clearance_objective:
            # Implemented in the C++ planner, which owns the clearance map
            self._cpp_planner.set_path_length_and_clearance_objective(
                clearance_weight=self._config.clearance_weight
            )
        # The new planner has an empty collision map, give it the last map back
        if self._map_3d is not None:
            self._cpp_planner.set_map(map_3d=self._map_3d)

    @property
    def _uses_clearance_objective(self) -> bool:
        return (
            self._config.optimization_objective
            == optimization_objectives["length_and_clearance"]
        )

    def _check_planner_supported(self, planner_id: str):
        """
        :raises ValueError: If the planner is not one of the supported planners
        """
        if planner_id not in self.available_planners:
            raise ValueError(
                f"Selected planner '{planner_id}' is not supported. Supported planners are: {list(self.available_planners.keys())}"
            )

    def set_map(self, map_3d: np.ndarray):
        """
        Set the map used for collision checking in the following planning problems. This rebuilds the collision map, so call it only when the map changes

        :param map_3d: 3D array for map PointCloud data
        :type map_3d: np.ndarray
        """
        self._cpp_planner.set_map(map_3d=map_3d)
        # Kept (not copied) to restore the map when the planner is reconfigured
        self._map_3d = map_3d

    @staticmethod
    def _check_planner_objective(planner_id: str, objective: str):
        """
        Check that the planner can plan with the objective

        :raises ValueError: A planner that cannot plan with the clearance objective (TRRT)
        """
        if (
            objective == optimization_objectives["length_and_clearance"]
            and planner_id in CLEARANCE_INCOMPATIBLE_PLANNERS
        ):
            raise ValueError(
                f"{planner_id} cannot plan with the {objective}: "
                "it rejects moves into states of higher cost, so it does not get through "
                "gaps between obstacles. Use an optimizing planner, e.g. "
                "ompl.geometric.RRTstar or ompl.geometric.PRMstar"
            )

    def _set_optimization_objective(self):
        """
        Set the path optimization objective from config
        """
        planner_id = self._config.planner_id
        self._check_planner_objective(planner_id, self._config.optimization_objective)
        if self._uses_clearance_objective and planner_id not in OPTIMIZING_PLANNERS:
            logger.warning(
                f"{planner_id} stops at its first path and only uses the "
                f"{self._config.optimization_objective} when shortening it: expect longer "
                "paths with little clearance gain. Use an optimizing planner, e.g. "
                "ompl.geometric.RRTstar or ompl.geometric.PRMstar"
            )
        space_info = self._ompl_setup.getSpaceInformation()
        if self._uses_clearance_objective:
            # The C++ planner replaces it with the clearance objective when
            # created (see _init_cpp_planner)
            optimization_objective = base.PathLengthOptimizationObjective(space_info)
        else:
            optimization_objective = getattr(
                base, self._config.optimization_objective
            )(space_info)
        self._ompl_setup.setOptimizationObjective(optimization_objective)

    @property
    def is_exact_solution(self) -> bool:
        """
        Whether the last solution reaches the goal. solve() also returns approximate solutions: a path to the state closest to the goal the planner could reach (goal unreachable, inside an obstacle, or not found within the planning timeout)

        :return: True if the last solve() found a path reaching the goal
        :rtype: bool
        """
        return self._cpp_planner.is_exact_solution()

    @property
    def path_cost(self) -> float:
        """
        Cost of the last solution under the configured optimization objective, computed when solve() returns, on the map the path was planned on. 0 if the last solve() failed

        :return: Path cost
        :rtype: float
        """
        return self._cpp_planner.get_cost()

    def setup_problem(
        self,
        map_meta_data: Dict,
        start_x: float,
        start_y: float,
        start_yaw: float,
        goal_x: float,
        goal_y: float,
        goal_yaw: float,
        map_3d: Optional[np.ndarray] = None,
    ):
        """
        Setup a new planning problem with a map, start and goal information

        :param map_meta_data: Global map meta data as a dictionary
        :type map_meta_data: Dict
        :param start_x: X-coordinates for start point on the map (m)
        :type start_x: float
        :param start_y: Y-coordinates for start point on the map (m)
        :type start_y: float
        :param start_yaw: Yaw-coordinates (rotation around z) for start point on the map (rad)
        :type start_yaw: float
        :param goal_x: X-coordinates for goal point on the map (m)
        :type goal_x: float
        :param goal_y: Y-coordinates for goal point on the map (m)
        :type goal_y: float
        :param goal_yaw: Yaw-coordinates (rotation around z) for goal point on the map (rad)
        :type goal_yaw: float
        :param map_3d: 3D array for map PointCloud data, rebuilds the collision map when given (see set_map). Defaults to None (plan on the map set last)
        :type map_3d: np.ndarray | None, optional

        :raises ValueError: If no map is given and none was set before
        """
        self._set_space_bounds(map_meta_data)
        if map_3d is not None:
            self.set_map(map_3d)
        elif self._map_3d is None:
            raise ValueError(
                "No map to plan on. Pass 'map_3d' or set the map first with 'set_map'"
            )
        self._cpp_planner.setup_problem(
            start_x=start_x,
            start_y=start_y,
            start_yaw=start_yaw,
            goal_x=goal_x,
            goal_y=goal_y,
            goal_yaw=goal_yaw,
        )

    @property
    def planner_params(self) -> Optional[ompl.base.ParamSet]:
        """
        Get the selected planner parameters

        :return: _description_
        :rtype: _type_
        """
        if hasattr(self, "planner"):
            return self.planner.params()
        return None

    @planner_params.setter
    def planner_params(self, config: BaseAttrs) -> None:
        """
        Set planner params from config class

        :param config: Planner parameters config
        :type config: BaseAttrs

        :raises AttributeError: If the planner is not selected yet
        """
        if not hasattr(self, "planner"):
            raise AttributeError(
                "Planner is not set yet. select a planner using set_planner before setting parameters"
            )
        params = self.planner.params()
        for key, value in asdict(config).items():
            # RRT* family: setting ordered sampling logs an OMPL error ("requires
            # either informed sampling or rejection sampling") even when turning
            # it off, so skip it when it is already off
            if (
                key == "ordered_sampling"
                and not value
                and params[key].getValue() in ("0", "false")
            ):
                continue
            params.setParam(key, str(value))

    @property
    def planner_id(self) -> str:
        """Get Planner Id.

        :rtype: str
        """
        return self._config.planner_id

    def _set_planner(
        self,
        planner_config: Optional[BaseAttrs] = None,
        planner_id: Optional[str] = None,
    ):
        """
        Set planning method to solve the problem

        :param planner_id: Planner ID name
        :type planner_id: str

        :raises ValueError: If planner_id is invalid
        :raises Exception: Any
        """
        try:
            if not planner_id:
                planner_id = self._config.planner_id

            else:
                self._config.planner_id = planner_id

            self._check_planner_supported(planner_id)

            self.planner = eval(
                "%s(self._ompl_setup.getSpaceInformation())" % planner_id
            )

            if planner_config:
                self.planner_params = planner_config

            self._ompl_setup.setPlanner(self.planner)

        except Exception:
            raise

    def _set_space_bounds(self, map_meta_data: Dict):
        """
        Set planning space bounds from map data

        :param map_meta_data: Map meta data
        :type map_meta_data: Dict
        """
        self._cpp_planner.set_space_bounds_from_map(
            origin_x=map_meta_data["origin_x"],
            origin_y=map_meta_data["origin_y"],
            width=map_meta_data["width"],
            height=map_meta_data["height"],
            resolution=map_meta_data["resolution"],
        )

    def solve(
        self, stop_at_first_solution: bool = False, replan: bool = False
    ) -> ompl.geometric.PathGeometric:
        """
        Solve the problem using a given planner

        :param stop_at_first_solution: Return as soon as a path reaching the goal is found, instead of letting optimizing planners improve it until the planning timeout, defaults to False
        :type stop_at_first_solution: bool, optional
        :param replan: Whether this is a new plan towards a goal that already has a path: plans within replanning_timeout instead of planning_timeout (when set), defaults to False
        :type replan: bool, optional

        :return: Solution (Path points) or None if no solution is found
        :rtype: ompl.geometric.PathGeometric
        """
        timeout = self._config.planning_timeout
        if replan and self._config.replanning_timeout is not None:
            timeout = self._config.replanning_timeout
        solved = self._cpp_planner.solve(timeout, stop_at_first_solution)

        if solved:
            self.solution = self._cpp_planner.get_solution()
            return self.solution
        return None
