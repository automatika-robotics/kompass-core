"""
Check of the PathLengthAndClearanceObjective in the kompass-core OMPL planner.

Plans on a synthetic map (two staggered walls and a pillar) with the same
planner twice: once with the path length objective and once with the path
length and clearance objective, then plots the paths on one figure and
reports, for each path, its length, its real geometric clearance (distance to
the nearest obstacle point) and the clearance OMPL itself sees. The test
checks that both reach the goal and that the clearance objective keeps the
path further from the obstacles.

Run directly to open the plot window:
    python3 tests/test_ompl_clearance_objective.py [planner_id] [timeout] [trials]
"""

import os
import sys
import timeit
from typing import Dict, List, Tuple

import numpy as np
import pytest

from kompass_core.models import Robot, RobotGeometry, RobotType
from kompass_core.third_party.ompl.config import optimization_objectives
from kompass_core.third_party.ompl import planner as ompl_planner
from kompass_core.third_party.ompl.planner import OMPLGeometric, OMPLGeometricConfig

dir_name = os.path.dirname(os.path.abspath(__file__))

RESOLUTION = 0.05
WIDTH_M, HEIGHT_M = 10.0, 6.0
ROBOT_RADIUS = 0.2

START = (0.8, 1.0, 0.0)
GOAL = (9.2, 5.0, 0.0)

# Axis-aligned obstacle boxes (x_min, y_min, x_max, y_max) in meters
OBSTACLES = [
    (3.0, 0.0, 3.6, 3.8),  # wall from the bottom, gap above it
    (6.4, 2.2, 7.0, 6.0),  # wall from the top, gap below it
    (4.6, 2.6, 5.4, 3.4),  # pillar between the walls
]


def build_map() -> Tuple[Dict, np.ndarray, np.ndarray]:
    """
    Build the reference occupancy grid and its point cloud (one point per occupied cell)

    :return: Map metadata, occupancy grid (height x width), obstacle points (N x 3)
    """
    width = int(round(WIDTH_M / RESOLUTION))
    height = int(round(HEIGHT_M / RESOLUTION))
    grid = np.zeros((height, width), dtype=bool)

    # Border walls one cell thick
    grid[0, :] = grid[-1, :] = True
    grid[:, 0] = grid[:, -1] = True

    for x0, y0, x1, y1 in OBSTACLES:
        grid[
            int(round(y0 / RESOLUTION)) : int(round(y1 / RESOLUTION)),
            int(round(x0 / RESOLUTION)) : int(round(x1 / RESOLUTION)),
        ] = True

    rows, cols = np.nonzero(grid)
    points = np.column_stack(
        (
            (cols + 0.5) * RESOLUTION,
            (rows + 0.5) * RESOLUTION,
            np.full(cols.shape, 0.1),
        )
    )
    map_meta = {
        "resolution": RESOLUTION,
        "width": width,
        "height": height,
        "origin_x": 0.0,
        "origin_y": 0.0,
        "origin_yaw": 0.0,
    }
    return map_meta, grid, points


def path_to_xy(path) -> np.ndarray:
    """Interpolated path states as an (N x 2) array"""
    path.interpolate(400)
    return np.array([[s.getX(), s.getY()] for s in path.getStates()])


def min_clearance(xy: np.ndarray, obstacle_points: np.ndarray) -> float:
    """Smallest distance between the robot boundary and any obstacle point along the path"""
    diff = xy[:, None, :] - obstacle_points[None, :, :2]
    dists = np.sqrt((diff**2).sum(axis=-1)).min(axis=1)
    return float(dists.min() - ROBOT_RADIUS)


def make_robot() -> Robot:
    return Robot(
        robot_type=RobotType.DIFFERENTIAL_DRIVE,
        geometry_type=RobotGeometry.Type.CYLINDER,
        geometry_params=np.array([ROBOT_RADIUS, 0.4]),
    )


def make_planner(planner_id: str, **config) -> OMPLGeometric:
    """Planner on the reference map"""
    map_meta, _, points = build_map()
    planner = OMPLGeometric(
        robot=make_robot(),
        config=OMPLGeometricConfig(
            planner_id=planner_id, map_resolution=RESOLUTION, **config
        ),
        log_level="ERROR",
    )
    planner.set_map(points)
    planner.map_meta = map_meta
    return planner


def write_config(tmp_path, planner_id: str, objective: str = "PathLengthOptimizationObjective") -> str:
    """OMPL config file for OMPLGeometric.configure(root_name='test')"""
    path = tmp_path / "ompl.yaml"
    path.write_text(
        "test:\n"
        "  ompl:\n"
        "    planning_timeout: 1.0\n"
        f"    planner_id: '{planner_id}'\n"
        f"    optimization_objective: '{objective}'\n"
    )
    return str(path)


def ends_at(path, goal) -> bool:
    last = path.getState(path.getStateCount() - 1)
    return bool(np.hypot(last.getX() - goal[0], last.getY() - goal[1]) <= 2 * RESOLUTION)


def plan(
    objective: str, planner_id: str, timeout: float, trials: int, map_meta, points
) -> List[Dict]:
    """Plan `trials` times with one objective and collect results"""
    robot = Robot(
        robot_type=RobotType.DIFFERENTIAL_DRIVE,
        geometry_type=RobotGeometry.Type.CYLINDER,
        geometry_params=np.array([ROBOT_RADIUS, 0.4]),
    )
    config = OMPLGeometricConfig(
        planner_id=planner_id,
        planning_timeout=timeout,
        optimization_objective=objective,
        map_resolution=RESOLUTION,
    )
    planner = OMPLGeometric(robot=robot, config=config, log_level="ERROR")
    planner.set_map(points)

    results = []
    for _ in range(trials):
        planner.setup_problem(map_meta, *START, *GOAL)
        path = planner.solve()
        if path is None:
            results.append({"solved": False})
            continue
        ompl_cost = planner.path_cost
        ompl_clearance = path.clearance()
        length = path.length()
        xy = path_to_xy(path)
        results.append(
            {
                "solved": True,
                "reached_goal": bool(
                    np.hypot(xy[-1, 0] - GOAL[0], xy[-1, 1] - GOAL[1]) <= 2 * RESOLUTION
                ),
                "xy": xy,
                "length": length,
                "clearance": min_clearance(xy, points),
                "ompl_cost": ompl_cost,
                "ompl_clearance": ompl_clearance,
            }
        )
    return results


def summarize(name: str, results: List[Dict]):
    solved = [r for r in results if r["solved"]]
    print(f"\n=== {name}: {len(solved)}/{len(results)} solved")
    for i, r in enumerate(solved):
        print(
            f"  trial {i}: {'exact' if r['reached_goal'] else 'APPROXIMATE (goal not reached)'}  "
            f"length={r['length']:.2f} m  "
            f"min clearance (geometric)={r['clearance']:.3f} m  "
            f"OMPL path.clearance()={r['ompl_clearance']:.3f}  "
            f"OMPL cost={r['ompl_cost']:.3f}"
        )
    if solved:
        print(
            f"  mean: length={np.mean([r['length'] for r in solved]):.2f} m  "
            f"min clearance={np.mean([r['clearance'] for r in solved]):.3f} m"
        )


def plot(grid: np.ndarray, runs: Dict[str, List[Dict]], planner_id: str, out_file: str, show: bool):
    try:
        import matplotlib

        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib is not installed: no plot. To plot run 'pip install matplotlib'")
        return

    fig, ax = plt.subplots(figsize=(10, 6.5))
    extent = (0, WIDTH_M, 0, HEIGHT_M)
    ax.imshow(grid, origin="lower", extent=extent, cmap="Greys", interpolation="nearest")
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for color, (name, results) in zip(colors, runs.items()):
        solved = [r for r in results if r["solved"]]
        for i, r in enumerate(solved):
            label = (
                f"{name} (length {r['length']:.2f} m, min clearance {r['clearance']:.3f} m"
                f"{'' if r['reached_goal'] else ', GOAL NOT REACHED'})"
            )
            ax.plot(r["xy"][:, 0], r["xy"][:, 1], color=color, lw=2, alpha=0.85, label=label)
    ax.plot(*START[:2], "go", ms=9, label="start")
    ax.plot(*GOAL[:2], "r*", ms=13, label="goal")
    ax.set_xlim(0, WIDTH_M)
    ax.set_ylim(0, HEIGHT_M)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
    ax.set_title(f"{planner_id}: optimization objectives compared")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    fig.savefig(out_file, dpi=130)
    print(f"\nPlot saved to {out_file}")
    if show:
        plt.show()


def run(planner_id="ompl.geometric.RRTstar", timeout=3.0, trials=1, show=False):
    map_meta, grid, points = build_map()
    runs = {}
    for key in ("length", "length_and_clearance"):
        objective = optimization_objectives[key]
        runs[objective] = plan(objective, planner_id, timeout, trials, map_meta, points)
        summarize(objective, runs[objective])
    plot(
        grid,
        runs,
        planner_id,
        os.path.join(dir_name, "logs", "ompl_clearance_objective.png"),
        show,
    )
    return runs


def test_clearance_objective():
    runs = run(trials=3, timeout=1.0)
    for results in runs.values():
        assert all(r["solved"] and r["reached_goal"] for r in results)
    # Medians: one unlucky plan does not decide the comparison
    length_clearance = np.median(
        [r["clearance"] for r in runs[optimization_objectives["length"]]]
    )
    combined_clearance = np.median(
        [r["clearance"] for r in runs[optimization_objectives["length_and_clearance"]]]
    )
    # Path length paths touch the obstacle corners (0.02-0.03 m over 16 plans),
    # the combined objective keeps 0.21-0.30 m away
    assert combined_clearance > length_clearance + 0.1


def test_clearance_weight_default():
    config = OMPLGeometricConfig(
        optimization_objective=optimization_objectives["length_and_clearance"]
    )
    assert config.clearance_weight == 0.5


def test_exact_solution_flag():
    """A goal inside an obstacle can only be approached: the solution is approximate"""
    # RRT returns its closest approach to an unreachable goal (RRT-Connect returns nothing)
    planner = make_planner("ompl.geometric.RRT", planning_timeout=0.3)
    planner.setup_problem(planner.map_meta, *START, *GOAL)
    assert planner.solve() is not None and planner.is_exact_solution
    # Goal in the middle of the pillar
    planner.setup_problem(planner.map_meta, *START, 5.0, 3.0, 0.0)
    assert planner.solve() is not None
    assert not planner.is_exact_solution


def test_trrt_rejects_clearance_objective(tmp_path):
    with pytest.raises(ValueError, match="TRRT"):
        make_planner(
            "ompl.geometric.TRRT",
            optimization_objective=optimization_objectives["length_and_clearance"],
        )
    # TRRT with path length is fine
    make_planner("ompl.geometric.TRRT")


def test_failed_configure_keeps_planner(tmp_path):
    """configure() with an invalid file raises and leaves the planner as it was"""
    combined = optimization_objectives["length_and_clearance"]
    planner = make_planner(
        "ompl.geometric.RRTstar", planning_timeout=0.3, optimization_objective=combined
    )
    for planner_id, objective in [
        ("ompl.geometric.TRRT", combined),  # incompatible pair
        ("ompl.geometric.SST", combined),  # unsupported planner
        ("ompl.geometric.RRTstar", "MaximizeMinClearanceObjective"),  # removed objective
    ]:
        with pytest.raises(ValueError):
            planner.configure(
                write_config(tmp_path, planner_id, objective), root_name="test"
            )
        assert planner.planner_id == "ompl.geometric.RRTstar"
        assert planner._config.optimization_objective == combined
        assert planner._config.planning_timeout == 0.3
        assert type(planner.planner).__name__ == "RRTstar"
        planner.setup_problem(planner.map_meta, *START, *GOAL)
        path = planner.solve()
        assert path is not None and planner.is_exact_solution and ends_at(path, GOAL)


def test_configure_switches_planner_and_objective(tmp_path):
    planner = make_planner("ompl.geometric.RRTConnect", planning_timeout=0.3)
    combined = optimization_objectives["length_and_clearance"]
    planner.configure(
        write_config(tmp_path, "ompl.geometric.PRMstar", combined), root_name="test"
    )
    assert planner.planner_id == "ompl.geometric.PRMstar"
    assert type(planner.planner).__name__ == "PRMstar"
    assert planner._config.optimization_objective == combined
    assert planner._config.planning_timeout == 1.0
    planner.setup_problem(planner.map_meta, *START, *GOAL)
    path = planner.solve(stop_at_first_solution=True)
    assert path is not None and planner.is_exact_solution and ends_at(path, GOAL)


@pytest.mark.parametrize(
    "planner_id, warns",
    [
        ("ompl.geometric.RRTConnect", True),
        ("ompl.geometric.KPIECE1", True),
        ("ompl.geometric.LBTRRT", True),
        ("ompl.geometric.PRM", False),
        ("ompl.geometric.LazyPRM", False),
        ("ompl.geometric.RRTstar", False),
    ],
)
def test_non_optimizing_planner_warning(monkeypatch, planner_id, warns):
    # Recorded on the module logger itself: log capture depends on the pytest
    # plugins installed (ROS ones turn off propagation)
    warnings = []
    monkeypatch.setattr(ompl_planner.logger, "warning", warnings.append)
    make_planner(
        planner_id,
        optimization_objective=optimization_objectives["length_and_clearance"],
    )
    assert any("only uses it when shortening" in w for w in warnings) == warns


def test_stop_at_first_solution():
    """An optimizing planner returns its first path instead of using the whole timeout"""
    planner = make_planner(
        "ompl.geometric.RRTstar",
        planning_timeout=5.0,
        optimization_objective=optimization_objectives["length_and_clearance"],
    )
    planner.setup_problem(planner.map_meta, *START, *GOAL)
    t0 = timeit.default_timer()
    path = planner.solve(stop_at_first_solution=True)
    elapsed = timeit.default_timer() - t0
    assert path is not None and planner.is_exact_solution and ends_at(path, GOAL)
    assert elapsed < 2.0


def test_replanning_timeout():
    """solve(replan=True) plans within replanning_timeout, when it is set"""
    planner = make_planner(
        "ompl.geometric.RRTstar", planning_timeout=1.0, replanning_timeout=0.2
    )

    def timed_solve(**kwargs) -> float:
        planner.setup_problem(planner.map_meta, *START, *GOAL)
        t0 = timeit.default_timer()
        path = planner.solve(**kwargs)
        assert path is not None and planner.is_exact_solution and ends_at(path, GOAL)
        return timeit.default_timer() - t0

    # RRT* plans until the timeout
    assert 0.9 < timed_solve() < 1.5
    assert 0.15 < timed_solve(replan=True) < 0.6
    # Without a replanning timeout, replans get the planning timeout
    planner._config.replanning_timeout = None
    assert 0.9 < timed_solve(replan=True) < 1.5




@pytest.mark.parametrize("yaw", [4.95, -4.95, 3 * np.pi, 2 * np.pi + 0.3])
def test_start_and_goal_yaw_outside_pi(yaw):
    """A heading past +-pi (as 2 atan2(qz, qw) gives for qw < 0) is the same
    heading wrapped, not an invalid start or goal"""
    planner = make_planner("ompl.geometric.RRTConnect", planning_timeout=0.5)
    planner.setup_problem(planner.map_meta, START[0], START[1], yaw, GOAL[0], GOAL[1], yaw)
    path = planner.solve()
    assert path is not None and planner.is_exact_solution and ends_at(path, GOAL)

def test_configure_drops_previous_solution():
    """
    configure() keeps the OMPL setup and its problem definition, which ranks
    solutions by cost: a stale short path would beat the new one. The next plan
    must return a path to the new goal.
    """
    planner = make_planner("ompl.geometric.RRTConnect", planning_timeout=1.0)
    map_meta = planner.map_meta
    config_file = os.path.join(dir_name, "resources", "ompl", "testing_params.yaml")
    # 1.2 m straight path, cheaper than any path to GOAL. Not at the start's
    # heading: a best path as long as the start-goal distance collapses the
    # ellipse of OMPL's informed sampler, whose width can then be NaN (aarch64)
    near_goal = (2.0, 1.0, 1.0)
    for planner_id in ("ompl.geometric.EST", "ompl.geometric.RRTstar"):
        for stop_at_first_solution in (False, True):
            planner.setup_problem(map_meta, *START, *near_goal)
            assert planner.solve() is not None
            planner.configure(config_file, root_name="ompl_tester", planner_id=planner_id)
            planner.setup_problem(map_meta, *START, *GOAL)
            path = planner.solve(stop_at_first_solution=stop_at_first_solution)
            assert path is not None and planner.is_exact_solution and ends_at(path, GOAL)


def test_configure_keeps_rrtstar_sampling_defaults():
    """
    configure() used to force informed sampling on for RRT*. With a best path
    as long as the start-goal distance, OMPL's informed sampler can compute a
    NaN ellipse width (aarch64) and corrupt the tree.
    """
    planner = make_planner("ompl.geometric.RRTConnect")
    config_file = os.path.join(dir_name, "resources", "ompl", "testing_params.yaml")
    planner.configure(config_file, root_name="ompl_tester", planner_id="ompl.geometric.RRTstar")
    params = planner.planner_params
    assert params["informed_sampling"].getValue() == "0"
    assert params["ordered_sampling"].getValue() == "0"


def test_new_problem_drops_solution():
    """A new problem has no solution until it is solved"""
    planner = make_planner("ompl.geometric.RRTConnect", planning_timeout=1.0)
    planner.setup_problem(planner.map_meta, *START, *GOAL)
    assert planner.solve() is not None and planner.is_exact_solution
    planner.setup_problem(planner.map_meta, *START, *GOAL)
    assert planner._cpp_planner.get_solution() is None
    assert not planner.is_exact_solution
    assert planner.path_cost == 0.0


def test_path_cost_ignores_later_map():
    """
    path_cost is the cost the path was planned with. With the clearance
    objective, scoring it again on read would score the old path on a map set
    after solve(), and rebuild the distance map from points set_map may be
    rewriting from another thread.
    """
    planner = make_planner(
        "ompl.geometric.RRTConnect",
        planning_timeout=1.0,
        optimization_objective="PathLengthAndClearanceObjective",
    )
    planner.setup_problem(planner.map_meta, *START, *GOAL)
    path = planner.solve()
    assert path is not None
    cost = planner.path_cost
    assert cost > path.length()
    # A map with obstacles right on the path: its clearance would drop to 0
    xy = path_to_xy(path)
    planner.set_map(np.column_stack((xy, np.full(len(xy), 0.1))))
    assert planner.path_cost == cost


if __name__ == "__main__":
    args = sys.argv[1:]
    run(
        planner_id=args[0] if len(args) > 0 else "ompl.geometric.RRTstar",
        timeout=float(args[1]) if len(args) > 1 else 3.0,
        trials=int(args[2]) if len(args) > 2 else 1,
        show=os.environ.get("NO_SHOW") is None,
    )
