#include "planning/ompl.h"
#include "utils/logger.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <ompl/base/OptimizationObjective.h>
#include <ompl/base/PlannerTerminationCondition.h>
#include <ompl/base/StateValidityChecker.h>
#include <ompl/base/goals/GoalState.h>
#include <ompl/base/objectives/PathLengthOptimizationObjective.h>
#include <ompl/config.h>
#include <ompl/geometric/PathSimplifier.h>

namespace Kompass {
namespace Planning {
namespace {
/**
 * @brief A goal reached by standing on it, whatever way the robot faces.
 *
 * The threshold OMPL checks a state against is a distance in the whole state
 * space, and SE(2) weights yaw at 0.5: with a threshold of one map cell the
 * heading would have to match within a tenth of a radian, which a sampling
 * planner rarely hits, so every solve would come back approximate. A 2D
 * navigation goal is a place, not a pose: arrival is judged on position, and
 * the heading at the end belongs to whoever drives the path.
 */
class PositionGoal : public ompl::base::GoalState {
public:
  using ompl::base::GoalState::GoalState;

  double distanceGoal(const ompl::base::State *state) const override {
    const auto *reached = state->as<ompl::base::SE2StateSpace::StateType>();
    const auto *wanted = getState()->as<ompl::base::SE2StateSpace::StateType>();
    return std::hypot(reached->getX() - wanted->getX(),
                      reached->getY() - wanted->getY());
  }
};

/**
 * @brief Validity checker that also tells OMPL how far a state is from the
 * nearest obstacle.
 *
 * A plain validity function gets wrapped by OMPL in a checker whose clearance
 * is always 0, which leaves every clearance based feature of OMPL
 * (PathGeometric::clearance, clearance based samplers and objectives) with
 * nothing to work with.
 */
class ClearanceValidityChecker : public ompl::base::StateValidityChecker {
public:
  ClearanceValidityChecker(const ompl::base::SpaceInformationPtr &si,
                           std::function<bool(const ompl::base::State *)> valid,
                           std::function<double(const ompl::base::State *)> clr)
      : ompl::base::StateValidityChecker(si), valid_(std::move(valid)),
        clearance_(std::move(clr)) {
    specs_.clearanceComputationType =
        ompl::base::StateValidityCheckerSpecs::EXACT;
  }

  bool isValid(const ompl::base::State *state) const override {
    return valid_(state);
  }

  double clearance(const ompl::base::State *state) const override {
    return clearance_(state);
  }

private:
  std::function<bool(const ompl::base::State *)> valid_;
  std::function<double(const ompl::base::State *)> clearance_;
};

/**
 * @brief Path length plus a clearance cost: the cost of a motion is its length
 * plus weight times the integral along it of 1 / (clearance + offset).
 *
 * One objective rather than OMPL's MultiOptimizationObjective of a length and
 * a clearance objective, for speed:
 * - the clearance integral is computed straight on the distance map, a lookup
 *   every map cell along the segment, instead of interpolating, allocating and
 *   checking OMPL states along it
 * - it gives the planners the path length estimates (straight line distance
 *   to the goal and between states). The clearance term only adds to the cost,
 *   so these never overestimate it and stay valid lower bounds. Without them
 *   (the MultiOptimizationObjective has none) BIT*, ABIT* and AIT* search
 *   blindly and check 10 to 30 times more states.
 */
class PathLengthAndClearanceObjective
    : public ompl::base::OptimizationObjective {
public:
  using Integral = std::function<double(double, double, double, double)>;
  using Clearance = std::function<double(double, double)>;

  PathLengthAndClearanceObjective(const ompl::base::SpaceInformationPtr &si,
                                  double weight, double offset,
                                  Integral integral, Clearance clearance)
      : ompl::base::OptimizationObjective(si), weight_(weight), offset_(offset),
        integral_(std::move(integral)), clearance_(std::move(clearance)) {
    description_ = "Path length and clearance";
    setCostToGoHeuristic(&ompl::base::goalRegionCostToGo);
  }

  ompl::base::Cost stateCost(const ompl::base::State *s) const override {
    const auto *se2 = s->as<ompl::base::SE2StateSpace::StateType>();
    return ompl::base::Cost(weight_ /
                            (clearance_(se2->getX(), se2->getY()) + offset_));
  }

  ompl::base::Cost motionCost(const ompl::base::State *s1,
                              const ompl::base::State *s2) const override {
    const auto *a = s1->as<ompl::base::SE2StateSpace::StateType>();
    const auto *b = s2->as<ompl::base::SE2StateSpace::StateType>();
    return ompl::base::Cost(
        si_->distance(s1, s2) +
        weight_ * integral_(a->getX(), a->getY(), b->getX(), b->getY()));
  }

  ompl::base::Cost
  motionCostHeuristic(const ompl::base::State *s1,
                      const ompl::base::State *s2) const override {
    return ompl::base::Cost(si_->distance(s1, s2));
  }

private:
  double weight_;
  double offset_;
  Integral integral_;
  Clearance clearance_;
};

/**
 * @brief 1D squared Euclidean distance transform of a sampled function
 * (Felzenszwalb & Huttenlocher, lower envelope of parabolas), in place.
 *
 * @param f Squared distances along the line, a large value for free cells
 * @param stride Step between consecutive samples in f
 */
void distanceTransform1D(float *f, const int n, const int stride,
                         std::vector<float> &out, std::vector<int> &v,
                         std::vector<float> &z) {
  const float inf = std::numeric_limits<float>::infinity();
  int k = 0;
  v[0] = 0;
  z[0] = -inf;
  z[1] = inf;
  for (int q = 1; q < n; ++q) {
    const float fq = f[q * stride] + float(q) * float(q);
    float s;
    while (true) {
      const int p = v[k];
      s = (fq - (f[p * stride] + float(p) * float(p))) / float(2 * (q - p));
      if (s > z[k]) {
        break;
      }
      --k;
    }
    ++k;
    v[k] = q;
    z[k] = s;
    z[k + 1] = inf;
  }
  k = 0;
  for (int q = 0; q < n; ++q) {
    while (z[k + 1] < float(q)) {
      ++k;
    }
    const float d = float(q - v[k]);
    out[q] = d * d + f[v[k] * stride];
  }
  for (int q = 0; q < n; ++q) {
    f[q * stride] = out[q];
  }
}
} // namespace
OMPL2DGeometricPlanner::OMPL2DGeometricPlanner(
    const CollisionChecker::ShapeType &robot_shape_type,
    const std::vector<float> &robot_dimensions,
    const ompl::geometric::SimpleSetup &setup, const float map_resolution) {
  setup_ = ompl::geometric::SimpleSetupPtr(
      std::make_shared<ompl::geometric::SimpleSetup>(setup));
  setup_->setStateValidityChecker(std::make_shared<ClearanceValidityChecker>(
      setup_->getSpaceInformation(),
      [this](const ompl::base::State *state) {
        return this->state_validity_checker(state);
      },
      [this](const ompl::base::State *state) {
        return this->state_clearance(state);
      }));
  collision_checker_ = std::make_shared<CollisionChecker>(
      robot_shape_type, robot_dimensions, Eigen::Vector3f(0.0, 0.0, 0.0),
      Eigen::Quaternionf(1.0, 0.0, 0.0, 0.0), map_resolution);
  goal_threshold_ = map_resolution;
  map_resolution_ = map_resolution;
  switch (robot_shape_type) {
  case CollisionChecker::ShapeType::BOX:
    // Full x and y extents
    outline_min_curvature_radius_ = 0.0;
    outline_is_box_ = true;
    outline_rotates_ = true;
    break;
  case CollisionChecker::ShapeType::ELLIPSOID: {
    // Semi-axes a >= b: the outline curves most at the ends of the long axis,
    // with radius b^2 / a
    const double a = std::max(robot_dimensions.at(0), robot_dimensions.at(1));
    const double b = std::min(robot_dimensions.at(0), robot_dimensions.at(1));
    outline_min_curvature_radius_ = a > 0.0 ? b * b / a : 0.0;
    outline_is_box_ = false;
    outline_rotates_ = a > b;
    break;
  }
  default:
    // Cylinder, sphere, capsule, cone: a circle of the radius, first
    outline_min_curvature_radius_ = robot_dimensions.at(0);
    outline_is_box_ = false;
    outline_rotates_ = false;
    break;
  }
}

OMPL2DGeometricPlanner::~OMPL2DGeometricPlanner() {}

void OMPL2DGeometricPlanner::setMap(Span<Path::Point> map_3d) {
  // The planning map is already in the world frame, and this checker is built
  // with an identity sensor mount, so an identity capture pose makes the
  // sensor frame coincide with the world frame. Passing it explicitly also
  // keeps the map off whatever pose the previous solve's validity checks left
  // behind in the checker.
  collision_checker_->updateSensorData(map_3d, Path::State());

  map_xy_.clear();
  map_xy_.reserve(map_3d.size());
  for (const auto &point : map_3d) {
    if (std::isfinite(point.x()) && std::isfinite(point.y()) &&
        std::isfinite(point.z())) {
      map_xy_.emplace_back(point.x(), point.y());
    }
  }
  distance_map_outdated_ = true;
}

void OMPL2DGeometricPlanner::setupProblem(double start_x, double start_y,
                                          double start_yaw, double goal_x,
                                          double goal_y, double goal_yaw,
                                          Span<Path::Point> map_3d) {
  setMap(map_3d);
  setupProblem(start_x, start_y, start_yaw, goal_x, goal_y, goal_yaw);
}

void OMPL2DGeometricPlanner::setupProblem(double start_x, double start_y,
                                          double start_yaw, double goal_x,
                                          double goal_y, double goal_yaw) {
  setup_->getProblemDefinition()->clearSolutionPaths();
  // The previous solution belongs to the previous problem
  gotSolution_ = false;
  exactSolution_ = false;
  solution_cost_ = 0.0f;
  // Check if solved before clearing, as clearing a planner that was never set
  // up is not safe in every planner
  if (solved_once_ && setup_->getPlanner()) {
    setup_->getPlanner()->clear();
  }
  ompl::base::ScopedState<ompl::base::SE2StateSpace> start(
      setup_->getStateSpace());
  ompl::base::ScopedState<ompl::base::SE2StateSpace> goal(
      setup_->getStateSpace());
  start->setX(start_x);
  start->setY(start_y);
  // SE2 only takes yaws within [-pi, pi] and rejects anything out of bound
  start->setYaw(std::remainder(start_yaw, 2.0 * M_PI));

  goal->setX(goal_x);
  goal->setY(goal_y);
  goal->setYaw(std::remainder(goal_yaw, 2.0 * M_PI));

  setup_->setStartState(start);
  auto goal_region =
      std::make_shared<PositionGoal>(setup_->getSpaceInformation());
  goal_region->setState(goal);
  goal_region->setThreshold(goal_threshold_);
  setup_->setGoal(goal_region);
}

void OMPL2DGeometricPlanner::setSpaceBoundsFromMap(const float origin_x,
                                                   const float origin_y,
                                                   const int width,
                                                   const int height,
                                                   const float resolution) {
  auto bounds = ompl::base::RealVectorBounds(2);
  bounds.setLow(0, origin_x);
  bounds.setLow(1, origin_y);
  bounds.setHigh(0, origin_x + float(resolution * width));
  bounds.setHigh(1, origin_y + float(resolution * height));
  setup_->getStateSpace()->as<ompl::base::SE2StateSpace>()->setBounds(bounds);
  // A plan is no more precise than one cell of the map it is planned on
  goal_threshold_ = resolution;
  // Rebuild the distance map only if the grid changes: the bounds are set
  // again for every planning problem, most often from the same map
  const std::array<float, 5> bounds_key{origin_x, origin_y, float(width),
                                        float(height), resolution};
  if (bounds_key != distance_map_bounds_key_) {
    distance_map_outdated_ = true;
    distance_map_bounds_key_ = bounds_key;
  }
  map_resolution_ = resolution;
  setMotionCheckResolution();
}

void OMPL2DGeometricPlanner::setMotionCheckResolution() {
  auto *space = setup_->getStateSpace()->as<ompl::base::SE2StateSpace>();
  // OMPL's default of a fixed fraction of the map size is too
  // coarse on large maps and needlessly fine on small ones.
  const double depth = 0.25 * map_resolution_;
  // Position, for a step s of the robot center
  // - a box (step shorter than its sides) is entered through one side at one
  //   check and through the other at the next: depth < s / (2 sqrt(2))
  // - a smooth outline, of curvature radius at least rho, leaves only the
  //   sagitta of its chord: depth < rho - sqrt(rho^2 - (s / 2)^2)
  // The largest step that one of the bounds allows keeps all of them.
  double position_step = (outline_is_box_ ? 2.0 * std::sqrt(2.0) : 2.0) * depth;
  const double rho = outline_min_curvature_radius_;
  if (rho > depth) {
    position_step = std::max(
        position_step, 2.0 * std::sqrt(2.0 * rho * depth - depth * depth));
  }
  // OMPL splits a motion into as many checks as the larger of the position and
  // rotation step counts, so one check can both move and turn the robot by a
  // full step: an outline that turns gets half of the budget for each
  const double share = outline_rotates_ ? 0.5 : 1.0;
  position_step *= share;
  // OMPL takes the step as a fraction of the extent, strictly inside (0, 1)
  const auto fraction = [](double step, double extent) {
    return std::clamp(step / extent, 1e-9, 1.0 - 1e-9);
  };
  auto position = space->getSubspace(0);
  position->setLongestValidSegmentFraction(
      fraction(position_step, position->getMaximumExtent()));
  auto rotation = space->getSubspace(1);
  double rotation_step = rotation->getMaximumExtent();
  if (outline_rotates_) {
    rotation_step = std::min(
        rotation_step,
        share * 2.0 * depth /
            std::max(double(collision_checker_->getRadius()), 1e-6));
  }
  rotation->setLongestValidSegmentFraction(
      fraction(rotation_step, rotation->getMaximumExtent()));
  // The segment lengths are computed from the fractions in setup()
  space->setup();
}

void OMPL2DGeometricPlanner::setPathLengthAndClearanceObjective(
    double clearance_weight, double clearance_offset) {
  setup_->setOptimizationObjective(
      std::make_shared<PathLengthAndClearanceObjective>(
          setup_->getSpaceInformation(), clearance_weight, clearance_offset,
          [this, clearance_offset](double x1, double y1, double x2, double y2) {
            return clearanceCostIntegral(x1, y1, x2, y2, clearance_offset);
          },
          [this](double x, double y) { return clearanceAt(x, y); }));
  objective_uses_clearance_ = true;
}

void OMPL2DGeometricPlanner::buildDistanceMap() {
  const auto &bounds =
      setup_->getStateSpace()->as<ompl::base::SE2StateSpace>()->getBounds();
  auto &dm = distance_map_;
  dm.resolution = map_resolution_;
  dm.origin_x = float(bounds.low[0]);
  dm.origin_y = float(bounds.low[1]);
  dm.width = std::max(
      1, int(std::ceil((bounds.high[0] - bounds.low[0]) / dm.resolution)));
  dm.height = std::max(
      1, int(std::ceil((bounds.high[1] - bounds.low[1]) / dm.resolution)));

  // Squared distance in cells: 0 on the map points, "far" everywhere else.
  // Finite, so the parabola intersections stay well defined
  const float far = 1e20f;
  dm.distances.assign(size_t(dm.width) * size_t(dm.height), far);
  for (const auto &point : map_xy_) {
    const int col = int(std::floor((point.x() - dm.origin_x) / dm.resolution));
    const int row = int(std::floor((point.y() - dm.origin_y) / dm.resolution));
    if (col >= 0 && col < dm.width && row >= 0 && row < dm.height) {
      dm.distances[size_t(row) * dm.width + col] = 0.0f;
    }
  }

  const int longest = std::max(dm.width, dm.height);
  std::vector<float> out(longest);
  std::vector<int> v(longest);
  std::vector<float> z(longest + 1);
  // Along the columns, then along the rows
  for (int col = 0; col < dm.width; ++col) {
    distanceTransform1D(dm.distances.data() + col, dm.height, dm.width, out, v,
                        z);
  }
  for (int row = 0; row < dm.height; ++row) {
    distanceTransform1D(dm.distances.data() + size_t(row) * dm.width, dm.width,
                        1, out, v, z);
  }
  for (auto &d : dm.distances) {
    d = std::sqrt(d) * dm.resolution;
  }
  distance_map_outdated_ = false;
}

bool OMPL2DGeometricPlanner::solve(double planning_timeout,
                                   bool stop_at_first_solution) {
  gotSolution_ = false;
  exactSolution_ = false;
  solution_cost_ = 0.0f;
  // Set up before the clock starts: the planning timeout is for planning only
  if (objective_uses_clearance_ && distance_map_outdated_) {
    buildDistanceMap();
  }
  setup_->setup();
  // Only now is the planner set up, and safe to clear for the next problem
  solved_once_ = true;

  auto termination =
      ompl::base::timedPlannerTerminationCondition(planning_timeout);
  const auto objective = setup_->getOptimizationObjective();
  // Puts the objective's cost threshold back however solve() returns, so a
  // throwing solve cannot leave later solves stopping at their first path
  struct CostThresholdGuard {
    ompl::base::OptimizationObjectivePtr objective;
    ompl::base::Cost threshold;
    ~CostThresholdGuard() {
      if (objective) {
        objective->setCostThreshold(threshold);
      }
    }
  } threshold_guard{objective, objective ? objective->getCostThreshold()
                                         : ompl::base::Cost()};
  if (stop_at_first_solution) {
    // Optimizing planners otherwise keep improving the path until the timeout.
    // They stop once their best path satisfies the objective, and any path
    // satisfies a threshold at the objective's infinite cost. Planners that
    // report solutions while running also stop on the exact solution.
    if (objective) {
      objective->setCostThreshold(objective->infiniteCost());
    }
    termination = ompl::base::plannerOrTerminationCondition(
        termination, ompl::base::exactSolnPlannerTerminationCondition(
                         setup_->getProblemDefinition()));
  }
  auto state = setup_->solve(termination);
  exactSolution_ = state == ompl::base::PlannerStatus::EXACT_SOLUTION;
  if (state == ompl::base::PlannerStatus::APPROXIMATE_SOLUTION or
      state == ompl::base::PlannerStatus::EXACT_SOLUTION) {
    gotSolution_ = true;
    if (!exactSolution_) {
      LOG_WARNING("OMPL planner found only an approximate solution: the path "
                  "does not reach the goal (",
                  setup_->getProblemDefinition()->getSolutionDifference(),
                  " m short)");
    }
    simplifySolution();
    if (exactSolution_) {
      endOnGoal();
    }
    // Scored now, on the map it was planned on
    solution_cost_ = float(setup_->getSolutionPath()
                               .cost(setup_->getOptimizationObjective())
                               .value());
  } else {
    LOG_ERROR("OMPL planner failed to find path, status = ", state.asString());
  }
  return gotSolution_;
}

void OMPL2DGeometricPlanner::endOnGoal() {
  // A solution only has to end within goal_threshold_ of the goal, and an
  // optimizing planner often ends on a tree node short of it.
  auto &path = setup_->getSolutionPath();
  if (path.getStateCount() == 0) {
    return;
  }
  const auto *goal =
      std::dynamic_pointer_cast<ompl::base::GoalState>(setup_->getGoal()).get();
  if (!goal) {
    return;
  }
  const auto *wanted =
      goal->getState()->as<ompl::base::SE2StateSpace::StateType>();
  const auto *last = path.getState(path.getStateCount() - 1)
                         ->as<ompl::base::SE2StateSpace::StateType>();
  if (std::hypot(last->getX() - wanted->getX(), last->getY() - wanted->getY()) <
      1e-6) {
    return;
  }
  // The goal position, keeping the heading the path arrives with: the goal
  // is a place, not a pose (see PositionGoal)
  ompl::base::ScopedState<ompl::base::SE2StateSpace> end(
      setup_->getStateSpace());
  end->setX(wanted->getX());
  end->setY(wanted->getY());
  end->setYaw(last->getYaw());
  const auto si = setup_->getSpaceInformation();
  // Move the last state onto the goal when the motion to it stays free
  const size_t count = path.getStateCount();
  if (count >= 2 && si->checkMotion(path.getState(count - 2), end.get())) {
    si->copyState(path.getState(count - 1), end.get());
  } else if (si->checkMotion(last, end.get())) {
    path.append(end.get());
  }
}

void OMPL2DGeometricPlanner::simplifySolution() {
  const auto objective = setup_->getOptimizationObjective();
  if (!objective ||
      std::dynamic_pointer_cast<ompl::base::PathLengthOptimizationObjective>(
          objective)) {
    // Full simplification: shortest path within the free space
    setup_->simplifySolution();
    return;
  }
  // NOTE: The full simplification also removes vertices and smooths the path as long
  // as it stays collision free, regardless of the objective: with a clearance
  // objective it pulls the path straight back against the obstacles. Only the
  // shortcutting compares costs with the objective, so keep only that.
  ompl::geometric::PathSimplifier simplifier(setup_->getSpaceInformation(),
                                             setup_->getGoal(), objective);
  // Same random partial shortcutting in every version, renamed in OMPL 1.7
  // (which added the deterministic ropeShortcutPath next to it)
#if OMPL_VERSION_VALUE >= 1007000
  simplifier.partialShortcutPath(setup_->getSolutionPath());
#else
  simplifier.shortcutPath(setup_->getSolutionPath());
#endif
}

std::optional<ompl::geometric::PathGeometric>
OMPL2DGeometricPlanner::getPath() const {
  if (gotSolution_) {
    return setup_->getSolutionPath();
  }
  return std::nullopt;
}

float OMPL2DGeometricPlanner::getCost() const {
  return gotSolution_ ? solution_cost_ : 0.0f;
}

bool OMPL2DGeometricPlanner::state_validity_checker(
    const ompl::base::State *state) {
  bool is_state_valid = setup_->getSpaceInformation()->satisfiesBounds(state);
  auto se2_state = state->as<ompl::base::SE2StateSpace::StateType>();
  double x = se2_state->getX();
  double y = se2_state->getY();
  double yaw = se2_state->getYaw();

  collision_checker_->updateState(x, y, yaw);
  return is_state_valid and not collision_checker_->checkCollisions();
}

double OMPL2DGeometricPlanner::state_clearance(const ompl::base::State *state) {
  const auto *se2_state = state->as<ompl::base::SE2StateSpace::StateType>();
  return clearanceAt(se2_state->getX(), se2_state->getY());
}

double OMPL2DGeometricPlanner::clearanceAt(double x, double y) {
  if (distance_map_outdated_) {
    buildDistanceMap();
  }
  const auto &dm = distance_map_;
  const int col = int(std::floor((x - dm.origin_x) / dm.resolution));
  const int row = int(std::floor((y - dm.origin_y) / dm.resolution));
  if (col < 0 || col >= dm.width || row < 0 || row >= dm.height) {
    return 0.0;
  }
  // Distance from the robot center to the nearest map point, less the radius
  // of the circle around the robot footprint: a lower bound on the distance
  // between the robot body and the map, 0 when touching
  const float center_distance = dm.distances[size_t(row) * dm.width + col];
  return std::max(0.0f, center_distance - collision_checker_->getRadius());
}

double OMPL2DGeometricPlanner::clearanceCostIntegral(double x1, double y1,
                                                     double x2, double y2,
                                                     double clearance_offset) {
  const double length = std::hypot(x2 - x1, y2 - y1);
  if (length <= 0.0) {
    return 0.0;
  }
  // NOTE: Trapezoidal rule with adaptive steps. The clearance changes by at most the
  // distance travelled, so a step of a fraction of (clearance + offset)
  // bounds the change of the cost 1 / (clearance + offset) along it: long
  // steps far from obstacles, one map cell (the finest detail of the distance
  // map) close to them. Sampling every cell everywhere took hundreds of
  // lookups per motion for the long motions planners try on large maps (RRT*
  // tries motions of a fifth of the map size), each a cache miss on a large
  // distance map. At most kMaxSteps steps per motion: a long motion is
  // rarely kept as it is, it gets rewired or shortcut, and its cost only has
  // to rank it against the alternatives.
  constexpr double kStepFraction = 0.2;
  constexpr double kMaxSteps = 16.0;
  const double min_step = std::max(double(map_resolution_), length / kMaxSteps);
  const double dx = (x2 - x1) / length;
  const double dy = (y2 - y1) / length;
  double s = 0.0;
  double cost = 1.0 / (clearanceAt(x1, y1) + clearance_offset);
  double sum = 0.0;
  while (s < length) {
    const double step =
        std::min(length - s, std::max(min_step, kStepFraction / cost));
    s += step;
    const double next_cost =
        1.0 / (clearanceAt(x1 + s * dx, y1 + s * dy) + clearance_offset);
    sum += 0.5 * (cost + next_cost) * step;
    cost = next_cost;
  }
  return sum;
}
} // namespace Planning

} // namespace Kompass
