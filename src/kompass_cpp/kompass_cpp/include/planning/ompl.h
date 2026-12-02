#pragma once

#include "datatypes/span.h"
#include "utils/collision_check.h"
#include <array>
#include <fcl/fcl.h>
#include <ompl/base/Cost.h>
#include <ompl/base/Planner.h>
#include <ompl/base/PlannerStatus.h>
#include <ompl/base/SpaceInformation.h>
#include <ompl/base/spaces/SE2StateSpace.h>
#include <ompl/geometric/PathGeometric.h>
#include <ompl/geometric/SimpleSetup.h>
#include <optional>

namespace Kompass {

namespace Planning {

class OMPL2DGeometricPlanner {
public:
  OMPL2DGeometricPlanner(const CollisionChecker::ShapeType &robot_shape_type,
                         const std::vector<float> &robot_dimensions,
                         const ompl::geometric::SimpleSetup &setup,
                         const float map_resolution = 0.01);
  ~OMPL2DGeometricPlanner();

  /**
   * @brief Set the map used for collision checking. Rebuilds the collision
   * octree, so call it only when the map changes.
   *
   * @param map_3d Map PointCloud in the world frame.
   */
  void setMap(Span<Path::Point> map_3d);

  /**
   * @brief Setup OMPL planning problem on the last map set with setMap
   *
   * @param start_x
   * @param start_y
   * @param start_yaw
   * @param goal_x
   * @param goal_y
   * @param goal_yaw
   */
  void setupProblem(double start_x, double start_y, double start_yaw,
                    double goal_x, double goal_y, double goal_yaw);

  /**
   * @brief Setup OMPL planning problem with a new map
   *
   * @param start_x
   * @param start_y
   * @param start_yaw
   * @param goal_x
   * @param goal_y
   * @param goal_yaw
   * @param map_3d Map PointCloud in the world frame.
   */
  void setupProblem(double start_x, double start_y, double start_yaw,
                    double goal_x, double goal_y, double goal_yaw,
                    Span<Path::Point> map_3d);
  /**
   * @brief Solve the planning problem
   *
   * @param planning_timeout Planning time budget (s)
   * @param stop_at_first_solution Return as soon as a path reaching the goal
   * is found, instead of letting optimizing planners improve it until the
   * timeout
   * @return true
   * @return false
   */
  bool solve(double planning_timeout, bool stop_at_first_solution = false);

  /**
   * @brief Plan with the path length plus a clearance cost: the cost of a path
   * is its length plus clearance_weight times the integral along it of
   * 1 / (clearance + clearance_offset), the clearance being the distance (m)
   * between the robot and the nearest obstacle.
   * Use with an optimizing planner (RRTstar, PRMstar, BITstar, ...): the others
   * stop at their first path and only see the objective when shortening it.
   *
   * @param clearance_weight Weight of the clearance cost against the length
   * @param clearance_offset Added to the clearance so the cost per meter stays
   * finite at zero clearance (at most 1 / clearance_offset)
   */
  void setPathLengthAndClearanceObjective(double clearance_weight,
                                          double clearance_offset = 0.05);

  /**
   * @brief Whether the last solution reaches the goal.
   */
  bool isExactSolution() const { return gotSolution_ && exactSolution_; }

  /**
   * @brief Get the Path object
   *
   * @return std::optional<ompl::geometric::PathGeometric>
   */
  std::optional<ompl::geometric::PathGeometric> getPath() const;

  /**
   * @brief Cost of the last solution under the optimization objective, as
   * scored at the end of solve() on the map it was planned on (0 without a
   * solution)
   *
   * @return float
   */
  float getCost() const;

  /**
   * @brief Set the Space Bounds From Map object
   *
   * @param origin_x
   * @param origin_y
   * @param width
   * @param height
   * @param resolution
   */
  void setSpaceBoundsFromMap(const float origin_x, const float origin_y,
                             const int width, const int height,
                             const float resolution);

private:
  bool gotSolution_ = false;
  bool exactSolution_ = false;
  float solution_cost_ = 0.0f; // cost of the last solution, set by solve()

  bool solved_once_ = false; //  planner was asked to solve at least once
                             //  before, so it is set up and safe to clear

  bool objective_uses_clearance_ = false;
  ompl::geometric::SimpleSetupPtr setup_;
  std::shared_ptr<CollisionChecker> collision_checker_;

  double goal_threshold_; // How close a state has to be to the goal to count as
                          // reached, used to evaluate approximate solutions.

  // Params used to decide how far apart the collision checks along each motion
  // can be (for setMotionCheckResolution)
  double outline_min_curvature_radius_; // Footprint outline, for the spacing of
                                        // motion collision checks
  bool outline_is_box_;
  bool outline_rotates_;

  /**
   * @brief Set how often motions are checked for collisions: OMPL's default is
   * 1 % of the planning space extent, 0.7 m on a 60x40 m map, which lets
   * paths cut obstacle corners between two checks on large maps
   */
  void setMotionCheckResolution();

  /**
   * @brief Resolution (m) of the global map, sets the cell size of the
   * distance map.
   */
  float map_resolution_;

  /**
   * @brief 2D distance map used for clearance queries: for every cell of the
   * planning space, the distance (m) from its center to the nearest map point.
   * Built once on the first
   * clearance query after the map or the space bounds change.
   * Planning with an objective without clearance never constructs it.
   */
  struct DistanceMap {
    std::vector<float> distances;
    float origin_x = 0.0f;
    float origin_y = 0.0f;
    float resolution = 0.0f;
    int width = 0;
    int height = 0;
  } distance_map_;
  bool distance_map_outdated_ = true;

  std::array<float, 5>
      distance_map_bounds_key_{}; // Map bounds (origin x, y, width, height,
                                  // resolution) last set

  std::vector<Eigen::Vector2f>
      map_xy_; // 2D global positions of the map points, kept to build the
               // distance map

  /**
   * @brief Build the distance map from the map points over the space bounds
   */
  void buildDistanceMap();

  /**
   * @brief State validity checking function (uses collision checker)
   *
   * @param state
   * @return true
   * @return false
   */
  bool state_validity_checker(const ompl::base::State *state);

  /**
   * @brief Simplify the solution path without undoing the objective: full
   * simplification for the path length objective, shortcutting only (the step
   * that compares costs with the objective) for any other
   */
  void simplifySolution();

  /**
   * @brief End an exact solution on the goal position when it stops short of
   * it within the goal threshold, if that last motion is collision free
   */
  void endOnGoal();

  /**
   * @brief Distance from the robot at a state to the nearest obstacle in the
   * map (uses collision checker), 0 when in collision
   *
   * @param state
   * @return double
   */
  double state_clearance(const ompl::base::State *state);

  /**
   * @brief Distance from the robot centered at (x, y) to the nearest obstacle
   * in the map, less the robot radius, 0 when touching or off the map
   */
  double clearanceAt(double x, double y);

  /**
   * @brief Integral of 1 / (clearance + offset) along the straight segment
   * between two positions, on the distance map, with steps of a fifth of
   * (clearance + offset), at least one map cell and at most 16 steps
   */
  double clearanceCostIntegral(double x1, double y1, double x2, double y2,
                               double clearance_offset);
};

} // namespace Planning

} // namespace Kompass
