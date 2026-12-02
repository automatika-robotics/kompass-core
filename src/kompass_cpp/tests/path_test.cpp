#include "datatypes/path.h"
#define BOOST_TEST_MODULE KOMPASS PATH TESTS
#include <boost/test/included/unit_test.hpp>
#include <cmath>
#include <vector>

using namespace Kompass;

// Path::interpolate spaces points evenly along the path, as far apart as the
// maximum distance allows, and ends exactly on the last point of the path.
// Two point paths and repeated points are handled by interpolate itself.

namespace {

constexpr float kTolerance = 1e-4f;

Path::Path makePath(const std::vector<std::pair<float, float>> &xy) {
  std::vector<Path::Point> points;
  for (const auto &[x, y] : xy) {
    points.emplace_back(x, y, 0.0f);
  }
  return Path::Path(points);
}

std::vector<float> spacings(const Path::Path &path) {
  std::vector<float> out;
  for (size_t i = 1; i < path.getSize(); ++i) {
    out.push_back(Path::Path::distance(path.getIndex(i - 1), path.getIndex(i)));
  }
  return out;
}

void checkEnds(const Path::Path &path, float start_x, float start_y,
               float end_x, float end_y) {
  BOOST_TEST(path.getStart().x() == start_x);
  BOOST_TEST(path.getStart().y() == start_y);
  // Exactly, not within a spacing: controllers use the last point as the goal
  BOOST_TEST(path.getEnd().x() == end_x);
  BOOST_TEST(path.getEnd().y() == end_y);
}

} // namespace

BOOST_AUTO_TEST_CASE(test_straight_path_uneven_vertices) {
  // 5.1 m along x, with vertices unevenly spread
  auto path = makePath({{0.0f, 0.0f}, {0.3f, 0.0f}, {2.0f, 0.0f},
                        {2.05f, 0.0f}, {5.1f, 0.0f}});
  const float max_spacing = 0.5f;
  path.interpolate(max_spacing, Path::InterpolationType::LINEAR);

  checkEnds(path, 0.0f, 0.0f, 5.1f, 0.0f);
  // ceil(5.1 / 0.5) = 11 equal spacings
  BOOST_TEST(path.getSize() == 12u);
  for (const float d : spacings(path)) {
    BOOST_TEST(d <= max_spacing + kTolerance);
    BOOST_TEST(std::abs(d - 5.1f / 11.0f) < kTolerance);
  }
}

BOOST_AUTO_TEST_CASE(test_length_multiple_of_spacing) {
  // A length that is a whole number of spacings gets no extra short segment
  // from float rounding
  auto path = makePath({{0.0f, 0.0f}, {1.7f, 0.0f}, {5.0f, 0.0f}});
  path.interpolate(0.5, Path::InterpolationType::LINEAR);

  checkEnds(path, 0.0f, 0.0f, 5.0f, 0.0f);
  BOOST_TEST(path.getSize() == 11u);
  for (const float d : spacings(path)) {
    BOOST_TEST(std::abs(d - 0.5f) < kTolerance);
  }
}

BOOST_AUTO_TEST_CASE(test_shorter_than_spacing) {
  auto path = makePath({{1.0f, 1.0f}, {1.1f, 1.05f}, {1.2f, 1.1f}});
  path.interpolate(0.5, Path::InterpolationType::LINEAR);

  checkEnds(path, 1.0f, 1.0f, 1.2f, 1.1f);
  BOOST_TEST(path.getSize() == 2u);
}

BOOST_AUTO_TEST_CASE(test_corner_path) {
  // An L: points are spaced evenly along the path, so the chord across the
  // corner is shorter than the others but none exceeds the maximum
  auto path = makePath({{0.0f, 0.0f}, {2.3f, 0.0f}, {2.3f, 1.7f}});
  const float max_spacing = 0.4f;
  path.interpolate(max_spacing, Path::InterpolationType::LINEAR);

  checkEnds(path, 0.0f, 0.0f, 2.3f, 1.7f);
  // ceil(4.0 / 0.4) = 10 spacings of 0.4 m along the path
  BOOST_TEST(path.getSize() == 11u);
  for (const float d : spacings(path)) {
    BOOST_TEST(d <= max_spacing + kTolerance);
  }
}

BOOST_AUTO_TEST_CASE(test_spline_path_ends_on_last_point) {
  auto path = makePath({{0.0f, 0.0f}, {1.0f, 0.8f}, {2.5f, 1.0f},
                        {3.7f, 0.2f}, {4.9f, 0.6f}});
  const float max_spacing = 0.3f;
  for (const auto type : {Path::InterpolationType::CUBIC_SPLINE,
                          Path::InterpolationType::HERMITE_SPLINE}) {
    auto interpolated = path;
    interpolated.interpolate(max_spacing, type);
    checkEnds(interpolated, 0.0f, 0.0f, 4.9f, 0.6f);
    for (const float d : spacings(interpolated)) {
      // Points are spaced evenly in the parameter of the splines, the length
      // along the path's straight segments, not along the curve. Where the
      // curve bulges out of those segments its points end up a little
      // further apart than the maximum (up to ~10 % on this path)
      BOOST_TEST(d <= 1.2f * max_spacing);
    }
  }
}

BOOST_AUTO_TEST_CASE(test_segment_without_interpolation) {
  // Edges of 1, 2, 3 and 0.5 m: lengths along the path 0, 1, 3, 6 and 6.5 m
  auto path =
      makePath({{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 2.0f}, {4.0f, 2.0f},
                {4.0f, 2.5f}});
  path.segment(2.0, 100);

  const std::vector<float> expected{0.0f, 1.0f, 3.0f, 6.0f, 6.5f};
  for (size_t i = 0; i < expected.size(); ++i) {
    BOOST_TEST_CONTEXT("point " << i) {
      BOOST_TEST(std::abs(path.getDistanceAtIndex(i) - expected[i]) <
                 kTolerance);
    }
  }
  BOOST_TEST(std::abs(path.getDistanceAtIndex(4) - path.totalPathLength()) <
             kTolerance);

  // A new segment starts once one reaches 2 m: at points 2 (3 m) and 3 (6 m)
  BOOST_TEST(path.getNumSegments() == 3u);
  const std::vector<size_t> starts{0, 2, 3};
  for (size_t s = 0; s < starts.size(); ++s) {
    const auto segment = path.getSegment(s);
    BOOST_TEST_CONTEXT("segment " << s) {
      BOOST_TEST(segment.getStartIndex() == starts[s]);
      // A segment's lengths are those of the whole path from its start
      BOOST_TEST(segment.getAccumulatedLengthsPointer()[0] ==
                 expected[starts[s]]);
    }
  }
}

BOOST_AUTO_TEST_CASE(test_two_point_path) {
  // Every interpolation type follows the straight line between the two points
  const auto path = makePath({{0.0f, 0.0f}, {3.0f, 4.0f}});
  for (const auto type :
       {Path::InterpolationType::LINEAR, Path::InterpolationType::CUBIC_SPLINE,
        Path::InterpolationType::HERMITE_SPLINE}) {
    auto interpolated = path;
    interpolated.interpolate(0.5, type);
    checkEnds(interpolated, 0.0f, 0.0f, 3.0f, 4.0f);
    BOOST_TEST(interpolated.getSize() == 11u);
    for (size_t i = 0; i < interpolated.getSize(); ++i) {
      const auto p = interpolated.getIndex(i);
      BOOST_TEST(std::abs(4.0f * p.x() - 3.0f * p.y()) < kTolerance);
      BOOST_TEST(std::abs(interpolated.getDistanceAtIndex(i) - 0.5f * i) <
                 kTolerance);
    }
  }
}

BOOST_AUTO_TEST_CASE(test_repeated_points) {
  // Repeated points, also at the start and the end, add no length and no NaN
  const auto path =
      makePath({{0.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.0f},
                {2.0f, 0.0f}, {2.0f, 1.0f}, {2.0f, 1.0f}});
  for (const auto type :
       {Path::InterpolationType::LINEAR, Path::InterpolationType::CUBIC_SPLINE,
        Path::InterpolationType::HERMITE_SPLINE}) {
    auto interpolated = path;
    interpolated.interpolate(0.25, type);
    checkEnds(interpolated, 0.0f, 0.0f, 2.0f, 1.0f);
    BOOST_TEST(std::abs(interpolated.totalPathLength() - 3.0f) < kTolerance);
    BOOST_TEST(interpolated.getSize() == 13u);
    for (size_t i = 0; i < interpolated.getSize(); ++i) {
      BOOST_TEST(std::isfinite(interpolated.getIndex(i).x()));
      BOOST_TEST(std::isfinite(interpolated.getIndex(i).y()));
    }
  }

  // Repeated points that leave only two distinct ones
  auto two = makePath({{0.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}});
  two.interpolate(0.5, Path::InterpolationType::CUBIC_SPLINE);
  checkEnds(two, 0.0f, 0.0f, 1.0f, 0.0f);
  BOOST_TEST(two.getSize() == 3u);
}

BOOST_AUTO_TEST_CASE(test_zero_length_path) {
  // All points at the same place: the start and the end are kept, no length
  auto path = makePath({{1.0f, 2.0f}, {1.0f, 2.0f}, {1.0f, 2.0f}});
  path.interpolate(0.5, Path::InterpolationType::CUBIC_SPLINE);
  checkEnds(path, 1.0f, 2.0f, 1.0f, 2.0f);
  BOOST_TEST(path.getSize() == 2u);
  BOOST_TEST(path.totalPathLength() == 0.0f);

  path.segment(1.0, 100);
  BOOST_TEST(path.getNumSegments() == 1u);
}
