#include "c1_keyframe.hpp"
#include <gtest/gtest.h>
#include <limits>

namespace
{
using pgo::GeometrySnapshot;
using pgo::KeyframeMotion;
using pgo::WeakDirectionKeyframes;
using Reason = WeakDirectionKeyframes::Reason;
using Vector6 = Eigen::Matrix<double, 6, 1>;

constexpr KeyframeMotion limits{1.0, 10.0, 2.0};
constexpr KeyframeMotion eligible{0.3, 1.0, 0.5};

// Build the same physical curvatures at different IMU linearization poses.
// A rigid motion about the reference origin contributes n.dot(omega x lever)
// to each row, so the local angular row must subtract lever.cross(n).
GeometrySnapshot snapshot(double stamp, std::uint64_t frame, double weak_x,
                          double strong_y = 1.0,
                          const Eigen::Isometry3d& pose = Eigen::Isometry3d::Identity())
{
    GeometrySnapshot g;
    g.valid = true;
    g.stamp = stamp;
    g.frame_id = frame;
    g.effective_points = 80;
    g.L_char = 4.0;
    g.world_T_imu = pose;
    const Vector6 curvature = (Vector6() << weak_x, strong_y, 1.0, 16.0, 16.0, 16.0).finished();
    for(int i = 0; i < 6; ++i)
    {
        const Vector6 axis = Vector6::Unit(i);
        const Eigen::Vector3d n = axis.head<3>();
        Vector6 row;
        row.head<3>() = pose.linear().transpose() * n;
        row.tail<3>() = pose.linear().transpose() * (axis.tail<3>() - pose.translation().cross(n));
        g.information_imu += g.effective_points * curvature(i) * row * row.transpose();
    }
    return g;
}

void seed(WeakDirectionKeyframes& policy, double weak_x = 0.01)
{
    for(int i = 1; i <= 2; ++i)
    {
        const auto g = snapshot(i, i, weak_x);
        policy.recordAccepted({g, g.stamp, g.frame_id, 100});
    }
}

TEST(C1Keyframe, OffMatchesLegacyAndOnPreservesLegacyFallback)
{
    WeakDirectionKeyframes off, on;
    EXPECT_FALSE(off.enabled);
    on.enabled = true;
    seed(off);
    seed(on);
    const auto invalid = GeometrySnapshot();
    const pgo::KeyframeObservation obs{invalid, 2.5, 3, 100};
    for(bool has_last : {false, true})
        for(double distance : {0.3, 1.0, 1.2})
            for(double angle : {1.0, 10.0, 12.0})
                for(double dt : {0.5, 2.0, 2.1})
                {
                    const auto expected = !has_last || !(distance < 1.0 && angle < 10.0 && dt < 2.0)
                        ? Reason::Legacy : Reason::Skip;
                    EXPECT_EQ(off.decide(has_last, {distance, angle, dt}, limits, obs).reason, expected);
                    EXPECT_EQ(on.decide(has_last, {distance, angle, dt}, limits, obs).reason, expected);
                }
}

TEST(C1Keyframe, AddsWeakComplementButNotStrongOnlyCandidate)
{
    WeakDirectionKeyframes off, on;
    on.enabled = true;
    seed(off);
    seed(on);
    const auto complementary = snapshot(2.5, 3, 0.4);
    const auto strong_only = snapshot(2.5, 3, 0.01, 10.0);
    const auto weak = on.decide(true, eligible, limits, {complementary, 2.5, 3, 100});
    const auto strong = on.decide(true, eligible, limits, {strong_only, 2.5, 3, 100});
    EXPECT_EQ(weak.reason, Reason::Complementary);
    EXPECT_EQ(strong.reason, Reason::Skip);
    EXPECT_GT(weak.score, strong.score);
    EXPECT_NEAR(weak.score, 0.39, 1e-12);
    EXPECT_EQ(off.decide(true, eligible, limits, {complementary, 2.5, 3, 100}).reason, Reason::Skip);
    EXPECT_EQ(off.decide(true, eligible, limits, {strong_only, 2.5, 3, 100}).reason, Reason::Skip);
}

TEST(C1Keyframe, RejectsMissingStaleInvalidAndLowOverlapCandidates)
{
    WeakDirectionKeyframes policy;
    policy.enabled = true;
    seed(policy);
    auto g = snapshot(2.5, 3, 0.4);
    EXPECT_EQ(policy.decide(true, eligible, limits, {g, 2.5, 4, 100}).reason, Reason::Skip);
    EXPECT_EQ(policy.decide(true, eligible, limits, {g, 2.6, 3, 100}).reason, Reason::Skip);
    EXPECT_EQ(policy.decide(true, eligible, limits, {g, 2.5, 3, 300}).reason, Reason::Skip);
    EXPECT_EQ(policy.decide(true, {0.3, 1.0, 0.1}, limits, {g, 2.5, 3, 100}).reason, Reason::Skip);
    EXPECT_EQ(policy.decide(true, {0.1, 1.0, 0.5}, limits, {g, 2.5, 3, 100}).reason, Reason::Skip);
    EXPECT_EQ(policy.decide(true, {0.1, 3.0, 0.5}, limits, {g, 2.5, 3, 100}).reason, Reason::Complementary);
    g.valid = false;
    EXPECT_EQ(policy.decide(true, eligible, limits, {g, 2.5, 3, 100}).reason, Reason::Skip);
    g.valid = true;
    g.information_imu(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(policy.decide(true, eligible, limits, {g, 2.5, 3, 100}).reason, Reason::Skip);
    g.information_imu(0, 0) = -30.0;
    EXPECT_EQ(policy.decide(true, eligible, limits, {g, 2.5, 3, 100}).reason, Reason::Skip);
}

TEST(C1Keyframe, RequiresRecentSupportedWindowAndWeakMode)
{
    WeakDirectionKeyframes policy;
    policy.enabled = true;
    const auto a = snapshot(1.0, 1, 0.01);
    const auto b = snapshot(2.0, 2, 0.01);
    const auto c = snapshot(2.5, 3, 0.4);
    policy.recordAccepted({a, 1.0, 1, 100});
    policy.recordAccepted({b, 2.0, 2, 300});
    policy.recordAccepted({a, 2.0, 2, 100});
    EXPECT_EQ(policy.decide(true, eligible, limits, {c, 2.5, 3, 100}).reason, Reason::Skip);
    policy.recordAccepted({b, 2.0, 2, 100});
    ASSERT_EQ(policy.decide(true, eligible, limits, {c, 2.5, 3, 100}).reason, Reason::Complementary);
    const auto late = snapshot(6.5, 10, 0.4); // Only b is still within the window.
    EXPECT_EQ(policy.decide(true, eligible, limits, {late, 6.5, 10, 100}).reason, Reason::Skip);

    WeakDirectionKeyframes healthy;
    healthy.enabled = true;
    seed(healthy, 1.0);
    EXPECT_EQ(healthy.decide(true, eligible, limits, {c, 2.5, 3, 100}).reason, Reason::Skip);
}

TEST(C1Keyframe, SamePhysicalCurvatureAtDifferentLinearizationsAndWorldCoordinates)
{
    Eigen::Isometry3d local = Eigen::Isometry3d::Identity();
    local.linear() = Eigen::AngleAxisd(0.8, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix();
    local.translation() = Eigen::Vector3d(0.9, -0.3, 1.2);
    Eigen::Isometry3d world = Eigen::Isometry3d::Identity();
    world.linear() = Eigen::AngleAxisd(-1.2, Eigen::Vector3d(3, 2, 1).normalized()).toRotationMatrix();
    world.translation() = Eigen::Vector3d(20, -30, 40);

    WeakDirectionKeyframes policy, reexpressed;
    policy.enabled = reexpressed.enabled = true;
    seed(policy);
    auto a = snapshot(1.0, 1, 0.01, 1.0, local.inverse());
    auto b = snapshot(2.0, 2, 0.01);
    auto c = snapshot(2.5, 3, 0.4, 1.0, local);
    c.L_char = 7.0; // Candidate-specific scaling must not enter the common metric.
    const auto local_score = policy.decide(true, eligible, limits, {c, 2.5, 3, 100});
    a.world_T_imu = world * a.world_T_imu;
    b.world_T_imu = world * b.world_T_imu;
    c.world_T_imu = world * c.world_T_imu;
    reexpressed.recordAccepted({a, 1.0, 1, 100});
    reexpressed.recordAccepted({b, 2.0, 2, 100});
    const auto changed = reexpressed.decide(true, eligible, limits, {c, 2.5, 3, 100});
    EXPECT_EQ(changed.reason, Reason::Complementary);
    EXPECT_NEAR(local_score.score, 0.39, 1e-12);
    EXPECT_NEAR(changed.score, local_score.score, 1e-12);
}
} // namespace

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}