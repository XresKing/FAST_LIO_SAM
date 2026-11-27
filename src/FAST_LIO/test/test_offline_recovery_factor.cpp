#include <cmath>
#include <sstream>
#include <string>
#include <gtest/gtest.h>
#include "recovery.hpp"

namespace
{
class WeakAxisRecoveryFactorTest : public testing::Test
{
protected:
    const gtsam::Pose3 historical{gtsam::Rot3::Rz(std::acos(0.0)), gtsam::Point3(4, -2, 1)};
    const gtsam::Pose3 query{gtsam::Rot3::RzRyRx(-0.35, 0.42, -0.61), gtsam::Point3(7, 0, 2)};
    const gtsam::Vector3 axis = gtsam::Vector3(2, 3, -6) / 7.0;
    const offline_pgo::WeakAxisRecoveryFactor factor{
        offline_pgo::symbol(0), offline_pgo::symbol(1), axis, -4.0 / 7.0, 0.1};
};

TEST_F(WeakAxisRecoveryFactorTest, SignedDisplacementUsesHistoricalLidarFrame)
{
    // Map delta (3, 2, 1) is (2, -3, 1) in the historical LiDAR frame.
    // Its signed projection is -11/7 m; subtracting the measurement gives -1 m.
    const auto residual = factor.evaluateError(historical, query);
    ASSERT_EQ(residual.size(), 1);
    EXPECT_NEAR(residual(0), -1.0, 1e-12);
}

TEST_F(WeakAxisRecoveryFactorTest, JacobiansMatchBothPose3LocalPerturbations)
{
    gtsam::Matrix H1, H2;
    factor.evaluateError(historical, query, H1, H2);
    ASSERT_EQ(H1.rows(), 1);
    ASSERT_EQ(H1.cols(), 6);
    ASSERT_EQ(H2.rows(), 1);
    ASSERT_EQ(H2.cols(), 6);

    constexpr double step = 1e-6;
    for(int i = 0; i < 6; ++i)
    {
        SCOPED_TRACE(i);
        gtsam::Vector6 delta = gtsam::Vector6::Zero();
        delta(i) = step;
        const double d_hist = (factor.evaluateError(historical.retract(delta), query)(0) -
                               factor.evaluateError(historical.retract(-delta), query)(0)) / (2 * step);
        const double d_query = (factor.evaluateError(historical, query.retract(delta))(0) -
                                factor.evaluateError(historical, query.retract(-delta))(0)) / (2 * step);
        EXPECT_NEAR(H1(0, i), d_hist, 1e-7) << "historical endpoint";
        EXPECT_NEAR(H2(0, i), d_query, 1e-7) << "query endpoint";
    }
}

TEST_F(WeakAxisRecoveryFactorTest, ResidualIsInvariantToGlobalRigidTransform)
{
    const gtsam::Pose3 change_of_frame{gtsam::Rot3::RzRyRx(0.4, -0.7, 0.2), gtsam::Point3(-2, 5, 3)};
    const auto transformed = factor.evaluateError(change_of_frame.compose(historical),
                                                  change_of_frame.compose(query));
    EXPECT_NEAR(transformed(0), factor.evaluateError(historical, query)(0), 1e-12);
}

TEST(RecoveryMetricsTest, ScoresHistoricalLidarAxisWithoutExitReference)
{
    const offline_pgo::Rows frames{
        {{"frame_id", "10"}, {"t", "100"}},
        {{"frame_id", "11"}, {"t", "101"}},
    };
    const offline_pgo::Rows reference{{
        {"metric", "weak_axis_displacement_error"},
        {"from_id", "0"}, {"from_frame_id", "10"}, {"from_t", "100"},
        {"to_id", "1"}, {"to_frame_id", "11"}, {"to_t", "101"},
        {"axis_x", "1"}, {"axis_y", "0"}, {"axis_z", "0"}, {"displacement_m", "-1.5"},
        {"review", "independent_verified"}, {"reference_id", "synthetic_fixture"},
    }};

    const gtsam::Pose3 historical{gtsam::Rot3::Rz(std::acos(0.0)), gtsam::Point3(4, -2, 1)};
    gtsam::Values off, on;
    off.insert(offline_pgo::symbol(0), historical);
    on.insert(offline_pgo::symbol(0), historical);
    off.insert(offline_pgo::symbol(1), gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(7, -5, 2)));
    on.insert(offline_pgo::symbol(1), gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(8, -4, 2)));

    // Historical LiDAR x is map +y: the signed displacements are -3 and -2 m,
    // not the map x deltas of 3 and 4 m. The reference is -1.5 m.
    std::ostringstream output;
    offline_pgo::recoveryMetrics(output, reference, frames, off, on);
    std::istringstream metrics(output.str());
    std::string line;
    ASSERT_TRUE(std::getline(metrics, line));
    EXPECT_EQ(line, "metric,off_m,on_m,reference_status");
    ASSERT_TRUE(std::getline(metrics, line));
    const auto weak_axis = offline_pgo::split(line);
    ASSERT_EQ(weak_axis.size(), 4u);
    EXPECT_EQ(weak_axis[0], "weak_axis_displacement_error");
    EXPECT_NEAR(std::stod(weak_axis[1]), 1.5, 1e-12);
    EXPECT_NEAR(std::stod(weak_axis[2]), 0.5, 1e-12);
    EXPECT_EQ(weak_axis[3], "independent_verified");
    ASSERT_TRUE(std::getline(metrics, line));
    EXPECT_EQ(line, "exit_position_error,N/A,N/A,missing_independent_reference");
    EXPECT_FALSE(std::getline(metrics, line));
}
} // namespace

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}