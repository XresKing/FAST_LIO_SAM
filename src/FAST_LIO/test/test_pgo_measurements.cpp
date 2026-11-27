#include "pgo_measurements.hpp"
#include "pose_graph.hpp"
#include <gtest/gtest.h>
#include <gtsam/navigation/AttitudeFactor.h>
#include <limits>

namespace
{
pgo::GeometrySnapshot geometry(double stamp, std::uint64_t frame)
{
    pgo::GeometrySnapshot result;
    result.valid = true;
    result.stamp = stamp;
    result.frame_id = frame;
    return result;
}

gtsam::Pose3 pose3(const Eigen::Isometry3d& pose)
{
    return gtsam::Pose3(gtsam::Rot3(pose.linear()), pose.translation());
}

TEST(PgoCovariance, BaselineAndFallbacks)
{
    pgo::CovarianceConfig config;
    config.enabled = true;
    pgo::IntervalCovariance interval;
    const auto sample = geometry(1.0, 1);
    interval.add(sample, 1.0, 1, config);
    const auto baseline = pgo::baselineCovariance(config);
    const auto covariance = pgo::odomCovariance(interval, 1.0, 1, Eigen::Matrix3d::Identity(),
                                               Eigen::Isometry3d::Identity(), config);
    EXPECT_TRUE(covariance.isApprox(baseline, 1e-10));
    EXPECT_DOUBLE_EQ(baseline(0, 0), 0.0001);
    EXPECT_DOUBLE_EQ(baseline(3, 3), 0.0025);
    interval.extra_world.setConstant(std::numeric_limits<double>::quiet_NaN());
    EXPECT_TRUE(pgo::odomCovariance(interval, 1.0, 1, Eigen::Matrix3d::Identity(),
                                   Eigen::Isometry3d::Identity(), config).isApprox(baseline));
    config.max_inflation = -1.0;
    EXPECT_TRUE(pgo::baselineCovariance(config).isApprox(baseline));
}

TEST(PgoCovariance, CommonFrameEnvelopeRetainsRotatedWeakDirections)
{
    pgo::CovarianceConfig config;
    config.enabled = true;
    pgo::IntervalCovariance interval;
    auto sample = geometry(1.0, 1);
    sample.lambda_t << 0.001, 1.0, 1.0;
    sample.lambda_r << 1.0, 1.0, 0.001;
    interval.add(sample, 1.0, 1, config);
    sample.stamp = 2.0;
    sample.frame_id = 2;
    sample.world_T_imu.linear() = Eigen::AngleAxisd(1.5707963267948966, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    interval.add(sample, 2.0, 2, config);
    const auto covariance = pgo::odomCovariance(interval, 2.0, 2, Eigen::Matrix3d::Identity(),
                                               Eigen::Isometry3d::Identity(), config);
    EXPECT_NEAR(covariance(3, 3), 0.0025 * 25.0, 1e-10);
    EXPECT_NEAR(covariance(4, 4), 0.0025 * 25.0, 1e-10);
    EXPECT_NEAR(covariance(5, 5), 0.0025, 1e-10);
    EXPECT_NEAR(covariance(2, 2), 0.0001 * 25.0, 1e-10);
    EXPECT_EQ(interval.samples, 2u);
    EXPECT_EQ(interval.invalid_samples, 0u);
}

TEST(PgoCovariance, InvalidMatchesAreConservativeAndStaleIntervalsFallback)
{
    pgo::CovarianceConfig config;
    config.enabled = true;
    pgo::IntervalCovariance interval;
    auto sample = geometry(1.0, 1);
    sample.valid = false;
    interval.add(sample, 1.0, 1, config);
    auto expected = config.max_inflation * pgo::baselineCovariance(config);
    EXPECT_TRUE(pgo::odomCovariance(interval, 1.0, 1, Eigen::Matrix3d::Identity(),
                                   Eigen::Isometry3d::Identity(), config).isApprox(expected));
    EXPECT_EQ(interval.invalid_samples, 1u);
    EXPECT_TRUE(pgo::odomCovariance(interval, 2.0, 2, Eigen::Matrix3d::Identity(),
                                   Eigen::Isometry3d::Identity(), config).isApprox(pgo::baselineCovariance(config)));
    config.enabled = false;
    EXPECT_TRUE(pgo::odomCovariance(interval, 1.0, 1, Eigen::Matrix3d::Identity(),
                                   Eigen::Isometry3d::Identity(), config).isApprox(pgo::baselineCovariance(config)));
}

TEST(PgoCovariance, ExtrinsicJacobianMatchesPose3FiniteDifferences)
{
    Eigen::Isometry3d world_T_imu = Eigen::Isometry3d::Identity();
    world_T_imu.linear() = gtsam::Rot3::RzRyRx(0.3, -0.4, 0.8).matrix();
    world_T_imu.translation() << 2.0, -3.0, 0.5;
    Eigen::Isometry3d imu_T_lidar = Eigen::Isometry3d::Identity();
    imu_T_lidar.linear() = gtsam::Rot3::RzRyRx(-0.2, 0.3, -0.5).matrix();
    imu_T_lidar.translation() << 0.6, -0.2, 0.3;
    const auto lidar = pose3(world_T_imu * imu_T_lidar);
    const auto J = pgo::imuToLidarJacobian(imu_T_lidar);
    const double epsilon = 1e-7;
    for(int i = 0; i < 6; ++i)
    {
        auto perturbed = world_T_imu;
        if(i < 3)
        {
            perturbed.translation() += world_T_imu.linear().col(i) * epsilon;
        }
        else
        {
            perturbed.linear() = world_T_imu.linear() *
                                 Eigen::AngleAxisd(epsilon, Eigen::Vector3d::Unit(i - 3)).toRotationMatrix();
        }
        const gtsam::Vector6 numerical = gtsam::Pose3::Logmap(lidar.between(pose3(perturbed * imu_T_lidar))) / epsilon;
        EXPECT_LT((numerical - J.col(i)).norm(), 1e-6);
    }
    pgo::CovarianceConfig config;
    config.enabled = true;
    pgo::IntervalCovariance interval;
    auto sample = geometry(1.0, 1);
    sample.lambda_r << 0.01, 0.02, 0.03;
    interval.add(sample, 1.0, 1, config);
    const auto covariance = pgo::odomCovariance(interval, 1.0, 1, world_T_imu.linear(), imu_T_lidar, config);
    const auto cross_covariance = covariance.template topRightCorner<3, 3>();
    EXPECT_GT(cross_covariance.norm(), 1e-8);
    EXPECT_TRUE(covariance.isApprox(covariance.transpose(), 1e-12));
    EXPECT_EQ(Eigen::LLT<pgo::Matrix6>(covariance).info(), Eigen::Success);
    const auto baseline = pgo::baselineCovariance(config);
    const pgo::Matrix6 scaling = baseline.diagonal().cwiseSqrt().cwiseInverse().asDiagonal();
    Eigen::SelfAdjointEigenSolver<pgo::Matrix6> spectrum(scaling * covariance * scaling);
    EXPECT_GE(spectrum.eigenvalues().minCoeff(), 1.0 - 1e-8);
    EXPECT_LE(spectrum.eigenvalues().maxCoeff(), config.max_inflation + 1e-8);
}

TEST(PgoAttitude, MeasuredDirectionConstrainsTiltAndLeavesYawAndTranslationFree)
{
    const gtsam::Rot3 rotation = gtsam::Rot3::RzRyRx(0.2, -0.3, 0.7);
    const gtsam::Unit3 down(0.0, 0.0, -1.0);
    const auto measured = rotation.unrotate(down);
    const auto noise = gtsam::noiseModel::Isotropic::Sigma(2, 0.05);
    const gtsam::Pose3AttitudeFactor factor(0, down, noise, measured);
    const gtsam::Pose3 pose(rotation, gtsam::Point3(4.0, 2.0, 1.0));
    EXPECT_LT(factor.evaluateError(pose).norm(), 1e-12);
    EXPECT_GT(factor.evaluateError(gtsam::Pose3(rotation.compose(gtsam::Rot3::Rx(0.1)), pose.translation())).norm(), 0.05);
    EXPECT_LT(factor.evaluateError(gtsam::Pose3(gtsam::Rot3::Rz(0.4).compose(rotation), gtsam::Point3(-8, 9, 2))).norm(), 1e-12);
    gtsam::Matrix H;
    factor.evaluateError(pose, H);
    EXPECT_LT(H.rightCols(3).norm(), 1e-12);
}

KeyFrameData keyframe(double stamp, double pitch)
{
    KeyFrameData frame;
    frame.stamp = stamp;
    frame.frontend_frame_id = static_cast<std::uint64_t>(stamp);
    frame.odom_pose_lidar.linear() = gtsam::Rot3::Ry(pitch).matrix();
    frame.odom_pose_lidar.translation().x() = stamp;
    frame.geometry = geometry(stamp, frame.frontend_frame_id);
    frame.geometry.information_imu.setConstant(stamp);
    frame.gravity.valid = true;
    frame.gravity.stamp = stamp;
    frame.gravity.frame_id = frame.frontend_frame_id;
    frame.gravity.samples = 10;
    frame.gravity.first_imu_stamp = stamp - 0.09;
    frame.gravity.last_imu_stamp = stamp;
    frame.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
    frame.gravity.acc_norm_mean = G_m_s2;
    frame.cloud_lidar.reset(new pcl::PointCloud<pcl::PointXYZINormal>());
    return frame;
}

PgoSnapshot runBackend(bool adaptive, bool gravity, bool stale)
{
    PgoConfig config;
    config.enabled = true;
    config.loop_candidate_num = 0;
    config.odom_covariance.enabled = adaptive;
    config.enable_gravity_factors = gravity;
    PgoBackend backend(config);
    auto frame = keyframe(1.0, 0.0);
    EXPECT_FALSE(backend.enqueueKeyframe(frame));
    backend.start();
    EXPECT_TRUE(backend.enqueueKeyframe(frame));
    frame = keyframe(2.0, 0.15);
    frame.geometry.lambda_r.setConstant(0.001);
    frame.interval.add(frame.geometry, frame.stamp, frame.frontend_frame_id, config.odom_covariance);
    if(stale)
    {
        frame.gravity.last_imu_stamp -= 1.0;
        frame.gravity.first_imu_stamp -= 1.0;
    }
    EXPECT_TRUE(backend.enqueueKeyframe(frame));
    frame.geometry.information_imu.setZero();
    frame.interval.extra_world.setZero();
    frame.gravity.acceleration_lidar.setZero();
    backend.stop(); // Drains accepted snapshots, regardless of consumer timing.
    PgoSnapshot result;
    EXPECT_TRUE(backend.getSnapShot(result));
    return result;
}

TEST(PgoBackend, SnapshotOwnershipAndGravityQualityGating)
{
    const auto fixed = runBackend(false, false, false);
    const auto adaptive = runBackend(true, false, false);
    const auto attitude = runBackend(true, true, false);
    const auto stale = runBackend(true, true, true);
    ASSERT_EQ(adaptive.keyframes.size(), 2u);
    ASSERT_EQ(attitude.optimized_poses.size(), 2u);
    EXPECT_DOUBLE_EQ(adaptive.keyframes.back().geometry.information_imu(0, 0), 2.0);
    EXPECT_GT(adaptive.keyframes.back().interval.extra_world.norm(), 0.0);
    EXPECT_NEAR(adaptive.keyframes.back().gravity.acceleration_lidar.norm(), G_m_s2, 1e-8);
    EXPECT_TRUE(fixed.optimized_poses.back().matrix().isApprox(adaptive.optimized_poses.back().matrix(), 1e-7));
    const double original_pitch = gtsam::Rot3(adaptive.optimized_poses.back().linear()).rpy()(1);
    const double corrected_pitch = gtsam::Rot3(attitude.optimized_poses.back().linear()).rpy()(1);
    const double rejected_pitch = gtsam::Rot3(stale.optimized_poses.back().linear()).rpy()(1);
    EXPECT_LT(std::abs(corrected_pitch), std::abs(original_pitch) - 0.01);
    EXPECT_NEAR(rejected_pitch, original_pitch, 1e-6);
}
}