#include "pgo_measurements.hpp"
#include "pose_graph.hpp"
#include "structural_priors.hpp"
#include <gtest/gtest.h>
#include <gtsam/base/numericalDerivative.h>
#include <gtsam/navigation/AttitudeFactor.h>
#include <limits>
#include "degenerate_aware_module.hpp"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <cstdlib>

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
    const pgo::Matrix6 expected = (config.max_inflation * pgo::baselineCovariance(config)).eval();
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

PgoSnapshot runBackend(bool adaptive, bool gravity, bool stale, const std::string& directory = "", bool degenerate = false)
{
    PgoConfig config;
    config.enabled = true;
    config.loop_candidate_num = 0;
    config.odom_covariance.enabled = adaptive;
    config.enable_gravity_factors = gravity;
    config.diagnostics_directory = directory;
    config.diagnostic_full_graph_interval = 1; // Verify opt-in full graph diagnostics.
    PgoBackend backend(config);
    auto frame = keyframe(1.0, 0.0);
    frame.in_degenerate_regime = degenerate;
    EXPECT_FALSE(backend.enqueueKeyframe(frame));
    backend.start();
    EXPECT_TRUE(backend.enqueueKeyframe(frame));
    frame = keyframe(2.0, 0.15);
    frame.in_degenerate_regime = degenerate;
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

TEST(PgoBackend, DegeneracyFlagsDoNotSilentlyChangeOdometryLoss)
{
    const auto normal = runBackend(true, true, false);
    const auto flagged = runBackend(true, true, false, "", true);
    ASSERT_EQ(normal.optimized_poses.size(), flagged.optimized_poses.size());
    for(std::size_t i = 0; i < normal.optimized_poses.size(); ++i)
    {
        EXPECT_TRUE(normal.optimized_poses[i].matrix().isApprox(flagged.optimized_poses[i].matrix(), 1e-12));
    }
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

std::vector<std::vector<std::string>> readCsv(const std::string& file)
{
    std::ifstream input(file);
    EXPECT_TRUE(input.is_open()) << file;
    std::vector<std::vector<std::string>> rows;
    std::string line;
    while(std::getline(input, line))
    {
        std::istringstream stream(line);
        std::vector<std::string> row;
        std::string cell;
        while(std::getline(stream, cell, ',')) row.push_back(cell);
        if(!rows.empty()) EXPECT_EQ(row.size(), rows.front().size()) << file << ": " << line;
        rows.push_back(row);
    }
    return rows;
}

TEST(PgoDiagnostics, CompleteHistoryResidualsAndUnchangedEstimates)
{
    char pattern[] = "/tmp/fastlio_diagnostics_test_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);
    const auto baseline = runBackend(true, true, false);
    const auto logged = runBackend(true, true, false, directory);
    ASSERT_EQ(logged.version, 2u);
    ASSERT_EQ(logged.optimized_poses.size(), baseline.optimized_poses.size());
    for(std::size_t i = 0; i < baseline.optimized_poses.size(); ++i)
        EXPECT_TRUE(logged.optimized_poses[i].matrix().isApprox(baseline.optimized_poses[i].matrix(), 1e-12));
    const auto history = readCsv(directory + "/optimized_poses.csv");
    ASSERT_EQ(history.size(), 4u); // header, batch1/node0, batch2/node0, batch2/node1
    EXPECT_EQ(history[2][0], "2");
    EXPECT_EQ(history[3][1], "1");
    EXPECT_NEAR(std::stod(history[3][4]), logged.optimized_poses.back().translation().x(), 1e-12);
    const auto final = readCsv(directory + "/pgo_final.csv");
    ASSERT_EQ(final.size(), 2u);
    EXPECT_EQ(final[1][0], "2");
    const auto factors = readCsv(directory + "/pose_factors.csv");
    ASSERT_EQ(factors.size(), 3u);
    EXPECT_EQ(factors.back()[2], "odom");
    EXPECT_EQ(factors.back()[5], "adaptive");
    const auto gravity = readCsv(directory + "/gravity.csv");
    ASSERT_EQ(gravity.size(), 3u);
    EXPECT_EQ(gravity.back()[4], "1");
    const auto residuals = readCsv(directory + "/factor_residuals.csv");
    double before = -1.0, after = -1.0;
    for(std::size_t i = 1; i < residuals.size(); ++i)
    {
        const auto& row = residuals[i];
        if(row[0] != "2" || row[3] != "gravity" || row[5] != "1") continue;
        const double magnitude = std::hypot(std::stod(row[7]), std::stod(row[8]));
        if(row[1] == "before") before = magnitude;
        if(row[1] == "after") after = magnitude;
    }
    EXPECT_GT(before, 0.1);
    EXPECT_GE(after, 0.0);
    EXPECT_LT(after, before);
    EXPECT_EQ(readCsv(directory + "/loop_candidates.csv").size(), 1u);
    EXPECT_EQ(readCsv(directory + "/optimization_batches.csv").size(), 3u);

    // Frontend additions retain a rectangular, numeric CSV and both frame poses.
    degen::Logger logger;
    ASSERT_TRUE(logger.open(directory + "/degeneracy_log.csv"));
    degen::GeometryMetrics geometry;
    geometry.timestamp = 123.25;
    state_ikfom state;
    state.pos << 1.0, 2.0, 3.0;
    state.offset_T_L_I << 0.1, 0.2, 0.3;
    logger.write(geometry, degen::GravityMetrics(), degen::TrajMetrics(), 42, state);
    logger.close();
    const auto frontend = readCsv(directory + "/degeneracy_log.csv");
    ASSERT_EQ(frontend.size(), 2u);
    for(std::size_t i = 0; i < frontend[0].size(); ++i)
    {
        EXPECT_NO_THROW(std::stod(frontend[1][i]));
        if(frontend[0][i] == "frame_id") EXPECT_EQ(frontend[1][i], "42");
        if(frontend[0][i] == "odom_imu_z") EXPECT_DOUBLE_EQ(std::stod(frontend[1][i]), 3.0);
        if(frontend[0][i] == "odom_lidar_z") EXPECT_DOUBLE_EQ(std::stod(frontend[1][i]), 3.3);
        if(frontend[0][i] == "att_res_valid") EXPECT_EQ(frontend[1][i], "0");
    }
    std::filesystem::remove_all(directory);
}

TEST(PgoDiagnostics, RejectedCandidatesAndUnavailableDirectory)
{
    char pattern[] = "/tmp/fastlio_loop_log_test_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);
    PgoConfig config;
    config.enabled = true;
    config.diagnostics_directory = directory;
    config.loop_min_index_gap = 1;
    config.loop_min_time_gap = 0.0;
    {
        PgoBackend backend(config);
        backend.start();
        ASSERT_TRUE(backend.enqueueKeyframe(keyframe(1.0, 0.0)));
        ASSERT_TRUE(backend.enqueueKeyframe(keyframe(2.0, 0.1)));
        backend.stop();
    }
    const auto loops = readCsv(directory + "/loop_candidates.csv");
    ASSERT_EQ(loops.size(), 2u);
    EXPECT_EQ(loops[1][1], "1");
    EXPECT_EQ(loops[1][2], "0");
    EXPECT_EQ(loops[1][7], "0");
    EXPECT_EQ(loops[1][8], "invalid_input");
    const auto batches = readCsv(directory + "/optimization_batches.csv");
    ASSERT_EQ(batches.size(), 3u);
    EXPECT_EQ(batches.back()[6], "1");
    const auto stale = runBackend(true, true, true, directory);
    EXPECT_EQ(stale.version, 2u);
    const auto gravity = readCsv(directory + "/gravity.csv");
    EXPECT_EQ(gravity.back()[4], "0");
    std::filesystem::remove_all(directory);
    // Failed output opens must not prevent estimation or queue drain.
    EXPECT_EQ(runBackend(true, true, false, directory + "/missing").version, 2u);
}

TEST(PgoDiagnostics, VerifiedLoopMeasurementAndActualNoise)
{
    char pattern[] = "/tmp/fastlio_verified_loop_test_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);
    PgoConfig config;
    config.enabled = true;
    config.enable_loop_factors = true;
    config.diagnostics_directory = directory;
    config.loop_min_index_gap = 1;
    config.loop_min_time_gap = 0.0;
    config.loop_submap_half_width = 0;
    config.keyframe_voxel_leaf = 0.0;
    config.gicp_voxel_leaf = 0.05;
    config.icp_min_inliers = 100;
    auto first = keyframe(1.0, 0.0);
    first.odom_pose_lidar.setIdentity();
    // Three perpendicular, unevenly sampled surfaces supply a full-rank match.
    for(int a = -12; a <= 12; ++a)
        for(int b = -12; b <= 12; ++b)
            for(int plane = 0; plane < 3; ++plane)
            {
                PointType point{};
                const float u = a * 0.13f + b * 0.003f;
                const float v = b * 0.11f + a * 0.002f;
                point.x = plane == 0 ? 2.0f : u;
                point.y = plane == 1 ? 2.5f : v;
                point.z = plane == 2 ? -1.5f : (plane == 0 ? u : v);
                first.cloud_lidar->push_back(point);
            }
    auto second = first;
    second.stamp = 2.0;
    second.frontend_frame_id = 2;
    second.odom_pose_lidar.translation() << 0.8, -0.3, 0.5; // Nontrivial seed inside configured KD search radius.
    {
        PgoBackend backend(config);
        backend.start();
        ASSERT_TRUE(backend.enqueueKeyframe(first));
        ASSERT_TRUE(backend.enqueueKeyframe(second));
        backend.stop();
        PgoSnapshot snapshot;
        ASSERT_TRUE(backend.getSnapShot(snapshot));
        ASSERT_EQ(snapshot.loop_constraints.size(), 1u);
        EXPECT_TRUE(snapshot.loop_constraints.front().verified);
        EXPECT_LT(snapshot.loop_constraints.front().relative_pose.translation().norm(), 0.05);
    }
    const auto loops = readCsv(directory + "/loop_candidates.csv");
    ASSERT_EQ(loops.size(), 2u);
    EXPECT_EQ(loops[1][5], "1");
    EXPECT_EQ(loops[1][6], "1");
    EXPECT_EQ(loops[1][7], "1");
    EXPECT_EQ(loops[1][8], "verified");
    const auto factors = readCsv(directory + "/pose_factors.csv");
    ASSERT_EQ(factors.size(), 4u);
    EXPECT_EQ(factors.back()[2], "loop");
    const double sigma = std::stod(loops[1][15]);
    for(int r = 0; r < 6; ++r)
        for(int c = 0; c < 6; ++c)
            EXPECT_NEAR(std::stod(factors.back()[13 + r * 6 + c]), r == c ? sigma * sigma : 0.0, 1e-12);
    std::filesystem::remove_all(directory);
}

TEST(PgoCovariance, MuCoupledCovariancePreservesCrossCouplingAndBounds)
{
    pgo::CovarianceConfig config;
    config.enabled = true;
    config.use_mu_coupled_covariance = true;
    config.mu_cov_floor = 0.5;
    config.max_inflation = 25.0;

    pgo::GeometrySnapshot g = geometry(1.0, 1);
    g.mu_valid = true;
    // Construct a coupled generalized eigenmode mixing x-translation (idx 0) and pitch (idx 4)
    Eigen::Matrix<double, 6, 1> v_coupled = Eigen::Matrix<double, 6, 1>::Zero();
    v_coupled(0) = 0.05;
    v_coupled(4) = 0.01;
    pgo::Matrix6 V = pgo::Matrix6::Identity();
    V.col(0) = v_coupled;
    g.V_mu = V;
    g.A_prior_imu = pgo::Matrix6::Identity();
    g.mu << 0.05, 1.0, 1.0, 1.0, 1.0, 1.0;

    pgo::IntervalCovariance interval;
    interval.add(g, 1.0, 1, config);
    const pgo::Matrix6 cov = pgo::odomCovariance(
        interval, 1.0, 1, Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity(), config);
    // Cross-covariance between translation x (row 3 in LiDAR tangent) and pitch (row 1) must be non-zero
    EXPECT_GT(std::abs(cov(3, 1)), 1e-6);

    const Eigen::Matrix<double, 6, 1> sigma = pgo::baselineCovariance(config).diagonal().cwiseSqrt();
    const pgo::Matrix6 norm = sigma.cwiseInverse().asDiagonal() * cov * sigma.cwiseInverse().asDiagonal();
    Eigen::SelfAdjointEigenSolver<pgo::Matrix6> es(0.5 * (norm + norm.transpose()));
    ASSERT_EQ(es.info(), Eigen::Success);
    EXPECT_GE(es.eigenvalues().minCoeff(), 1.0 - 1e-6);
    EXPECT_LE(es.eigenvalues().maxCoeff(), config.max_inflation + 1e-6);
}

TEST(PgoCovariance, DirectionalMuAndAttitudeSubspaceMinMuMatchRayleighQuotient)
{
    pgo::GeometrySnapshot g = geometry(1.0, 1);
    g.mu_valid = true;
    g.A_prior_imu = pgo::Matrix6::Identity();
    g.information_imu = pgo::Matrix6::Zero();
    // Strong yaw (rot z, idx 5) and translation, weak pitch (rot y, idx 4)
    g.information_imu.diagonal() << 10.0, 10.0, 10.0, 4.0, 0.2, 8.0;

    Eigen::Matrix<double, 6, 1> pitch_dir = Eigen::Matrix<double, 6, 1>::Zero();
    pitch_dir(4) = 1.0;
    EXPECT_NEAR(pgo::computeDirectionalMu(g, pitch_dir), 0.2, 1e-12);

    const double mu_rp = pgo::computeAttitudeSubspaceMinMu(g, Eigen::Vector3d::UnitZ());
    EXPECT_NEAR(mu_rp, 0.2, 1e-12);
}

TEST(PgoDiagnostics, GravityConsensusAndDirectionalMuModulation)
{
    char pattern[] = "/tmp/fastlio_mu_gravity_test_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);

    PgoConfig config;
    config.enabled = true;
    config.enable_gravity_factors = true;
    config.enable_mu_gravity_gating = true;
    config.gravity_mu_thresh = 1.0;
    config.gravity_mu_hard_cutoff = 2.0;
    config.gravity_consensus_frames = 3;
    config.gravity_consensus_max_spread_deg = 1.5;
    config.gravity_max_att_res_deg = 5.0;
    config.diagnostics_directory = directory;

    {
        PgoBackend backend(config);
        backend.start();
        for(int i = 0; i < 4; ++i)
        {
            auto kf = keyframe(1.0 + i, 0.002 * i);
            kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
            kf.geometry = geometry(kf.stamp, kf.frontend_frame_id);
            kf.geometry.mu_valid = true;
            kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
            kf.geometry.information_imu = pgo::Matrix6::Identity() * (i == 3 ? 10.0 : 0.1);
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        backend.stop();
    }

    const auto gravity = readCsv(directory + "/gravity.csv");
    ASSERT_EQ(gravity.size(), 5u);
    // Frames 0, 1 build consensus (not initialized yet -> inserted=0)
    EXPECT_EQ(gravity[1][4], "0");
    EXPECT_EQ(gravity[2][4], "0");
    // Frame 2 completes 3-frame consensus with mu_att=0.1 <= 2.0 -> inserted=1
    EXPECT_EQ(gravity[3][4], "1");
    // Frame 3 has strong LiDAR attitude observability (mu_att=10.0 > 2.0) -> skipped!
    EXPECT_EQ(gravity[4][4], "0");
    std::filesystem::remove_all(directory);
}

TEST(PgoDiagnostics, LoopHessianAnisotropicCovarianceAndMuGating)
{
    char pattern[] = "/tmp/fastlio_mu_loop_test_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);

    PgoConfig config;
    config.enabled = true;
    config.enable_loop_factors = true;
    config.enable_mu_loop_covariance = true;
    config.loop_mu_min_thresh = 0.02;
    config.loop_sigma_min = 0.05;
    config.loop_sigma_max = 1.0;
    config.diagnostics_directory = directory;
    config.loop_min_index_gap = 1;
    config.loop_min_time_gap = 0.0;
    config.loop_submap_half_width = 0;
    config.keyframe_voxel_leaf = 0.0;
    config.gicp_voxel_leaf = 0.05;
    config.icp_min_inliers = 100;

    auto first = keyframe(1.0, 0.0);
    first.odom_pose_lidar.setIdentity();
    for(int a = -12; a <= 12; ++a)
        for(int b = -12; b <= 12; ++b)
            for(int plane = 0; plane < 3; ++plane)
            {
                PointType point{};
                const float u = a * 0.13f + b * 0.003f;
                const float v = b * 0.11f + a * 0.002f;
                point.x = plane == 0 ? 2.0f : u;
                point.y = plane == 1 ? 2.5f : v;
                point.z = plane == 2 ? -1.5f : (plane == 0 ? u : v);
                first.cloud_lidar->push_back(point);
            }
    auto second = first;
    second.stamp = 2.0;
    second.frontend_frame_id = 2;
    second.odom_pose_lidar.translation() << 0.8, -0.3, 0.5;
    {
        PgoBackend backend(config);
        backend.start();
        ASSERT_TRUE(backend.enqueueKeyframe(first));
        ASSERT_TRUE(backend.enqueueKeyframe(second));
        backend.stop();
        PgoSnapshot snapshot;
        ASSERT_TRUE(backend.getSnapShot(snapshot));
        ASSERT_EQ(snapshot.loop_constraints.size(), 1u);
        EXPECT_TRUE(snapshot.loop_constraints.front().hessian_valid);
        EXPECT_GT(snapshot.loop_constraints.front().mu_loop_min, 0.02);
    }
    const auto factors = readCsv(directory + "/pose_factors.csv");
    ASSERT_EQ(factors.size(), 4u);
    EXPECT_EQ(factors.back()[2], "loop");
    EXPECT_EQ(factors.back()[5], "mu_hessian");
    std::filesystem::remove_all(directory);
}

TEST(PgoMeasurementsTest, LoopCandidateNmsSuppressesAdjacentClusterDuplicates)
{
    char temporary[] = "/tmp/fastlio_loop_nms_test_XXXXXX";
    ASSERT_NE(mkdtemp(temporary), nullptr);
    const std::string directory(temporary);
    PgoConfig config;
    config.enabled = true;
    config.enable_loop_factors = true;
    config.diagnostics_directory = directory;
    config.loop_min_index_gap = 2;
    config.loop_min_time_gap = 0.0;
    config.loop_candidate_num = 2;
    config.loop_nms_index_gap = 5;
    config.loop_submap_half_width = 0;
    config.keyframe_voxel_leaf = 0.0;
    config.gicp_voxel_leaf = 0.05;
    config.icp_min_inliers = 100;

    auto base = keyframe(1.0, 0.0);
    for(int a = -10; a <= 10; ++a)
        for(int b = -10; b <= 10; ++b)
            for(int plane = 0; plane < 3; ++plane)
            {
                PointType point{};
                const float u = a * 0.14f;
                const float v = b * 0.12f;
                point.x = plane == 0 ? 2.0f : u;
                point.y = plane == 1 ? 2.5f : v;
                point.z = plane == 2 ? -1.5f : (plane == 0 ? u : v);
                base.cloud_lidar->push_back(point);
            }

    {
        PgoBackend backend(config);
        backend.start();
        for(int idx = 0; idx < 11; ++idx)
        {
            auto kf = base;
            kf.stamp = 1.0 + idx;
            kf.frontend_frame_id = static_cast<std::uint64_t>(idx + 1);
            // Place indices 0..9 within search radius; keep query (idx=10) closest to idx=8
            // so without NMS it would pick idx=8 and idx=7/9, whereas NMS(gap=5) forces >=5 gap.
            kf.odom_pose_lidar.setIdentity();
            kf.odom_pose_lidar.translation() << 0.05 * idx, 0.0, 0.0;
            if(idx == 10)
            {
                kf.odom_pose_lidar.translation() << 0.41, 0.0, 0.0;
            }
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        backend.stop();
        PgoSnapshot snapshot;
        ASSERT_TRUE(backend.getSnapShot(snapshot));
        EXPECT_FALSE(snapshot.loop_constraints.empty());
    }

    const auto loops = readCsv(directory + "/loop_candidates.csv");
    ASSERT_GE(loops.size(), 2u);
    std::vector<long> last_kf_targets;
    for(std::size_t row = 1; row < loops.size(); ++row)
    {
        if(std::stoul(loops[row][1]) == 10u)
        {
            last_kf_targets.push_back(std::stol(loops[row][2]));
        }
    }
    ASSERT_EQ(last_kf_targets.size(), 2u);
    EXPECT_GE(std::abs(last_kf_targets[0] - last_kf_targets[1]), 5L);
    std::filesystem::remove_all(directory);
}

TEST(PgoMeasurementsTest, PiecewisePlanePriorAnchorsAndSplitsAtBendAndRespectsMuCutoff)
{
    auto makeCorridorCloud = []() {
        auto cloud = boost::make_shared<pcl::PointCloud<PointType>>();
        for(double x = -3.0; x <= 3.0; x += 0.25)
        {
            for(double y = -2.4; y <= 2.4; y += 0.25)
            {
                PointType ceil_pt{};
                ceil_pt.x = static_cast<float>(x);
                ceil_pt.y = static_cast<float>(y);
                ceil_pt.z = 2.6f;
                cloud->push_back(ceil_pt);
            }
            for(double z = -1.2; z <= 2.4; z += 0.25)
            {
                PointType wall_l{}, wall_r{};
                wall_l.x = static_cast<float>(x);
                wall_l.y = 2.5f;
                wall_l.z = static_cast<float>(z);
                wall_r.x = static_cast<float>(x);
                wall_r.y = -2.5f;
                wall_r.z = static_cast<float>(z);
                cloud->push_back(wall_l);
                cloud->push_back(wall_r);
            }
        }
        return cloud;
    };

    pgo::StructuralPriorConfig cfg;
    cfg.enable_plane_priors = true;
    cfg.enable_cylinder_priors = false;
    cfg.plane_min_track_obs = 3;
    cfg.plane_mu_thresh = 1.0;
    cfg.plane_mu_hard_cutoff = 1.5;

    pgo::StructuralPriorManager manager(cfg);
    gtsam::ISAM2 isam;
    gtsam::NonlinearFactorGraph graph;
    gtsam::Values init_est;
    gtsam::Values opt_est;

    auto cloud = makeCorridorCloud();
    pgo::GeometrySnapshot geom = geometry(1.0, 1);
    geom.mu_valid = true;
    geom.mu << 0.4, 0.5, 0.8, 1.0, 1.0, 1.0;
    Eigen::Vector3d g_down(0.0, 0.0, -1.0);

    // 1. Straight corridor: 5 keyframes -> landmarks anchored & factors added
    for(std::size_t k = 0; k < 5; ++k)
    {
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        pose.translation() << 1.5 * static_cast<double>(k), 0.0, 0.0;
        init_est.insert(gtsam::Symbol('x', k), pose3(pose));
        (void)manager.processKeyframe(
            k, 1.5 * static_cast<double>(k), pose, cloud, geom, &g_down, false,
            isam, graph, init_est, opt_est);
    }
    const std::size_t landmarks_before_bend = manager.totalPlaneLandmarksCreated();
    const std::size_t factors_before_bend = manager.totalPlaneFactorsAdded();
    EXPECT_GE(landmarks_before_bend, 2u);
    EXPECT_GT(factors_before_bend, 0u);

    // 2. Sharp 30 deg yaw bend -> wall landmarks split cleanly instead of merging across curve
    const double yaw = 30.0 * M_PI / 180.0;
    const Eigen::Matrix3d rot_bend = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    for(std::size_t k = 5; k < 10; ++k)
    {
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        pose.linear() = rot_bend;
        pose.translation() = Eigen::Vector3d(6.0, 0.0, 0.0) +
                             rot_bend * Eigen::Vector3d(1.5 * static_cast<double>(k - 4), 0.0, 0.0);
        init_est.insert(gtsam::Symbol('x', k), pose3(pose));
        (void)manager.processKeyframe(
            k, 6.0 + 1.5 * static_cast<double>(k - 4), pose, cloud, geom, &g_down, false,
            isam, graph, init_est, opt_est);
    }
    EXPECT_GT(manager.totalPlaneLandmarksCreated(), landmarks_before_bend);
    EXPECT_GT(manager.totalPlaneFactorsAdded(), factors_before_bend);

    // 3. Hard mu cutoff (> 1.5) suppresses plane prior injection during severe unobservability
    pgo::GeometrySnapshot high_mu_geom = geom;
    high_mu_geom.mu = Eigen::Matrix<double, 6, 1>::Constant(2.0);
    Eigen::Isometry3d pose10 = Eigen::Isometry3d::Identity();
    pose10.linear() = rot_bend;
    pose10.translation() << 15.0, 5.0, 0.0;
    init_est.insert(gtsam::Symbol('x', 10), pose3(pose10));
    const auto blocked_rep = manager.processKeyframe(
        10, 15.0, pose10, cloud, high_mu_geom, &g_down, false,
        isam, graph, init_est, opt_est);
    EXPECT_EQ(blocked_rep.plane_factors_added, 0);
}

TEST(PgoMeasurementsTest, CylinderSectionFactorAnalyticalJacobiansAndBreakRoomGating)
{
    // A. Verify analytical Jacobians match GTSAM central numerical derivatives
    const gtsam::Pose3 p0(
        gtsam::Rot3::RzRyRx(0.12, -0.07, 0.45), gtsam::Point3(1.5, -0.8, 0.4));
    const gtsam::Pose3 pk(
        gtsam::Rot3::RzRyRx(-0.08, 0.11, 0.62), gtsam::Point3(5.2, 2.3, 0.9));
    const Eigen::Vector3d c_root(0.05, -0.18, 0.22);
    const Eigen::Vector3d c_curr(-0.04, 0.14, -0.19);
    const Eigen::Vector3d u_curr = Eigen::Vector3d(0.96, 0.21, -0.18).normalized();
    const Eigen::Matrix<double, 3, 2> B_perp =
        pgo::buildPerpBasis(Eigen::Vector3d(0.98, -0.11, 0.15).normalized());
    const auto noise = gtsam::noiseModel::Isotropic::Sigma(4, 0.05);

    const pgo::CylinderSectionFactor factor(
        gtsam::Symbol('x', 0), gtsam::Symbol('x', 1),
        c_root, c_curr, u_curr, B_perp, noise);

    gtsam::Matrix H1, H2;
    (void)factor.evaluateError(p0, pk, H1, H2);
    const gtsam::Matrix num_H1 = gtsam::numericalDerivative21<gtsam::Vector, gtsam::Pose3, gtsam::Pose3>(
        [&](const gtsam::Pose3& a, const gtsam::Pose3& b) { return factor.evaluateError(a, b); }, p0, pk);
    const gtsam::Matrix num_H2 = gtsam::numericalDerivative22<gtsam::Vector, gtsam::Pose3, gtsam::Pose3>(
        [&](const gtsam::Pose3& a, const gtsam::Pose3& b) { return factor.evaluateError(a, b); }, p0, pk);
    EXPECT_TRUE(H1.isApprox(num_H1, 1e-7)) << "H1=\n" << H1 << "\nnum_H1=\n" << num_H1;
    EXPECT_TRUE(H2.isApprox(num_H2, 1e-7)) << "H2=\n" << H2 << "\nnum_H2=\n" << num_H2;

    // B. Verify Pipe -> Rectangular Break Room -> Pipe 3-stage gating
    auto makePipeSlice = [](const double radius, const Eigen::Vector3d& offset) {
        auto cloud = boost::make_shared<pcl::PointCloud<PointType>>();
        for(double x = -0.6; x <= 0.61; x += 0.2)
        {
            for(int s = 0; s < 24; ++s)
            {
                const double th = 2.0 * M_PI * static_cast<double>(s) / 24.0;
                PointType pt{};
                pt.x = static_cast<float>(x + offset.x());
                pt.y = static_cast<float>(radius * std::cos(th) + offset.y());
                pt.z = static_cast<float>(radius * std::sin(th) + offset.z());
                cloud->push_back(pt);
            }
        }
        return cloud;
    };
    auto makeBreakRoom = []() {
        auto cloud = boost::make_shared<pcl::PointCloud<PointType>>();
        for(double x = -0.6; x <= 0.61; x += 0.3)
        {
            for(double u = -8.0; u <= 8.0; u += 1.0)
            {
                PointType f{}, c{}, l{}, r{};
                f.x = static_cast<float>(x); f.y = static_cast<float>(u); f.z = -4.0f;
                c.x = static_cast<float>(x); c.y = static_cast<float>(u); c.z = 5.0f;
                l.x = static_cast<float>(x); l.y = -8.0f; l.z = static_cast<float>(u * 0.5);
                r.x = static_cast<float>(x); r.y = 8.0f; r.z = static_cast<float>(u * 0.5);
                cloud->push_back(f);
                cloud->push_back(c);
                cloud->push_back(l);
                cloud->push_back(r);
            }
        }
        return cloud;
    };

    pgo::StructuralPriorConfig cfg;
    cfg.enable_plane_priors = false;
    cfg.enable_cylinder_priors = true;
    cfg.cylinder_mu_thresh = 0.8;
    cfg.cylinder_mu_hard_cutoff = 1.5;
    pgo::StructuralPriorManager manager(cfg);
    gtsam::ISAM2 isam;
    gtsam::NonlinearFactorGraph graph;
    gtsam::Values init_est;
    gtsam::Values opt_est;

    pgo::GeometrySnapshot geom = geometry(1.0, 1);
    geom.mu_valid = true;
    geom.mu << 0.2, 0.3, 0.5, 0.8, 0.8, 0.8;
    geom.V_t_imu = Eigen::Matrix3d::Identity();

    auto pipe_cloud = makePipeSlice(2.8, Eigen::Vector3d(0.0, 0.1, -0.05));
    auto room_cloud = makeBreakRoom();

    int segments_created = 0;
    for(std::size_t k = 0; k < 5; ++k)
    {
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        pose.translation() << 1.5 * static_cast<double>(k), 0.0, 0.0;
        init_est.insert(gtsam::Symbol('x', k), pose3(pose));
        const auto rep = manager.processKeyframe(
            k, 1.5 * static_cast<double>(k), pose, pipe_cloud, geom, nullptr, false,
            isam, graph, init_est, opt_est);
        EXPECT_TRUE(rep.cylinder_detected);
        segments_created += rep.cylinder_segments_created;
    }
    EXPECT_EQ(segments_created, 1);
    EXPECT_EQ(manager.totalCylinderFactorsAdded(), 4u);

    for(std::size_t k = 5; k < 8; ++k)
    {
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        pose.translation() << 1.5 * static_cast<double>(k), 0.0, 0.0;
        init_est.insert(gtsam::Symbol('x', k), pose3(pose));
        const auto rep = manager.processKeyframe(
            k, 1.5 * static_cast<double>(k), pose, room_cloud, geom, nullptr, false,
            isam, graph, init_est, opt_est);
        EXPECT_FALSE(rep.cylinder_detected);
        EXPECT_EQ(rep.cylinder_factors_added, 0);
    }

    for(std::size_t k = 8; k < 12; ++k)
    {
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        pose.translation() << 1.5 * static_cast<double>(k), 0.0, 0.0;
        init_est.insert(gtsam::Symbol('x', k), pose3(pose));
        const auto rep = manager.processKeyframe(
            k, 1.5 * static_cast<double>(k), pose, pipe_cloud, geom, nullptr, false,
            isam, graph, init_est, opt_est);
        EXPECT_TRUE(rep.cylinder_detected);
        segments_created += rep.cylinder_segments_created;
    }
    EXPECT_EQ(segments_created, 2);
    EXPECT_EQ(manager.totalCylinderFactorsAdded(), 7u);
    for(const auto& f : graph)
    {
        const auto* cf = dynamic_cast<const pgo::CylinderSectionFactor*>(f.get());
        if(!cf) continue;
        const std::size_t k0 = gtsam::Symbol(cf->key1()).index();
        const std::size_t k1 = gtsam::Symbol(cf->key2()).index();
        EXPECT_TRUE((k0 == 0 && k1 <= 4) || (k0 == 8 && k1 >= 9))
            << "Unexpected bridge across break room: (" << k0 << ", " << k1 << ")";
    }
}

TEST(StructuralPriors, LocalPlaneFactorJacobiansAndFarOriginStability)
{
    const gtsam::Pose3 w_T_i(gtsam::Rot3::RzRyRx(0.15, -0.07, 0.35), gtsam::Point3(-1002.4, -3.7, 0.5));
    const gtsam::Pose3 w_T_a(gtsam::Rot3::RzRyRx(0.12, -0.05, 0.30), gtsam::Point3(-1000.0, -3.5, 0.4));
    const gtsam::OrientedPlane3 a_plane(0.08, 0.96, 0.27, -1.75);
    const auto noise = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(0.035, 0.035, 0.04));
    const gtsam::Vector4 z(0.10, 0.94, 0.32, -1.70);

    pgo::LocalPlane3Factor f3(z, noise, gtsam::Symbol('x', 2), gtsam::Symbol('x', 1), gtsam::Symbol('p', 0));
    gtsam::Matrix H1, H2, H3;
    f3.evaluateError(w_T_i, w_T_a, a_plane, H1, H2, H3);
    auto fn1 = [&](const gtsam::Pose3& p) { return f3.evaluateError(p, w_T_a, a_plane); };
    auto fn2 = [&](const gtsam::Pose3& p) { return f3.evaluateError(w_T_i, p, a_plane); };
    auto fn3 = [&](const gtsam::OrientedPlane3& pl) { return f3.evaluateError(w_T_i, w_T_a, pl); };
    EXPECT_LT((H1 - gtsam::numericalDerivative11<gtsam::Vector, gtsam::Pose3>(fn1, w_T_i)).cwiseAbs().maxCoeff(), 1e-6);
    EXPECT_LT((H2 - gtsam::numericalDerivative11<gtsam::Vector, gtsam::Pose3>(fn2, w_T_a)).cwiseAbs().maxCoeff(), 1e-6);
    EXPECT_LT((H3 - gtsam::numericalDerivative11<gtsam::Vector, gtsam::OrientedPlane3>(fn3, a_plane)).cwiseAbs().maxCoeff(), 1e-6);
    EXPECT_TRUE(f3.equals(*f3.clone()));

    pgo::LocalPlaneAnchorFactor f1(z, noise, gtsam::Symbol('p', 0));
    gtsam::Matrix Ha;
    f1.evaluateError(a_plane, Ha);
    auto fna = [&](const gtsam::OrientedPlane3& pl) { return f1.evaluateError(pl); };
    EXPECT_LT((Ha - gtsam::numericalDerivative11<gtsam::Vector, gtsam::OrientedPlane3>(fna, a_plane)).cwiseAbs().maxCoeff(), 1e-6);
    EXPECT_TRUE(f1.equals(*f1.clone()));

    gtsam::ISAM2Params params;
    params.relinearizeThreshold = 0.01;
    params.relinearizeSkip = 1;
    gtsam::ISAM2 isam(params);

    gtsam::NonlinearFactorGraph g0;
    gtsam::Values v0;
    const gtsam::Pose3 p0 = gtsam::Pose3::identity();
    g0.addPrior<gtsam::Pose3>(gtsam::Symbol('x', 0), p0, gtsam::noiseModel::Isotropic::Sigma(6, 1e-8));
    v0.insert(gtsam::Symbol('x', 0), p0);
    isam.update(g0, v0);

    const auto odom_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector6() << 0.01, 0.01, 0.01, 0.05, 0.05, 0.05).finished());
    gtsam::Pose3 prev = p0;
    constexpr int kAnchorId = 1995;
    const gtsam::OrientedPlane3 world_wall(0.0, 1.0, 0.0, 3.6);
    for(int k = 1; k <= 2005; ++k)
    {
        gtsam::NonlinearFactorGraph gk;
        gtsam::Values vk;
        const gtsam::Pose3 cur(
            gtsam::Rot3::RzRyRx(0.002 * (k % 5), -0.001 * (k % 3), 0.003 * (k % 4)),
            gtsam::Point3(-0.5 * k, 0.01 * std::sin(k), 0.005 * std::cos(k)));
        gk.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
            gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k), prev.between(cur), odom_noise);
        vk.insert(gtsam::Symbol('x', k), cur);
        prev = cur;
        if(k >= kAnchorId)
        {
            gtsam::Vector4 abcd = world_wall.transform(cur).planeCoefficients();
            abcd(3) += 0.01 * ((k % 3) - 1);
            if(k == kAnchorId + 2)
            {
                const gtsam::Pose3 anchor_pose = isam.calculateEstimate<gtsam::Pose3>(gtsam::Symbol('x', kAnchorId));
                vk.insert(gtsam::Symbol('p', 0), world_wall.transform(anchor_pose));
                gk.add(pgo::LocalPlaneAnchorFactor(world_wall.transform(anchor_pose).planeCoefficients(), noise, gtsam::Symbol('p', 0)));
                const gtsam::Pose3 mid_pose = isam.calculateEstimate<gtsam::Pose3>(gtsam::Symbol('x', kAnchorId + 1));
                gk.add(pgo::LocalPlane3Factor(
                    world_wall.transform(mid_pose).planeCoefficients(), noise,
                    gtsam::Symbol('x', kAnchorId + 1), gtsam::Symbol('x', kAnchorId), gtsam::Symbol('p', 0)));
                gk.add(pgo::LocalPlane3Factor(
                    abcd, noise, gtsam::Symbol('x', k), gtsam::Symbol('x', kAnchorId), gtsam::Symbol('p', 0)));
            }
            else if(k > kAnchorId + 2)
            {
                gk.add(pgo::LocalPlane3Factor(
                    abcd, noise, gtsam::Symbol('x', k), gtsam::Symbol('x', kAnchorId), gtsam::Symbol('p', 0)));
            }
        }
        EXPECT_NO_THROW(isam.update(gk, vk)) << "Failed at step " << k;
    }
}

TEST(PgoDiagnostics, GravityDriftBeyondDeadzoneOverridesLocalMuCutoff)
{
    char pattern[] = "/tmp/fastlio_grav_drift_test_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);

    PgoConfig config;
    config.enabled = true;
    config.enable_gravity_factors = true;
    config.enable_mu_gravity_gating = true;
    config.gravity_mu_thresh = 1.0;
    config.gravity_mu_hard_cutoff = 50.0;
    config.gravity_att_deadzone_deg = 1.8;
    config.gravity_drift_confirm_frames = 3;
    config.gravity_consensus_frames = 3;
    config.gravity_consensus_max_spread_deg = 1.5;
    config.gravity_max_att_res_deg = 10.0;
    config.diagnostics_directory = directory;

    {
        PgoBackend backend(config);
        backend.start();
        // 0..2: quiet level consensus
        // 3: isolated spike (2.5 deg) -> streak=1 < 3 -> MUST stay silenced (stable bag protection)
        // 4: returns to 0.2 deg -> streak resets to 0 -> silenced
        // 5, 6, 7: sustained 3-frame drift (3.0 deg) with high mu_att=200 -> frame 7 confirms drift & inserts at 3.0 deg!
        const double pitches_deg[8] = {0.0, 0.0, 0.0, 2.5, 0.2, 3.0, 3.0, 3.0};
        for(int i = 0; i < 8; ++i)
        {
            auto kf = keyframe(1.0 + i, pitches_deg[i] * M_PI / 180.0);
            kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
            kf.geometry = geometry(kf.stamp, kf.frontend_frame_id);
            kf.geometry.mu_valid = true;
            kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
            kf.geometry.information_imu = pgo::Matrix6::Identity() * (i >= 3 ? 200.0 : 0.1);
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        backend.stop();
    }

    const auto gravity = readCsv(directory + "/gravity.csv");
    ASSERT_EQ(gravity.size(), 9u);
    EXPECT_EQ(gravity[4][4], "0"); // Frame 3: isolated spike -> silenced
    EXPECT_EQ(gravity[5][4], "0"); // Frame 4: quiet level -> silenced & resets streak
    EXPECT_EQ(gravity[6][4], "0"); // Frame 5: streak=1 -> still silenced
    EXPECT_EQ(gravity[7][4], "0"); // Frame 6: streak=2 -> still silenced
    EXPECT_EQ(gravity[8][4], "1"); // Frame 7: streak=3 -> confirmed sustained drift, overrides mu cutoff!
    const double used_sigma_deg = std::stod(gravity[8][24]) * 180.0 / M_PI;
    EXPECT_NEAR(used_sigma_deg, 3.0, 0.05);
    std::filesystem::remove_all(directory);
}
}