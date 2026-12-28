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
    config.log_loop_candidates_when_disabled = true;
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
    cfg.structural_backend_mode = "legacy_anchored";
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
        // 5, 6, 7: sustained 3-frame drift (3.0 deg) with high mu_att=200 > hard_cutoff=50 -> MUST stay silenced (F02)!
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
    EXPECT_EQ(gravity[6][4], "0"); // Frame 5: streak=1 -> silenced
    EXPECT_EQ(gravity[7][4], "0"); // Frame 6: streak=2 -> silenced
    EXPECT_EQ(gravity[8][4], "0"); // Frame 7: F02 true hard cutoff rejects mu=200 > 50 even on sustained drift!
    std::filesystem::remove_all(directory);

    // Sub-case: mu_att=20.0 < hard_cutoff=50.0 -> sustained 3-frame drift tightens sigma down to sigma_0=3.0 deg.
    char pattern_sub[] = "/tmp/fastlio_grav_subcut_XXXXXX";
    const char* temp_sub = mkdtemp(pattern_sub);
    ASSERT_NE(temp_sub, nullptr);
    const std::string dir_sub(temp_sub);
    config.diagnostics_directory = dir_sub;
    {
        PgoBackend backend(config);
        backend.start();
        const double pitches_deg[8] = {0.0, 0.0, 0.0, 2.5, 0.2, 3.0, 3.0, 3.0};
        for(int i = 0; i < 8; ++i)
        {
            auto kf = keyframe(1.0 + i, pitches_deg[i] * M_PI / 180.0);
            kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
            kf.geometry = geometry(kf.stamp, kf.frontend_frame_id);
            kf.geometry.mu_valid = true;
            kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
            kf.geometry.information_imu = pgo::Matrix6::Identity() * (i >= 3 ? 20.0 : 0.1);
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        backend.stop();
    }
    const auto grav_sub = readCsv(dir_sub + "/gravity.csv");
    ASSERT_EQ(grav_sub.size(), 9u);
    EXPECT_EQ(grav_sub[6][4], "1"); // Frame 5: streak=1 -> wide mu_sigma (~13.4 deg)
    EXPECT_GT(std::stod(grav_sub[6][24]) * 180.0 / M_PI, 12.0);
    EXPECT_EQ(grav_sub[7][4], "1"); // Frame 6: streak=2 -> wide mu_sigma
    EXPECT_GT(std::stod(grav_sub[7][24]) * 180.0 / M_PI, 12.0);
    EXPECT_EQ(grav_sub[8][4], "1"); // Frame 7: streak=3 -> confirmed sustained drift tightens to 3.0 deg
    EXPECT_NEAR(std::stod(grav_sub[8][24]) * 180.0 / M_PI, 3.0, 0.05);
    std::filesystem::remove_all(dir_sub);
}

TEST(StructuralPriorManagerTest, LocalPlane3FactorUsesDcsWhileAnchorRemainsGaussian)
{
    pgo::StructuralPriorConfig cfg;
    cfg.structural_backend_mode = "legacy_anchored";
    cfg.enable_plane_priors = true;
    cfg.plane_min_track_obs = 2;
    cfg.plane_dcs_c = 1.5;
    pgo::StructuralPriorManager manager(cfg);

    pcl::PointCloud<pcl::PointXYZINormal>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZINormal>());
    for(double x = -3.0; x <= 3.0; x += 0.25)
    {
        for(double z = -1.2; z <= 2.4; z += 0.25)
        {
            pcl::PointXYZINormal pt{};
            pt.x = static_cast<float>(x);
            pt.y = 2.5f;
            pt.z = static_cast<float>(z);
            pt.intensity = 10.0f;
            cloud->push_back(pt);
        }
    }

    gtsam::ISAM2 isam;
    gtsam::NonlinearFactorGraph g0, g1;
    gtsam::Values v0, v1;
    const auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 0.01, 0.01, 0.01, 0.01, 0.01, 0.01).finished());
    v0.insert(gtsam::Symbol('x', 0), gtsam::Pose3());
    g0.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gtsam::Pose3(), prior_noise));

    pgo::GeometrySnapshot geo = geometry(1.0, 1);
    geo.mu_valid = true;
    geo.mu.setConstant(0.5);

    manager.processKeyframe(
        0, 0.0, Eigen::Isometry3d::Identity(), cloud, geo, nullptr, false, isam, g0, v0, gtsam::Values());
    isam.update(g0, v0);
    gtsam::Values est = isam.calculateEstimate();

    v1.insert(gtsam::Symbol('x', 1), gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0.5, 0.0, 0.0)));
    g1.add(gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', 0), gtsam::Symbol('x', 1),
        gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0.5, 0.0, 0.0)), prior_noise));
    const Eigen::Isometry3d p1 = Eigen::Translation3d(0.5, 0.0, 0.0) * Eigen::Isometry3d::Identity();
    const auto rep = manager.processKeyframe(
        1, 0.5, p1, cloud, geo, nullptr, false, isam, g1, v1, est);
    EXPECT_EQ(rep.plane_landmarks_created, 1);
    EXPECT_EQ(rep.plane_factors_added, 2);

    int anchor_gaussian_cnt = 0;
    int rel_dcs_cnt = 0;
    for(const auto& factor : g1)
    {
        if(auto* anc = dynamic_cast<const pgo::LocalPlaneAnchorFactor*>(factor.get()))
        {
            if(!boost::dynamic_pointer_cast<const gtsam::noiseModel::Robust>(anc->noiseModel()))
                ++anchor_gaussian_cnt;
        }
        else if(auto* rel = dynamic_cast<const pgo::LocalPlane3Factor*>(factor.get()))
        {
            auto rob = boost::dynamic_pointer_cast<const gtsam::noiseModel::Robust>(rel->noiseModel());
            if(rob)
            {
                auto dcs = boost::dynamic_pointer_cast<const gtsam::noiseModel::mEstimator::DCS>(rob->robust());
                if(dcs)
                {
                    ++rel_dcs_cnt;
                    const double w_inlier = dcs->weight(0.5);
                    const double w_at_c = dcs->weight(std::sqrt(1.5));
                    const double w_out = dcs->weight(3.0);
                    EXPECT_DOUBLE_EQ(w_inlier, 1.0);
                    EXPECT_GT(w_at_c, 0.4);
                    EXPECT_LT(w_out, w_at_c);
                }
            }
        }
    }
    EXPECT_EQ(anchor_gaussian_cnt, 1);
    EXPECT_EQ(rel_dcs_cnt, 1);
    EXPECT_EQ(manager.currentRollPitchSupport(1).initialized_tracks, 1);
}

TEST(StructuralPriorManagerTest, GravityInvarianceZeroBiasOnTiltedPlane)
{
    pgo::StructuralPriorConfig cfg;
    cfg.structural_backend_mode = "legacy_anchored";
    cfg.enable_plane_priors = true;
    cfg.plane_min_track_obs = 2;
    cfg.plane_normal_sigma_deg = 2.0;
    cfg.plane_dist_sigma_m = 0.04;
    cfg.plane_dcs_c = 1.5;
    cfg.enable_plane_gravity_invariance = true;
    cfg.plane_gravity_base_sigma_deg = 1.5;
    cfg.plane_gravity_scale_deg = 2.0;
    cfg.plane_gravity_max_inflate = 4.0;
    pgo::StructuralPriorManager manager(cfg);

    // Build a 30-deg tilted rigid wall (normal tilted 30 deg from horizontal).
    const double tilt_rad = 30.0 * M_PI / 180.0;
    const Eigen::Vector3d n_w(0.0, std::cos(tilt_rad), std::sin(tilt_rad));
    const Eigen::Vector3d u_vec(1.0, 0.0, 0.0);
    const Eigen::Vector3d v_vec(0.0, -std::sin(tilt_rad), std::cos(tilt_rad));
    auto make_tilted_cloud = [&](const Eigen::Isometry3d& world_T_lidar) {
        pcl::PointCloud<pcl::PointXYZINormal>::Ptr c(new pcl::PointCloud<pcl::PointXYZINormal>());
        const Eigen::Isometry3d lTw = world_T_lidar.inverse();
        for(double s = -3.0; s <= 3.0; s += 0.25)
        {
            for(double t = -1.5; t <= 1.5; t += 0.25)
            {
                const Eigen::Vector3d pw = (-2.5) * n_w + s * u_vec + t * v_vec;
                const Eigen::Vector3d pl = lTw * pw;
                pcl::PointXYZINormal pt{};
                pt.x = static_cast<float>(pl.x());
                pt.y = static_cast<float>(pl.y());
                pt.z = static_cast<float>(pl.z());
                c->push_back(pt);
            }
        }
        return c;
    };

    gtsam::ISAM2 isam;
    gtsam::NonlinearFactorGraph g0, g1;
    gtsam::Values v0, v1;
    const auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 0.01, 0.01, 0.01, 0.01, 0.01, 0.01).finished());
    v0.insert(gtsam::Symbol('x', 0), gtsam::Pose3());
    g0.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gtsam::Pose3(), prior_noise));

    pgo::GeometrySnapshot geo = geometry(1.0, 1);
    geo.mu_valid = true;
    geo.mu.setConstant(0.0);

    const pgo::MeasuredGravityHint gh0{true, Eigen::Vector3d(0.0, 0.0, 1.0), 0.005};
    manager.processKeyframe(
        0, 0.0, Eigen::Isometry3d::Identity(), make_tilted_cloud(Eigen::Isometry3d::Identity()),
        geo, nullptr, false, isam, g0, v0, gtsam::Values(), &gh0);
    isam.update(g0, v0);
    gtsam::Values est = isam.calculateEstimate();

    const Eigen::Isometry3d p1 =
        Eigen::Translation3d(0.4, 0.0, 0.0) *
        Eigen::AngleAxisd(3.0 * M_PI / 180.0, Eigen::Vector3d::UnitX());
    const gtsam::Pose3 gp1(gtsam::Rot3(p1.linear()), gtsam::Point3(p1.translation()));
    v1.insert(gtsam::Symbol('x', 1), gp1);
    g1.add(gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', 0), gtsam::Symbol('x', 1), gp1, prior_noise));
    const pgo::MeasuredGravityHint gh1{true, p1.linear().transpose() * Eigen::Vector3d(0.0, 0.0, 1.0), 0.005};
    const auto rep = manager.processKeyframe(
        1, 0.4, p1, make_tilted_cloud(p1), geo, nullptr, false, isam, g1, v1, est, &gh1);

    EXPECT_EQ(rep.plane_grav_inv_checks, 1);
    EXPECT_EQ(rep.plane_grav_inv_inflated, 0);
    EXPECT_LT(rep.plane_max_delta_theta_g_deg, 0.5);
    const double base_sn = 2.0 * M_PI / 180.0;
    for(const auto& factor : g1)
    {
        if(auto* rel = dynamic_cast<const pgo::LocalPlane3Factor*>(factor.get()))
        {
            auto rob = boost::dynamic_pointer_cast<const gtsam::noiseModel::Robust>(rel->noiseModel());
            ASSERT_NE(rob, nullptr);
            auto diag = boost::dynamic_pointer_cast<const gtsam::noiseModel::Diagonal>(rob->noise());
            ASSERT_NE(diag, nullptr);
            EXPECT_NEAR(diag->sigmas()(0), base_sn, 1e-4);
        }
    }

    // 3rd observation propagates exact residual stats into RollPitchSupportSummary
    isam.update(g1, v1);
    gtsam::Values est2 = isam.calculateEstimate();
    gtsam::NonlinearFactorGraph g2;
    gtsam::Values v2;
    const Eigen::Isometry3d p2 =
        Eigen::Translation3d(0.8, 0.0, 0.0) *
        Eigen::AngleAxisd(-2.0 * M_PI / 180.0, Eigen::Vector3d::UnitY());
    const gtsam::Pose3 gp2(gtsam::Rot3(p2.linear()), gtsam::Point3(p2.translation()));
    v2.insert(gtsam::Symbol('x', 2), gp2);
    g2.add(gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', 1), gtsam::Symbol('x', 2), gp1.between(gp2), prior_noise));
    const pgo::MeasuredGravityHint gh2{true, p2.linear().transpose() * Eigen::Vector3d(0.0, 0.0, 1.0), 0.005};
    (void)manager.processKeyframe(
        2, 0.8, p2, make_tilted_cloud(p2), geo, nullptr, false, isam, g2, v2, est2, &gh2);
    const auto sup2 = manager.currentRollPitchSupport(2);
    EXPECT_EQ(sup2.initialized_tracks, 1);
    EXPECT_TRUE(sup2.has_residual_stats);
    EXPECT_LT(sup2.median_plane_norm_res, 0.3);
    EXPECT_DOUBLE_EQ(sup2.grav_inconsistent_ratio, 0.0);
}

TEST(StructuralPriorManagerTest, GravityInvarianceInflatesCurvedWallNormalOnly)
{
    pgo::StructuralPriorConfig cfg;
    cfg.structural_backend_mode = "legacy_anchored";
    cfg.enable_plane_priors = true;
    cfg.plane_min_track_obs = 2;
    cfg.plane_normal_sigma_deg = 2.0;
    cfg.plane_dist_sigma_m = 0.04;
    cfg.plane_dcs_c = 1.5;
    cfg.enable_plane_gravity_invariance = true;
    cfg.plane_gravity_base_sigma_deg = 1.5;
    cfg.plane_gravity_scale_deg = 2.0;
    cfg.plane_gravity_max_inflate = 4.0;
    pgo::StructuralPriorManager manager(cfg);

    auto make_wall = [](const Eigen::Vector3d& n_vec) {
        Eigen::Vector3d n = n_vec.normalized();
        Eigen::Vector3d u = Eigen::Vector3d::UnitX();
        Eigen::Vector3d v = n.cross(u).normalized();
        pcl::PointCloud<pcl::PointXYZINormal>::Ptr c(new pcl::PointCloud<pcl::PointXYZINormal>());
        for(double s = -3.0; s <= 3.0; s += 0.25)
        {
            for(double t = -1.5; t <= 1.5; t += 0.25)
            {
                const Eigen::Vector3d p = (-2.5) * n + s * u + t * v;
                pcl::PointXYZINormal pt{};
                pt.x = static_cast<float>(p.x());
                pt.y = static_cast<float>(p.y());
                pt.z = static_cast<float>(p.z());
                c->push_back(pt);
            }
        }
        return c;
    };

    gtsam::ISAM2 isam;
    gtsam::NonlinearFactorGraph g0, g1;
    gtsam::Values v0, v1;
    const auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 0.01, 0.01, 0.01, 0.01, 0.01, 0.01).finished());
    v0.insert(gtsam::Symbol('x', 0), gtsam::Pose3());
    g0.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gtsam::Pose3(), prior_noise));

    pgo::GeometrySnapshot geo = geometry(1.0, 1);
    geo.mu_valid = true;
    geo.mu.setConstant(0.0);

    const pgo::MeasuredGravityHint gh{true, Eigen::Vector3d(0.0, 0.0, 1.0), 0.005};
    manager.processKeyframe(
        0, 0.0, Eigen::Isometry3d::Identity(), make_wall(Eigen::Vector3d(0.0, 1.0, 0.0)),
        geo, nullptr, false, isam, g0, v0, gtsam::Values(), &gh);
    isam.update(g0, v0);
    gtsam::Values est = isam.calculateEstimate();

    // Wall bends by 5 deg toward +Z (within plane_max_angle_deg=6.0 so same track associates).
    const double bend = 5.0 * M_PI / 180.0;
    const Eigen::Isometry3d p1 = Eigen::Translation3d(0.4, 0.0, 0.0) * Eigen::Isometry3d::Identity();
    const gtsam::Pose3 gp1(gtsam::Rot3(p1.linear()), gtsam::Point3(p1.translation()));
    v1.insert(gtsam::Symbol('x', 1), gp1);
    g1.add(gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', 0), gtsam::Symbol('x', 1), gp1, prior_noise));
    const auto rep = manager.processKeyframe(
        1, 0.4, p1, make_wall(Eigen::Vector3d(0.0, std::cos(bend), std::sin(bend))),
        geo, nullptr, false, isam, g1, v1, est, &gh);

    EXPECT_EQ(rep.plane_grav_inv_checks, 1);
    EXPECT_EQ(rep.plane_grav_inv_inflated, 1);
    EXPECT_GT(rep.plane_max_delta_theta_g_deg, 4.0);
    const double base_sn = 2.0 * M_PI / 180.0;
    for(const auto& factor : g1)
    {
        if(auto* anc = dynamic_cast<const pgo::LocalPlaneAnchorFactor*>(factor.get()))
        {
            auto diag = boost::dynamic_pointer_cast<const gtsam::noiseModel::Diagonal>(anc->noiseModel());
            ASSERT_NE(diag, nullptr);
            EXPECT_NEAR(diag->sigmas()(0), base_sn, 1e-4);
        }
        else if(auto* rel = dynamic_cast<const pgo::LocalPlane3Factor*>(factor.get()))
        {
            auto rob = boost::dynamic_pointer_cast<const gtsam::noiseModel::Robust>(rel->noiseModel());
            ASSERT_NE(rob, nullptr);
            auto diag = boost::dynamic_pointer_cast<const gtsam::noiseModel::Diagonal>(rob->noise());
            ASSERT_NE(diag, nullptr);
            EXPECT_GT(diag->sigmas()(0), base_sn * 1.5);
            EXPECT_NEAR(diag->sigmas()(2), 0.04, 1e-4);
        }
    }

    // Re-check RollPitchSupportSummary inconsistent ratio on subsequent frame
    isam.update(g1, v1);
    gtsam::Values est2 = isam.calculateEstimate();
    gtsam::NonlinearFactorGraph g2;
    gtsam::Values v2;
    const Eigen::Isometry3d p2 = Eigen::Translation3d(0.8, 0.0, 0.0) * Eigen::Isometry3d::Identity();
    const gtsam::Pose3 gp2(gtsam::Rot3(p2.linear()), gtsam::Point3(p2.translation()));
    v2.insert(gtsam::Symbol('x', 2), gp2);
    g2.add(gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', 1), gtsam::Symbol('x', 2), gp1.between(gp2), prior_noise));
    (void)manager.processKeyframe(
        2, 0.8, p2, make_wall(Eigen::Vector3d(0.0, std::cos(bend), std::sin(bend))),
        geo, nullptr, false, isam, g2, v2, est2, &gh);
    EXPECT_DOUBLE_EQ(manager.currentRollPitchSupport(2).grav_inconsistent_ratio, 1.0);
}

TEST(PgoDiagnostics, PriorArbitrationSoftensMarginalDriftWithStructuralPlanes)
{
    char pattern[] = "/tmp/fastlio_arb_test_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);

    PgoConfig config;
    config.enabled = true;
    config.enable_gravity_factors = true;
    config.enable_mu_gravity_gating = true;
    config.gravity_mu_thresh = 1.0;
    config.gravity_mu_hard_cutoff = 50.0;
    config.enable_prior_arbitration = true;
    config.enable_legacy_u_struct_cap = true;
    config.gravity_arbitration_struct_sigma_scale = 2.0;
    config.gravity_arbitration_min_plane_tracks = 2;
    config.gravity_arbitration_strong_drift_ratio = 2.0;
    config.gravity_arb_max_struct_norm_res = 0.8;
    config.gravity_arb_min_chain_span_m = 2.0;
    config.gravity_arb_deadzone_lo_deg = 1.8;
    config.gravity_arb_deadzone_hi_deg = 2.6;
    config.gravity_arb_ema_alpha = 1.0; // exact deterministic tracking of att_res_deg
    config.gravity_arb_ema_tau_sec = 0.1;
    config.gravity_drift_confirm_frames = 3;
    config.gravity_consensus_frames = 3;
    config.gravity_consensus_max_spread_deg = 1.5;
    config.gravity_max_att_res_deg = 15.0;
    config.structural.enable_plane_priors = true;
    config.structural.plane_min_track_obs = 2;
    config.structural.plane_dcs_c = 1.5;
    config.diagnostics_directory = directory;

    auto make_corridor = []() {
        auto c = boost::make_shared<pcl::PointCloud<PointType>>();
        for(double x = -3.0; x <= 3.0; x += 0.25)
        {
            for(double z = -1.2; z <= 2.4; z += 0.25)
            {
                PointType l{}, r{};
                l.x = static_cast<float>(x); l.y = 2.5f;  l.z = static_cast<float>(z);
                r.x = static_cast<float>(x); r.y = -2.5f; r.z = static_cast<float>(z);
                c->push_back(l);
                c->push_back(r);
            }
        }
        return c;
    };

    {
        PgoBackend backend(config);
        backend.start();
        // 0..2: consensus level & initialize 2 corridor wall tracks
        // 3: single isolated spike (2.5) -> skipped under mu=200
        // 4: returns to 0.5 -> resets streak
        // 5: 2.5 (streak=1) -> skipped
        // 6: 2.5 (streak=2) -> CAPPED by strong consistent structure (u_cap=0.25, sig>=6.0 deg, arb_capped=1)
        // 7: 2.5 (streak=3) -> STILL CAPPED because 2.5 < strong_drift=3.6!
        // 8: 4.2 (> 3.6 strong drift) -> RELEASES cap to full u=1.0 (sig=3.0 deg, arb_capped=0)
        // 9: 0.5 (<= 0.9 = 0.5*lo) -> unlocks latch (skipped under mu=200)
        // 10..12: 7.0 (> 5 deg, < 15 deg) -> re-latches on streak>=2 and IS ACCEPTED (no 5-deg cliff!)
        // 13: 25.0 (> 15 deg) -> rejected as gross anomaly
        const double pitches_deg[14] = {0.0, 0.0, 0.0, 2.5, 0.5, 2.5, 2.5, 2.5, 4.2, 0.5, 7.0, 7.0, 7.0, 25.0};
        for(int i = 0; i < 14; ++i)
        {
            auto kf = keyframe(1.0 + i, pitches_deg[i] * M_PI / 180.0);
            kf.odom_pose_lidar = Eigen::Translation3d(1.0 * i, 0.0, 0.0) *
                Eigen::AngleAxisd(pitches_deg[i] * M_PI / 180.0, Eigen::Vector3d::UnitY());
            kf.cloud_lidar = make_corridor();
            kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
            kf.geometry = geometry(kf.stamp, kf.frontend_frame_id);
            kf.geometry.mu_valid = true;
            kf.geometry.mu.setConstant(0.1);
            kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
            // Exercise arbitration in the valid sub-cutoff regime (mu_att = 45 < hard_cutoff = 50).
            kf.geometry.information_imu = pgo::Matrix6::Identity() * (i >= 3 ? 45.0 : 0.1);
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        backend.stop();
    }

    const auto gravity = readCsv(directory + "/gravity.csv");
    ASSERT_EQ(gravity.size(), 15u);
    EXPECT_NEAR(std::stod(gravity[4][28]), 0.0, 1e-6);   // Frame 3: single spike -> arb_u=0
    EXPECT_GT(std::stod(gravity[4][24]) * 180.0 / M_PI, 18.0);
    EXPECT_NEAR(std::stod(gravity[5][28]), 0.0, 1e-6);   // Frame 4: reset -> arb_u=0
    EXPECT_NEAR(std::stod(gravity[6][28]), 0.0, 1e-6);   // Frame 5: streak=1 -> arb_u=0
    EXPECT_GT(std::stod(gravity[6][24]) * 180.0 / M_PI, 18.0);
    // Frame 6 & 7: marginal drift capped by 2 consistent wall tracks -> u <= 0.25, sig >= 5.75 deg, arb_capped == 1
    EXPECT_EQ(gravity[7][4], "1");
    EXPECT_GE(std::stoi(gravity[7][29]), 2);
    EXPECT_EQ(gravity[7][31], "1");
    EXPECT_LE(std::stod(gravity[7][28]), 0.250001);
    EXPECT_GE(std::stod(gravity[7][24]) * 180.0 / M_PI, 5.75);
    EXPECT_EQ(gravity[8][31], "1");
    EXPECT_LE(std::stod(gravity[8][28]), 0.250001);
    // Frame 8: strong drift 4.2 >= 3.6 -> releases cap, u=1.0, sig=3.0 deg
    EXPECT_EQ(gravity[9][4], "1");
    EXPECT_EQ(gravity[9][31], "0");
    EXPECT_NEAR(std::stod(gravity[9][28]), 1.0, 1e-6);
    EXPECT_NEAR(std::stod(gravity[9][24]) * 180.0 / M_PI, 3.0, 0.05);
    // Frame 9: 0.5 deg <= 0.9 -> unlocks & arb_u=0 (wide mu_sigma under mu=45)
    EXPECT_NEAR(std::stod(gravity[10][28]), 0.0, 1e-6);
    EXPECT_GT(std::stod(gravity[10][24]) * 180.0 / M_PI, 18.0);
    // Frame 10..12: 7.0 deg > 5.0 deg -> re-arms and tightens (no 5-deg cliff!)
    EXPECT_NEAR(std::stod(gravity[11][28]), 0.0, 1e-6);
    EXPECT_EQ(gravity[12][4], "1");
    EXPECT_EQ(gravity[13][4], "1");
    // Frame 13: 25.0 deg > 15.0 deg -> rejected
    EXPECT_EQ(gravity[14][4], "0");
    std::filesystem::remove_all(directory);
}

TEST(PgoDiagnostics, AtomicRollbackRestoresArbitrationEmaAndStreak)
{
    char pattern[] = "/tmp/fastlio_arb_rb_test_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);

    PgoConfig config;
    config.enabled = true;
    config.enable_gravity_factors = true;
    config.enable_mu_gravity_gating = true;
    config.gravity_mu_thresh = 1.0;
    config.gravity_mu_hard_cutoff = 50.0;
    config.enable_prior_arbitration = true;
    config.enable_legacy_u_struct_cap = true;
    config.gravity_arb_deadzone_lo_deg = 1.8;
    config.gravity_arb_deadzone_hi_deg = 2.6;
    config.gravity_arb_ema_alpha = 1.0;
    config.gravity_drift_confirm_frames = 3;
    config.gravity_consensus_frames = 3;
    config.gravity_consensus_max_spread_deg = 1.5;
    config.gravity_max_att_res_deg = 15.0;
    config.diagnostics_directory = directory;

    {
        PgoBackend backend(config);
        backend.start();
        for(int i = 0; i < 4; ++i)
        {
            const double p_deg = (i == 3) ? 2.5 : 0.0;
            auto kf = keyframe(1.0 + i, p_deg * M_PI / 180.0);
            kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
            kf.geometry = geometry(kf.stamp, kf.frontend_frame_id);
            kf.geometry.mu_valid = true;
            kf.geometry.mu.setConstant(i == 3 ? 200.0 : 0.1);
            kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
            kf.geometry.information_imu = pgo::Matrix6::Identity() * (i == 3 ? 200.0 : 0.1);
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
            if(i == 3)
            {
                // Corrupt pose translation with NaN -> updateIsam throws -> rollback must restore streak=0/ema=0!
                kf.odom_pose_lidar.translation().x() = std::numeric_limits<double>::quiet_NaN();
            }
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        // Frame 4 has 2.5 deg too: if rollback did NOT restore streak, streak would become 2 & insert gravity!
        auto kf4 = keyframe(5.0, 2.5 * M_PI / 180.0);
        kf4.frontend_frame_id = 5;
        kf4.geometry = geometry(kf4.stamp, 5);
        kf4.geometry.mu_valid = true;
        kf4.geometry.mu.setConstant(200.0);
        kf4.geometry.A_prior_imu = pgo::Matrix6::Identity();
        kf4.geometry.information_imu = pgo::Matrix6::Identity() * 200.0;
        kf4.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
        ASSERT_TRUE(backend.enqueueKeyframe(kf4));
        backend.stop();
    }

    const auto gravity = readCsv(directory + "/gravity.csv");
    ASSERT_EQ(gravity.size(), 6u);
    EXPECT_EQ(gravity[5][4], "0");
    EXPECT_DOUBLE_EQ(std::stod(gravity[5][28]), 0.0);
    std::filesystem::remove_all(directory);
}

TEST(PgoDiagnostics, LoopDisabledKeepsVerifiedLoopsZero)
{
    char pattern[] = "/tmp/fastlio_noloop_test_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);

    PgoConfig config;
    config.enabled = true;
    config.enable_loop_factors = false;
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
        EXPECT_TRUE(snapshot.loop_constraints.empty());
    }
    const auto final_rows = readCsv(directory + "/pgo_final.csv");
    ASSERT_EQ(final_rows.size(), 2u);
    EXPECT_EQ(final_rows[1][3], "0");
    std::filesystem::remove_all(directory);
}

TEST(ConfigHygiene, AllYamlPresetsContainWiredS8KeysAndNoDeadKeys)
{
    const std::string cfg_dir = std::string(ROOT_DIR) + "config";
    const char* presets[] = {
        "avia.yaml", "geode_alpha.yaml", "geode_gamma.yaml", "hesai.yaml", "horizon.yaml",
        "marsim.yaml", "mid360.yaml", "ouster64.yaml", "velodyne.yaml"
    };
    for(const char* name : presets)
    {
        std::ifstream ifs(cfg_dir + "/" + name);
        ASSERT_TRUE(ifs.is_open()) << "Missing preset " << name;
        const std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        EXPECT_EQ(content.find("plane_drift_sigma_scale"), std::string::npos) << name;
        EXPECT_NE(content.find("gravity_arbitration_struct_sigma_scale:"), std::string::npos) << name;
        EXPECT_NE(content.find("gravity_arbitration_min_plane_tracks:"), std::string::npos) << name;
        EXPECT_NE(content.find("gravity_arbitration_strong_drift_ratio:"), std::string::npos) << name;
        EXPECT_NE(content.find("gravity_arb_max_struct_norm_res:"), std::string::npos) << name;
        EXPECT_NE(content.find("gravity_arb_min_chain_span_m:"), std::string::npos) << name;
        EXPECT_NE(content.find("gravity_arb_loop_window_kfs:"), std::string::npos) << name;
        EXPECT_NE(content.find("enable_bidirectional_plane_downweight: false"), std::string::npos) << name;
        EXPECT_NE(content.find("enable_legacy_u_struct_cap: false"), std::string::npos) << name;
        EXPECT_NE(content.find("gravity_huber_k_drift: 1.345"), std::string::npos) << name;
        EXPECT_NE(content.find("gravity_max_att_res_deg: 0.0"), std::string::npos) << name;
        EXPECT_NE(content.find("enable_inter_segment_plane_bridge:"), std::string::npos) << name;
        EXPECT_NE(content.find("plane_bridge_max_angle_deg:"), std::string::npos) << name;
        EXPECT_NE(content.find("plane_bridge_max_dist_m:"), std::string::npos) << name;
        EXPECT_NE(content.find("plane_bridge_normal_sigma_deg:"), std::string::npos) << name;
        EXPECT_NE(content.find("plane_bridge_dist_sigma_m:"), std::string::npos) << name;
        EXPECT_NE(content.find("plane_bridge_dcs_c:"), std::string::npos) << name;
        EXPECT_NE(content.find("plane_bridge_max_chain_angle_deg:"), std::string::npos) << name;
        EXPECT_NE(content.find("plane_bridge_max_parent_norm_res:"), std::string::npos) << name;
        EXPECT_NE(content.find("plane_use_centroid_dist_matching:"), std::string::npos) << name;
        EXPECT_NE(content.find("plane_bridge_use_uncertainty_scale:"), std::string::npos) << name;
        EXPECT_NE(content.find("plane_bridge_require_multi_obs:"), std::string::npos) << name;
        EXPECT_NE(content.find("structural_backend_mode: \"gauge_free\""), std::string::npos) << name;
        EXPECT_NE(content.find("reg_min_rank: 5"), std::string::npos) << name;
        EXPECT_NE(content.find("reg_min_norm_eigenvalue: 0.5"), std::string::npos) << name;
        const std::string sname(name);
        const bool is_v062_platform =
            (sname == "hesai.yaml" || sname == "geode_gamma.yaml" ||
             sname == "geode_alpha.yaml" || sname == "mid360.yaml");
        if(is_v062_platform)
        {
            EXPECT_NE(content.find("enable_three_quantity_gate: true"), std::string::npos) << name;
            EXPECT_NE(content.find("reg_min_structural_gain: 0.05"), std::string::npos) << name;
            EXPECT_NE(content.find("reg_enable_consistency_gate: true"), std::string::npos) << name;
        }
        else
        {
            EXPECT_EQ(content.find("reg_min_structural_gain:"), std::string::npos) << name;
        }
        EXPECT_EQ(content.find("reg_gain_window_pad_kfs:"), std::string::npos) << name;
        EXPECT_EQ(content.find("reg_prune_redundant_modes:"), std::string::npos) << name;
    }

    const PgoConfig defaults;
    EXPECT_FALSE(defaults.enable_bidirectional_plane_downweight);
    EXPECT_FALSE(defaults.enable_legacy_u_struct_cap);
    EXPECT_DOUBLE_EQ(defaults.gravity_huber_k_drift, 1.345);
    EXPECT_DOUBLE_EQ(defaults.structural.reg_min_structural_gain, 0.0);
    EXPECT_DOUBLE_EQ(defaults.structural.reg_min_norm_eigenvalue, 0.5);
    EXPECT_EQ(defaults.structural.reg_min_rank, 5);
}

TEST(StructuralPriors, InterSegmentPlaneFactorJacobiansAndFarOriginStability)
{
    const gtsam::Pose3 w_T_a1(gtsam::Rot3::RzRyRx(0.12, -0.05, 0.30), gtsam::Point3(-1000.0, -3.5, 0.4));
    const gtsam::Pose3 w_T_a2(gtsam::Rot3::RzRyRx(0.16, -0.08, 0.36), gtsam::Point3(-1008.2, -3.9, 0.7));
    const gtsam::OrientedPlane3 a1_plane(0.08, 0.96, 0.27, -1.75);
    const gtsam::OrientedPlane3 a2_plane(0.11, 0.94, 0.32, -1.62);
    const auto noise = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(0.026, 0.026, 0.05));

    pgo::InterSegmentPlaneFactor f4(
        gtsam::Symbol('x', 1), gtsam::Symbol('p', 0),
        gtsam::Symbol('x', 2), gtsam::Symbol('p', 1), noise);
    gtsam::Matrix H1, H2, H3, H4;
    f4.evaluateError(w_T_a1, a1_plane, w_T_a2, a2_plane, H1, H2, H3, H4);
    auto fn1 = [&](const gtsam::Pose3& p) { return f4.evaluateError(p, a1_plane, w_T_a2, a2_plane); };
    auto fn2 = [&](const gtsam::OrientedPlane3& pl) { return f4.evaluateError(w_T_a1, pl, w_T_a2, a2_plane); };
    auto fn3 = [&](const gtsam::Pose3& p) { return f4.evaluateError(w_T_a1, a1_plane, p, a2_plane); };
    auto fn4 = [&](const gtsam::OrientedPlane3& pl) { return f4.evaluateError(w_T_a1, a1_plane, w_T_a2, pl); };
    EXPECT_LT((H1 - gtsam::numericalDerivative11<gtsam::Vector, gtsam::Pose3>(fn1, w_T_a1)).cwiseAbs().maxCoeff(), 1e-6);
    EXPECT_LT((H2 - gtsam::numericalDerivative11<gtsam::Vector, gtsam::OrientedPlane3>(fn2, a1_plane)).cwiseAbs().maxCoeff(), 1e-6);
    EXPECT_LT((H3 - gtsam::numericalDerivative11<gtsam::Vector, gtsam::Pose3>(fn3, w_T_a2)).cwiseAbs().maxCoeff(), 1e-6);
    EXPECT_LT((H4 - gtsam::numericalDerivative11<gtsam::Vector, gtsam::OrientedPlane3>(fn4, a2_plane)).cwiseAbs().maxCoeff(), 1e-6);
    EXPECT_TRUE(f4.equals(*f4.clone()));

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
    constexpr int kAnchor1 = 1995;
    constexpr int kAnchor2 = 2001;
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
        if(k == kAnchor1)
        {
            vk.insert(gtsam::Symbol('p', 0), world_wall.transform(cur));
            gk.add(pgo::LocalPlaneAnchorFactor(world_wall.transform(cur).planeCoefficients(), noise, gtsam::Symbol('p', 0)));
        }
        else if(k > kAnchor1 && k < kAnchor2)
        {
            const gtsam::Pose3 a1_est = isam.calculateEstimate<gtsam::Pose3>(gtsam::Symbol('x', kAnchor1));
            gk.add(pgo::LocalPlane3Factor(
                world_wall.transform(cur).planeCoefficients(), noise,
                gtsam::Symbol('x', k), gtsam::Symbol('x', kAnchor1), gtsam::Symbol('p', 0)));
            (void)a1_est;
        }
        else if(k == kAnchor2)
        {
            vk.insert(gtsam::Symbol('p', 1), world_wall.transform(cur));
            gk.add(pgo::LocalPlaneAnchorFactor(world_wall.transform(cur).planeCoefficients(), noise, gtsam::Symbol('p', 1)));
            gk.add(pgo::InterSegmentPlaneFactor(
                gtsam::Symbol('x', kAnchor1), gtsam::Symbol('p', 0),
                gtsam::Symbol('x', kAnchor2), gtsam::Symbol('p', 1), noise));
        }
        else if(k > kAnchor2)
        {
            gk.add(pgo::LocalPlane3Factor(
                world_wall.transform(cur).planeCoefficients(), noise,
                gtsam::Symbol('x', k), gtsam::Symbol('x', kAnchor2), gtsam::Symbol('p', 1)));
        }
        EXPECT_NO_THROW(isam.update(gk, vk)) << "Failed at step " << k;
    }
}

TEST(StructuralPriorManagerTest, InterSegmentBridgeConnectsStraightWallAndRejectsBendAndGravityChange)
{
    auto make_world_plane_cloud = [](const Eigen::Vector3d& n_w_raw, const double d_w, const Eigen::Isometry3d& pose) {
        const Eigen::Vector3d n_w = n_w_raw.normalized();
        Eigen::Vector3d ref = (std::abs(n_w.x()) < 0.8) ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitZ();
        const Eigen::Vector3d u = ref.cross(n_w).normalized();
        const Eigen::Vector3d v = n_w.cross(u).normalized();
        const Eigen::Vector3d c_proj = pose.translation() - (n_w.dot(pose.translation()) + d_w) * n_w;
        pcl::PointCloud<pcl::PointXYZINormal>::Ptr c(new pcl::PointCloud<pcl::PointXYZINormal>());
        for(double s = -3.0; s <= 3.0; s += 0.25)
        {
            for(double t = -1.5; t <= 1.5; t += 0.25)
            {
                const Eigen::Vector3d pw = c_proj + s * u + t * v;
                const Eigen::Vector3d pl = pose.inverse() * pw;
                pcl::PointXYZINormal pt{};
                pt.x = static_cast<float>(pl.x());
                pt.y = static_cast<float>(pl.y());
                pt.z = static_cast<float>(pl.z());
                c->push_back(pt);
            }
        }
        return c;
    };

    const auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 0.01, 0.01, 0.01, 0.01, 0.01, 0.01).finished());
    pgo::GeometrySnapshot geo = geometry(1.0, 1);
    geo.mu_valid = true;
    geo.mu.setConstant(0.0);

    auto run_case = [&](const double bend_deg, const double tilt_const_deg, const double odom_pitch_drift_deg,
                        const bool use_grav_hint, std::size_t& bridges_out, double& bridge_sn_deg_out) {
        pgo::StructuralPriorConfig cfg;
        cfg.structural_backend_mode = "legacy_anchored";
        cfg.enable_plane_priors = true;
        cfg.plane_min_track_obs = 2;
        cfg.plane_max_segment_arc_m = 4.0;
        cfg.plane_dcs_c = 1.5;
        cfg.enable_plane_gravity_invariance = use_grav_hint;
        cfg.plane_gravity_base_sigma_deg = 0.5;
        cfg.enable_inter_segment_plane_bridge = true;
        cfg.plane_bridge_max_angle_deg = 3.5;
        cfg.plane_bridge_max_dist_m = 0.15;
        cfg.plane_bridge_normal_sigma_deg = 1.5;
        cfg.plane_bridge_dist_sigma_m = 0.05;
        cfg.plane_bridge_dcs_c = 1.5;
        cfg.plane_bridge_use_uncertainty_scale = false;
        pgo::StructuralPriorManager manager(cfg);

        gtsam::ISAM2 isam;
        gtsam::Values est;
        const Eigen::Vector3d n0 =
            (Eigen::AngleAxisd(tilt_const_deg * M_PI / 180.0, Eigen::Vector3d::UnitX()) *
             Eigen::Vector3d(0.0, 1.0, 0.0)).normalized();
        const double d0 = -2.5;
        const Eigen::Vector3d n1 =
            (Eigen::AngleAxisd(bend_deg * M_PI / 180.0, Eigen::Vector3d::UnitZ()) * n0).normalized();

        for(int k = 0; k < 5; ++k)
        {
            const double arc = 1.5 * k;
            const double pitch = (k >= 3 ? odom_pitch_drift_deg : 0.0) * M_PI / 180.0;
            const Eigen::Isometry3d pose = Eigen::Translation3d(arc, 0.0, 0.0) *
                Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitX());
            const gtsam::Pose3 gp(gtsam::Rot3(pose.linear()), gtsam::Point3(pose.translation()));
            gtsam::NonlinearFactorGraph gk;
            gtsam::Values vk;
            vk.insert(gtsam::Symbol('x', k), gp);
            if(k == 0)
            {
                gk.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gp, prior_noise));
            }
            else
            {
                const auto prev_gp = est.at<gtsam::Pose3>(gtsam::Symbol('x', k - 1));
                gk.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k), prev_gp.between(gp), prior_noise));
            }
            const Eigen::Vector3d nw = (k >= 3) ? n1 : n0;
            const double dw = (k >= 3 && std::abs(bend_deg) > 1.0)
                ? -nw.dot(pose.translation() + Eigen::Vector3d(0.0, 2.5, 0.0))
                : d0;
            const pgo::MeasuredGravityHint gh{
                use_grav_hint,
                pose.linear().transpose() * Eigen::Vector3d(0.0, 0.0, 1.0),
                0.002};
            // On the fake-continuous curved case with odom_pitch_drift_deg != 0, rotate LiDAR wall relative to gravity!
            Eigen::Isometry3d meas_pose = pose;
            if(std::abs(odom_pitch_drift_deg) > 1e-3 && k >= 3)
            {
                meas_pose = Eigen::Translation3d(arc, 0.0, 0.0) * Eigen::Isometry3d::Identity();
            }
            const auto rep = manager.processKeyframe(
                k, arc, pose, make_world_plane_cloud(nw, dw, meas_pose), geo, nullptr, false,
                isam, gk, vk, est, use_grav_hint ? &gh : nullptr);
            for(const auto& fac : gk)
            {
                if(auto* br = dynamic_cast<const pgo::InterSegmentPlaneFactor*>(fac.get()))
                {
                    auto rob = boost::dynamic_pointer_cast<const gtsam::noiseModel::Robust>(br->noiseModel());
                    ASSERT_NE(rob, nullptr);
                    auto diag = boost::dynamic_pointer_cast<const gtsam::noiseModel::Diagonal>(rob->noise());
                    ASSERT_NE(diag, nullptr);
                    bridge_sn_deg_out = diag->sigmas()(0) * 180.0 / M_PI;
                }
            }
            (void)rep;
            isam.update(gk, vk);
            est = isam.calculateEstimate();
        }
        bridges_out = manager.totalPlaneBridgesAdded();
    };

    std::size_t b_straight = 0, b_bend = 0, b_tilt = 0, b_grav_mismatch = 0;
    double sn_straight = 0.0, sn_bend = 0.0, sn_tilt = 0.0, sn_gm = 0.0;
    run_case(0.0, 0.0, 0.0, false, b_straight, sn_straight);
    EXPECT_EQ(b_straight, 1u);
    EXPECT_NEAR(sn_straight, 1.5, 1e-4);

    run_case(12.0, 0.0, 0.0, false, b_bend, sn_bend);
    EXPECT_EQ(b_bend, 0u);

    // Zero-Manhattan: 20 deg constant tilted flat wall stays invariant across segment split!
    run_case(0.0, 20.0, 0.0, true, b_tilt, sn_tilt);
    EXPECT_EQ(b_tilt, 1u);
    EXPECT_NEAR(sn_tilt, 1.5, 1e-4);

    // Odom rolls 5 deg so world wall appears continuous, while actual wall-to-gravity angle jumps 5 deg -> rejected!
    run_case(0.0, 0.0, 5.0, true, b_grav_mismatch, sn_gm);
    EXPECT_EQ(b_grav_mismatch, 0u);
}

TEST(StructuralPriorManagerTest, InterSegmentBridgeReducesMultiSegmentPitchDrift)
{
    auto make_corridor_floor_ceiling = [](const Eigen::Isometry3d& true_pose) {
        pcl::PointCloud<pcl::PointXYZINormal>::Ptr c(new pcl::PointCloud<pcl::PointXYZINormal>());
        for(double z_w : {-1.5, 2.5})
        {
            for(double x = -3.0; x <= 3.0; x += 0.25)
            {
                for(double y = -2.0; y <= 2.0; y += 0.25)
                {
                    const Eigen::Vector3d pw(true_pose.translation().x() + x, y, z_w);
                    const Eigen::Vector3d pl = true_pose.inverse() * pw;
                    pcl::PointXYZINormal pt{};
                    pt.x = static_cast<float>(pl.x());
                    pt.y = static_cast<float>(pl.y());
                    pt.z = static_cast<float>(pl.z());
                    c->push_back(pt);
                }
            }
        }
        return c;
    };

    auto run_corridor = [&](const bool enable_bridge, double& final_pitch_deg_out,
                            double& final_z_err_out, std::size_t& bridges_out) {
        pgo::StructuralPriorConfig cfg;
        cfg.structural_backend_mode = "legacy_anchored";
        cfg.enable_plane_priors = true;
        cfg.plane_min_track_obs = 2;
        cfg.plane_max_segment_arc_m = 6.0;
        cfg.plane_dcs_c = 1.5;
        cfg.enable_inter_segment_plane_bridge = enable_bridge;
        cfg.plane_bridge_max_angle_deg = 6.0;
        cfg.plane_bridge_max_chain_angle_deg = 8.0;
        cfg.plane_bridge_max_dist_m = 0.25;
        cfg.plane_bridge_normal_sigma_deg = 1.0;
        cfg.plane_bridge_dist_sigma_m = 0.04;
        cfg.plane_bridge_dcs_c = 1.5;
        pgo::StructuralPriorManager manager(cfg);

        const auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
            (gtsam::Vector(6) << 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4).finished());
        const auto odom_noise = gtsam::noiseModel::Diagonal::Sigmas(
            (gtsam::Vector(6) << 0.02, 0.02, 0.02, 0.05, 0.05, 0.05).finished());

        pgo::GeometrySnapshot geo = geometry(1.0, 1);
        geo.mu_valid = true;
        geo.mu.setConstant(0.0);

        gtsam::ISAM2 isam;
        gtsam::Values est;
        for(int k = 0; k <= 24; ++k)
        {
            const Eigen::Isometry3d true_pose = Eigen::Translation3d(1.0 * k, 0.0, 0.0) * Eigen::Isometry3d::Identity();
            gtsam::NonlinearFactorGraph gk;
            gtsam::Values vk;
            Eigen::Isometry3d init_pose = Eigen::Isometry3d::Identity();
            if(k == 0)
            {
                const gtsam::Pose3 gp0;
                vk.insert(gtsam::Symbol('x', 0), gp0);
                gk.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gp0, prior_noise));
            }
            else
            {
                const double step_pitch_rad = (k >= 2 ? -0.25 : 0.0) * M_PI / 180.0;
                const gtsam::Pose3 rel_odom(gtsam::Rot3::Ry(step_pitch_rad), gtsam::Point3(1.0, 0.0, 0.0));
                const gtsam::Pose3 prev_est = est.at<gtsam::Pose3>(gtsam::Symbol('x', k - 1));
                const gtsam::Pose3 cur_init = prev_est.compose(rel_odom);
                init_pose.matrix() = cur_init.matrix();
                vk.insert(gtsam::Symbol('x', k), cur_init);
                gk.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k), rel_odom, odom_noise));
            }
            (void)manager.processKeyframe(
                k, 1.0 * k, init_pose, make_corridor_floor_ceiling(true_pose),
                geo, nullptr, false, isam, gk, vk, est, nullptr);
            isam.update(gk, vk);
            est = isam.calculateEstimate();
        }
        const gtsam::Pose3 final_p = est.at<gtsam::Pose3>(gtsam::Symbol('x', 24));
        const Eigen::Vector3d fwd = final_p.rotation().matrix() * Eigen::Vector3d::UnitX();
        final_pitch_deg_out = std::asin(std::clamp(-fwd.z(), -1.0, 1.0)) * 180.0 / M_PI;
        final_z_err_out = final_p.translation().z();
        bridges_out = manager.totalPlaneBridgesAdded();
    };

    double pitch_off = 0.0, z_off = 0.0, pitch_on = 0.0, z_on = 0.0;
    std::size_t bridges_off = 0, bridges_on = 0;
    run_corridor(false, pitch_off, z_off, bridges_off);
    run_corridor(true, pitch_on, z_on, bridges_on);
    EXPECT_EQ(bridges_off, 0u);
    EXPECT_GE(bridges_on, 4u);
    EXPECT_LT(std::abs(pitch_on), std::abs(pitch_off));
    EXPECT_LT(std::abs(z_on), std::abs(z_off));
}

TEST(PgoDiagnostics, ArbitrationDoesNotCapWithoutResidualStats)
{
    char pattern[] = "/tmp/fastlio_arb_nostats_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);

    PgoConfig config;
    config.enabled = true;
    config.enable_gravity_factors = true;
    config.enable_mu_gravity_gating = true;
    config.gravity_mu_thresh = 1.0;
    config.gravity_mu_hard_cutoff = 50.0;
    config.enable_prior_arbitration = true;
    config.enable_legacy_u_struct_cap = true;
    config.gravity_arbitration_min_plane_tracks = 2;
    config.gravity_arb_min_chain_span_m = 0.0;
    config.gravity_arb_min_consistent_frames = 1;
    config.gravity_arb_deadzone_lo_deg = 1.8;
    config.gravity_arb_deadzone_hi_deg = 2.6;
    config.gravity_arb_ema_alpha = 1.0;
    config.gravity_drift_confirm_frames = 3;
    config.gravity_consensus_frames = 3;
    config.structural.enable_plane_priors = true;
    config.structural.plane_min_track_obs = 2;
    config.structural.plane_residual_window_frames = 3;
    config.structural.plane_max_gap_keyframes = 10;
    config.diagnostics_directory = directory;

    auto make_corridor = []() {
        auto c = boost::make_shared<pcl::PointCloud<PointType>>();
        for(double x = -3.0; x <= 3.0; x += 0.25)
            for(double z = -1.2; z <= 2.4; z += 0.25)
            {
                PointType l{}, r{};
                l.x = static_cast<float>(x); l.y = 2.5f;  l.z = static_cast<float>(z);
                r.x = static_cast<float>(x); r.y = -2.5f; r.z = static_cast<float>(z);
                c->push_back(l);
                c->push_back(r);
            }
        return c;
    };

    {
        PgoBackend backend(config);
        backend.start();
        for(int i = 0; i < 10; ++i)
        {
            const double pitch = (i >= 7) ? 2.5 : 0.0;
            auto kf = keyframe(1.0 + i, pitch * M_PI / 180.0);
            kf.odom_pose_lidar = Eigen::Translation3d(0.4 * i, 0.0, 0.0) *
                Eigen::AngleAxisd(pitch * M_PI / 180.0, Eigen::Vector3d::UnitY());
            // Keep initialized tracks present via frame 2, then send empty clouds on frames 3..9 so residual window expires
            kf.cloud_lidar = (i <= 2) ? make_corridor() : boost::make_shared<pcl::PointCloud<PointType>>();
            kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
            kf.geometry = geometry(kf.stamp, kf.frontend_frame_id);
            kf.geometry.mu_valid = true;
            kf.geometry.mu.setConstant(i >= 7 ? 45.0 : 0.1);
            kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
            kf.geometry.information_imu = pgo::Matrix6::Identity() * (i >= 7 ? 45.0 : 0.1);
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        backend.stop();
    }
    const auto gravity = readCsv(directory + "/gravity.csv");
    ASSERT_EQ(gravity.size(), 11u);
    EXPECT_EQ(gravity[9][4], "1");   // frame 8 (streak=2)
    EXPECT_EQ(gravity[9][31], "0");  // NO cap because residual window expired (no stats!)
    EXPECT_EQ(gravity[10][4], "1");
    EXPECT_EQ(gravity[10][31], "0");
    std::filesystem::remove_all(directory);
}

TEST(PgoDiagnostics, ArbitrationRejectsShortSpanTracks)
{
    char pattern[] = "/tmp/fastlio_arb_span_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);

    PgoConfig config;
    config.enabled = true;
    config.enable_gravity_factors = true;
    config.enable_mu_gravity_gating = true;
    config.gravity_mu_thresh = 1.0;
    config.gravity_mu_hard_cutoff = 50.0;
    config.enable_prior_arbitration = true;
    config.enable_legacy_u_struct_cap = true;
    config.gravity_arbitration_min_plane_tracks = 2;
    config.gravity_arb_min_chain_span_m = 4.0;
    config.gravity_arb_min_consistent_frames = 1;
    config.gravity_arb_deadzone_lo_deg = 1.8;
    config.gravity_arb_deadzone_hi_deg = 2.6;
    config.gravity_arb_ema_alpha = 1.0;
    config.gravity_drift_confirm_frames = 3;
    config.gravity_consensus_frames = 3;
    config.structural.enable_plane_priors = true;
    config.structural.plane_min_track_obs = 2;
    config.diagnostics_directory = directory;

    auto make_corridor = []() {
        auto c = boost::make_shared<pcl::PointCloud<PointType>>();
        for(double x = -3.0; x <= 3.0; x += 0.25)
            for(double z = -1.2; z <= 2.4; z += 0.25)
            {
                PointType l{}, r{};
                l.x = static_cast<float>(x); l.y = 2.5f;  l.z = static_cast<float>(z);
                r.x = static_cast<float>(x); r.y = -2.5f; r.z = static_cast<float>(z);
                c->push_back(l);
                c->push_back(r);
            }
        return c;
    };

    {
        PgoBackend backend(config);
        backend.start();
        for(int i = 0; i < 8; ++i)
        {
            const double pitch = (i >= 5) ? 2.5 : 0.0;
            auto kf = keyframe(1.0 + i, pitch * M_PI / 180.0);
            // Total arc by i=7 is only 1.4 m (< 4.0 m min_chain_span_m)
            kf.odom_pose_lidar = Eigen::Translation3d(0.2 * i, 0.0, 0.0) *
                Eigen::AngleAxisd(pitch * M_PI / 180.0, Eigen::Vector3d::UnitY());
            kf.cloud_lidar = make_corridor();
            kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
            kf.geometry = geometry(kf.stamp, kf.frontend_frame_id);
            kf.geometry.mu_valid = true;
            kf.geometry.mu.setConstant(i >= 5 ? 45.0 : 0.1);
            kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
            kf.geometry.information_imu = pgo::Matrix6::Identity() * (i >= 5 ? 45.0 : 0.1);
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        backend.stop();
    }
    const auto gravity = readCsv(directory + "/gravity.csv");
    ASSERT_EQ(gravity.size(), 9u);
    EXPECT_GE(std::stoi(gravity[7][29]), 2);  // tracks initialized
    EXPECT_EQ(gravity[7][31], "0");           // short span -> NOT capped!
    EXPECT_LT(std::stod(gravity[7][36]), 4.0);
    std::filesystem::remove_all(directory);
}

TEST(StructuralPriorManagerTest, UninflatedResidualAvoidsCircularityAndArbDownweightsNonAnchorOnly)
{
    pgo::StructuralPriorConfig cfg;
    cfg.structural_backend_mode = "legacy_anchored";
    cfg.enable_plane_priors = true;
    cfg.plane_min_track_obs = 2;
    cfg.plane_normal_sigma_deg = 2.0;
    cfg.plane_dist_sigma_m = 0.04;
    cfg.plane_dcs_c = 1.5;
    cfg.enable_plane_gravity_invariance = true;
    cfg.plane_gravity_base_sigma_deg = 1.0;
    cfg.plane_gravity_scale_deg = 1.0;
    cfg.plane_gravity_max_inflate = 4.0;
    pgo::StructuralPriorManager manager(cfg);

    auto make_wall = [](const Eigen::Vector3d& n_vec) {
        Eigen::Vector3d n = n_vec.normalized();
        Eigen::Vector3d u = Eigen::Vector3d::UnitX();
        Eigen::Vector3d v = n.cross(u).normalized();
        pcl::PointCloud<pcl::PointXYZINormal>::Ptr c(new pcl::PointCloud<pcl::PointXYZINormal>());
        for(double s = -3.0; s <= 3.0; s += 0.25)
            for(double t = -1.5; t <= 1.5; t += 0.25)
            {
                const Eigen::Vector3d p = (-2.5) * n + s * u + t * v;
                pcl::PointXYZINormal pt{};
                pt.x = static_cast<float>(p.x());
                pt.y = static_cast<float>(p.y());
                pt.z = static_cast<float>(p.z());
                c->push_back(pt);
            }
        return c;
    };

    gtsam::ISAM2 isam;
    gtsam::NonlinearFactorGraph g0, g1, g2;
    gtsam::Values v0, v1, v2;
    const auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 0.01, 0.01, 0.01, 0.01, 0.01, 0.01).finished());
    v0.insert(gtsam::Symbol('x', 0), gtsam::Pose3());
    g0.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gtsam::Pose3(), prior_noise));
    pgo::GeometrySnapshot geo = geometry(1.0, 1);
    geo.mu_valid = true;
    geo.mu.setConstant(0.0);
    const pgo::MeasuredGravityHint gh{true, Eigen::Vector3d(0.0, 0.0, 1.0), 0.005};
    manager.processKeyframe(
        0, 0.0, Eigen::Isometry3d::Identity(), make_wall(Eigen::Vector3d(0.0, 1.0, 0.0)),
        geo, nullptr, false, isam, g0, v0, gtsam::Values(), &gh, 2.5);
    isam.update(g0, v0);
    gtsam::Values est = isam.calculateEstimate();

    const double bend = 5.0 * M_PI / 180.0;
    const gtsam::Pose3 gp1(gtsam::Rot3(), gtsam::Point3(1.0, 0.0, 0.0));
    v1.insert(gtsam::Symbol('x', 1), gp1);
    g1.add(gtsam::BetweenFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gtsam::Symbol('x', 1), gp1, prior_noise));
    const Eigen::Isometry3d p1 = Eigen::Translation3d(1.0, 0.0, 0.0) * Eigen::Isometry3d::Identity();
    manager.processKeyframe(
        1, 1.0, p1, make_wall(Eigen::Vector3d(0.0, std::cos(bend), std::sin(bend))),
        geo, nullptr, false, isam, g1, v1, est, &gh, 2.5);

    const double base_sn = 2.0 * M_PI / 180.0;
    for(const auto& factor : g1)
    {
        if(auto* anc = dynamic_cast<const pgo::LocalPlaneAnchorFactor*>(factor.get()))
        {
            auto diag = boost::dynamic_pointer_cast<const gtsam::noiseModel::Diagonal>(anc->noiseModel());
            ASSERT_NE(diag, nullptr);
            EXPECT_NEAR(diag->sigmas()(0), base_sn, 1e-4); // anchor stays uninflated!
        }
        else if(auto* rel = dynamic_cast<const pgo::LocalPlane3Factor*>(factor.get()))
        {
            auto rob = boost::dynamic_pointer_cast<const gtsam::noiseModel::Robust>(rel->noiseModel());
            ASSERT_NE(rob, nullptr);
            auto diag = boost::dynamic_pointer_cast<const gtsam::noiseModel::Diagonal>(rob->noise());
            ASSERT_NE(diag, nullptr);
            EXPECT_GT(diag->sigmas()(0), base_sn * 4.0); // grav_inv * arb_scale(2.5)
        }
    }

    isam.update(g1, v1);
    est = isam.calculateEstimate();
    const gtsam::Pose3 gp2(gtsam::Rot3(), gtsam::Point3(2.0, 0.0, 0.0));
    v2.insert(gtsam::Symbol('x', 2), gp2);
    g2.add(gtsam::BetweenFactor<gtsam::Pose3>(gtsam::Symbol('x', 1), gtsam::Symbol('x', 2), gp1.between(gp2), prior_noise));
    const Eigen::Isometry3d p2 = Eigen::Translation3d(2.0, 0.0, 0.0) * Eigen::Isometry3d::Identity();
    manager.processKeyframe(
        2, 2.0, p2, make_wall(Eigen::Vector3d(0.0, std::cos(bend), std::sin(bend))),
        geo, nullptr, false, isam, g2, v2, est, &gh, 2.5);

    // 5 deg / 2 deg = 2.5 -> uninflated residual must NOT shrink with grav_inv_scale/arb_scale!
    EXPECT_GT(manager.currentRollPitchSupport(2).median_plane_norm_res, 1.5);
}

TEST(PgoDiagnostics, BidirectionalArbitrationDownweightsNoisyPlanes)
{
    char pattern[] = "/tmp/fastlio_arb_bidir_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);

    PgoConfig config;
    config.enabled = true;
    config.enable_gravity_factors = true;
    config.enable_mu_gravity_gating = true;
    config.gravity_mu_thresh = 1.0;
    config.gravity_mu_hard_cutoff = 50.0;
    config.enable_prior_arbitration = true;
    config.enable_legacy_u_struct_cap = true;
    config.enable_bidirectional_plane_downweight = true;
    config.plane_arb_gain = 1.0;
    config.plane_arb_max_sigma_scale = 3.0;
    config.gravity_arb_max_struct_norm_res = 0.8;
    config.gravity_arb_deadzone_lo_deg = 1.8;
    config.gravity_arb_deadzone_hi_deg = 2.6;
    config.gravity_arb_ema_alpha = 1.0;
    config.gravity_consensus_frames = 3;
    config.structural.enable_plane_priors = true;
    config.structural.plane_min_track_obs = 2;
    config.diagnostics_directory = directory;

    auto make_wall_cloud = [](const double bend_deg) {
        const double b = bend_deg * M_PI / 180.0;
        const Eigen::Vector3d n(0.0, std::cos(b), std::sin(b));
        const Eigen::Vector3d u = Eigen::Vector3d::UnitX();
        const Eigen::Vector3d v = n.cross(u).normalized();
        auto c = boost::make_shared<pcl::PointCloud<PointType>>();
        for(double s = -3.0; s <= 3.0; s += 0.25)
            for(double t = -1.5; t <= 1.5; t += 0.25)
            {
                const Eigen::Vector3d p = (-2.5) * n + s * u + t * v;
                PointType pt{};
                pt.x = static_cast<float>(p.x());
                pt.y = static_cast<float>(p.y());
                pt.z = static_cast<float>(p.z());
                c->push_back(pt);
            }
        return c;
    };

    {
        PgoBackend backend(config);
        backend.start();
        // Clean gravity (0.5 deg), but plane residual jumps by 5 deg (>0.8 norm res)
        for(int i = 0; i < 6; ++i)
        {
            auto kf = keyframe(1.0 + i, 0.0);
            kf.odom_pose_lidar = Eigen::Translation3d(0.8 * i, 0.0, 0.0) * Eigen::Isometry3d::Identity();
            kf.cloud_lidar = make_wall_cloud(i >= 2 ? 5.0 : 0.0);
            kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
            kf.geometry = geometry(kf.stamp, kf.frontend_frame_id);
            kf.geometry.mu_valid = true;
            kf.geometry.mu.setConstant(0.1);
            kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
            kf.geometry.information_imu = pgo::Matrix6::Identity() * 0.1;
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        backend.stop();
    }

    const auto gravity = readCsv(directory + "/gravity.csv");
    ASSERT_EQ(gravity.size(), 7u);
    EXPECT_GT(std::stod(gravity[4][32]), 1.2); // plane_arb_scale > 1.0 when r_p >> r_g
    std::filesystem::remove_all(directory);
}

TEST(PgoDiagnostics, ArbitrationLoopOverrideExpiresOutsideWindow)
{
    char pattern[] = "/tmp/fastlio_arb_loopwin_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);

    PgoConfig config;
    config.enabled = true;
    config.enable_gravity_factors = true;
    config.enable_mu_gravity_gating = true;
    config.gravity_mu_thresh = 1.0;
    config.gravity_mu_hard_cutoff = 50.0;
    config.enable_prior_arbitration = true;
    config.enable_legacy_u_struct_cap = true;
    config.gravity_arb_min_chain_span_m = 0.5;
    config.gravity_arb_min_consistent_frames = 2;
    config.gravity_arb_loop_window_kfs = 2;
    config.gravity_arb_deadzone_lo_deg = 1.8;
    config.gravity_arb_deadzone_hi_deg = 2.6;
    config.gravity_arb_ema_alpha = 1.0;
    config.gravity_arb_ema_tau_sec = 0.1;
    config.gravity_drift_confirm_frames = 3;
    config.gravity_consensus_frames = 3;
    config.enable_loop_factors = true;
    config.loop_min_index_gap = 1;
    config.loop_min_time_gap = 0.0;
    config.loop_submap_half_width = 0;
    config.keyframe_voxel_leaf = 0.0;
    config.gicp_voxel_leaf = 0.25;
    config.icp_min_inliers = 100;
    config.structural.enable_plane_priors = true;
    config.structural.plane_min_track_obs = 2;
    config.diagnostics_directory = directory;

    auto make_rich_corridor = []() {
        auto c = boost::make_shared<pcl::PointCloud<PointType>>();
        for(double x = -3.0; x <= 3.0; x += 0.25)
            for(double z = -1.2; z <= 2.4; z += 0.25)
            {
                PointType l{}, r{}, b{};
                l.x = static_cast<float>(x); l.y = 2.5f;  l.z = static_cast<float>(z);
                r.x = static_cast<float>(x); r.y = -2.5f; r.z = static_cast<float>(z);
                b.x = 3.2f; b.y = static_cast<float>(x * 0.5); b.z = static_cast<float>(z);
                c->push_back(l);
                c->push_back(r);
                c->push_back(b);
            }
        return c;
    };

    {
        PgoBackend backend(config);
        backend.start();
        for(int i = 0; i < 10; ++i)
        {
            const double pitch = (i >= 8) ? 2.5 : 0.0;
            // Drive out to 2.4 then revisit near 0 at i=3 so a loop triggers early (source=3), then proceed
            const double x = (i == 3) ? 0.5 : (0.8 * i);
            auto kf = keyframe(1.0 + i, pitch * M_PI / 180.0);
            kf.odom_pose_lidar = Eigen::Translation3d(x, 0.0, 0.0) *
                Eigen::AngleAxisd(pitch * M_PI / 180.0, Eigen::Vector3d::UnitY());
            kf.cloud_lidar = make_rich_corridor();
            kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
            kf.geometry = geometry(kf.stamp, kf.frontend_frame_id);
            kf.geometry.mu_valid = true;
            kf.geometry.mu.setConstant(i >= 8 ? 45.0 : 0.1);
            kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
            kf.geometry.information_imu = pgo::Matrix6::Identity() * (i >= 8 ? 45.0 : 0.1);
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
            if(i == 3) std::this_thread::sleep_for(std::chrono::milliseconds(80));
        }
        backend.stop();
        PgoSnapshot snap;
        ASSERT_TRUE(backend.getSnapShot(snap));
        ASSERT_GE(snap.loop_constraints.size(), 1u);
    }

    const auto gravity = readCsv(directory + "/gravity.csv");
    ASSERT_EQ(gravity.size(), 11u);
    // By frame 9 (i=9), loop window (<=2 KFs) has long expired -> cap RE-ENGAGES cleanly!
    EXPECT_EQ(gravity[10][4], "1");
    EXPECT_EQ(gravity[10][31], "1");
    std::filesystem::remove_all(directory);
}

TEST(PgoDiagnostics, GravityActiveAbove15DegWithAdaptiveHuber)
{
    char pattern[] = "/tmp/fastlio_grav_gt15_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);

    PgoConfig config;
    config.enabled = true;
    config.enable_gravity_factors = true;
    config.enable_mu_gravity_gating = true;
    config.gravity_mu_thresh = 1.0;
    config.gravity_mu_hard_cutoff = 50.0;
    config.enable_prior_arbitration = true;
    config.enable_legacy_u_struct_cap = true;
    config.gravity_max_att_res_deg = 0.0;
    config.gravity_arb_deadzone_lo_deg = 1.8;
    config.gravity_arb_deadzone_hi_deg = 2.6;
    config.gravity_arb_ema_alpha = 1.0;
    config.gravity_drift_confirm_frames = 2;
    config.gravity_consensus_frames = 3;
    config.gravity_huber_k_base = 1.345;
    config.gravity_huber_k_drift = 4.5;
    config.odom_covariance.rotation_sigma = 0.15;
    config.diagnostics_directory = directory;

    {
        PgoBackend backend(config);
        backend.start();
        const double pitches_deg[6] = {0.0, 0.0, 0.0, 25.0, 25.0, 25.0};
        for(int i = 0; i < 6; ++i)
        {
            auto kf = keyframe(1.0 + i, pitches_deg[i] * M_PI / 180.0);
            kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
            kf.geometry = geometry(kf.stamp, kf.frontend_frame_id);
            kf.geometry.mu_valid = true;
            kf.geometry.mu.setConstant(i >= 3 ? 45.0 : 0.1);
            kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
            kf.geometry.information_imu = pgo::Matrix6::Identity() * (i >= 3 ? 45.0 : 0.1);
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        backend.stop();
        PgoSnapshot snap;
        ASSERT_TRUE(backend.getSnapShot(snap));
        ASSERT_EQ(snap.optimized_poses.size(), 6u);
        // Gravity pulled the 25-deg pitched pose back near level
        const Eigen::Vector3d down_final =
            snap.optimized_poses.back().linear() * Eigen::Vector3d(0.0, 0.0, -1.0);
        const double tilt_deg = std::acos(std::clamp(down_final.dot(Eigen::Vector3d(0.0, 0.0, -1.0)), -1.0, 1.0)) * 180.0 / M_PI;
        EXPECT_LT(tilt_deg, 10.0);
    }

    const auto gravity = readCsv(directory + "/gravity.csv");
    ASSERT_EQ(gravity.size(), 7u);
    EXPECT_EQ(gravity[5][4], "1"); // 25 deg NOT dropped by 15-deg cliff!
    EXPECT_EQ(gravity[6][4], "1");
    std::filesystem::remove_all(directory);
}

TEST(StructuralPriorManagerTest, InterSegmentBridgeMultiObsRejectsFalsePositiveAndScalesSigma)
{
    auto make_world_plane_cloud = [](const Eigen::Vector3d& n_w_raw, const double d_w, const Eigen::Isometry3d& pose) {
        const Eigen::Vector3d n_w = n_w_raw.normalized();
        Eigen::Vector3d ref = (std::abs(n_w.x()) < 0.8) ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitZ();
        const Eigen::Vector3d u = ref.cross(n_w).normalized();
        const Eigen::Vector3d v = n_w.cross(u).normalized();
        const Eigen::Vector3d c_proj = pose.translation() - (n_w.dot(pose.translation()) + d_w) * n_w;
        pcl::PointCloud<pcl::PointXYZINormal>::Ptr c(new pcl::PointCloud<pcl::PointXYZINormal>());
        for(double s = -3.0; s <= 3.0; s += 0.25)
            for(double t = -1.5; t <= 1.5; t += 0.25)
            {
                const Eigen::Vector3d pw = c_proj + s * u + t * v;
                const Eigen::Vector3d pl = pose.inverse() * pw;
                pcl::PointXYZINormal pt{};
                pt.x = static_cast<float>(pl.x());
                pt.y = static_cast<float>(pl.y());
                pt.z = static_cast<float>(pl.z());
                c->push_back(pt);
            }
        return c;
    };

    const auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 0.01, 0.01, 0.01, 0.01, 0.01, 0.01).finished());
    pgo::GeometrySnapshot geo = geometry(1.0, 1);
    geo.mu_valid = true;
    geo.mu.setConstant(0.0);

    // Part A: Child seam frame k=3 matches parent (0 deg), but k=4 offsets by 0.45 m -> multi-obs gating rejects!
    {
        pgo::StructuralPriorConfig cfg;
        cfg.structural_backend_mode = "legacy_anchored";
        cfg.enable_plane_priors = true;
        cfg.plane_min_track_obs = 2;
        cfg.plane_max_segment_arc_m = 4.0;
        cfg.enable_inter_segment_plane_bridge = true;
        cfg.plane_bridge_max_angle_deg = 3.5;
        cfg.plane_bridge_max_dist_m = 0.15;
        cfg.plane_bridge_require_multi_obs = true;
        pgo::StructuralPriorManager manager(cfg);

        gtsam::ISAM2 isam;
        gtsam::Values est;
        int rejected = 0;
        for(int k = 0; k < 5; ++k)
        {
            const double arc = 1.5 * k;
            const Eigen::Isometry3d pose = Eigen::Translation3d(arc, 0.0, 0.0) * Eigen::Isometry3d::Identity();
            const gtsam::Pose3 gp(gtsam::Rot3(), gtsam::Point3(arc, 0.0, 0.0));
            gtsam::NonlinearFactorGraph gk;
            gtsam::Values vk;
            vk.insert(gtsam::Symbol('x', k), gp);
            if(k == 0) gk.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gp, prior_noise));
            else gk.add(gtsam::BetweenFactor<gtsam::Pose3>(
                gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k), est.at<gtsam::Pose3>(gtsam::Symbol('x', k - 1)).between(gp), prior_noise));
            // At k=3 d=-2.5 (seam matches), at k=4 bend 4 deg (within 6 deg track matching, outside 3.5 deg bridge!)
            const double b = (k == 4) ? (4.5 * M_PI / 180.0) : 0.0;
            const Eigen::Vector3d nw(0.0, std::cos(b), std::sin(b));
            const auto rep = manager.processKeyframe(
                k, arc, pose, make_world_plane_cloud(nw, -2.5, pose), geo, nullptr, false, isam, gk, vk, est, nullptr);
            rejected += rep.plane_bridges_rejected_multi_obs;
            isam.update(gk, vk);
            est = isam.calculateEstimate();
        }
        EXPECT_EQ(manager.totalPlaneBridgesAdded(), 0u);
        EXPECT_GE(rejected, 1);
    }

    // Part B: With plane_bridge_use_uncertainty_scale = true and loose odom uncertainty, bridge sn > base 1.5 deg!
    {
        pgo::StructuralPriorConfig cfg;
        cfg.structural_backend_mode = "legacy_anchored";
        cfg.enable_plane_priors = true;
        cfg.plane_min_track_obs = 2;
        cfg.plane_max_segment_arc_m = 4.0;
        cfg.enable_inter_segment_plane_bridge = true;
        cfg.plane_bridge_max_angle_deg = 3.5;
        cfg.plane_bridge_max_dist_m = 0.15;
        cfg.plane_bridge_normal_sigma_deg = 1.5;
        cfg.plane_bridge_dist_sigma_m = 0.05;
        cfg.plane_bridge_use_uncertainty_scale = true;
        pgo::StructuralPriorManager manager(cfg);

        const auto loose_odom = gtsam::noiseModel::Diagonal::Sigmas(
            (gtsam::Vector(6) << 0.05, 0.05, 0.05, 0.1, 0.1, 0.1).finished());
        gtsam::ISAM2 isam;
        gtsam::Values est;
        double observed_sn_deg = 0.0;
        for(int k = 0; k < 5; ++k)
        {
            const double arc = 2.0 * k; // k=0->3 spans 6.0 m > L0=4.0 m
            const Eigen::Isometry3d pose = Eigen::Translation3d(arc, 0.0, 0.0) * Eigen::Isometry3d::Identity();
            const gtsam::Pose3 gp(gtsam::Rot3(), gtsam::Point3(arc, 0.0, 0.0));
            gtsam::NonlinearFactorGraph gk;
            gtsam::Values vk;
            vk.insert(gtsam::Symbol('x', k), gp);
            if(k == 0) gk.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gp, prior_noise));
            else gk.add(gtsam::BetweenFactor<gtsam::Pose3>(
                gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k), est.at<gtsam::Pose3>(gtsam::Symbol('x', k - 1)).between(gp), loose_odom));
            (void)manager.processKeyframe(
                k, arc, pose, make_world_plane_cloud(Eigen::Vector3d(0.0, 1.0, 0.0), -2.5, pose),
                geo, nullptr, false, isam, gk, vk, est, nullptr);
            for(const auto& fac : gk)
            {
                if(auto* br = dynamic_cast<const pgo::InterSegmentPlaneFactor*>(fac.get()))
                {
                    auto rob = boost::dynamic_pointer_cast<const gtsam::noiseModel::Robust>(br->noiseModel());
                    ASSERT_NE(rob, nullptr);
                    auto diag = boost::dynamic_pointer_cast<const gtsam::noiseModel::Diagonal>(rob->noise());
                    ASSERT_NE(diag, nullptr);
                    observed_sn_deg = diag->sigmas()(0) * 180.0 / M_PI;
                }
            }
            isam.update(gk, vk);
            est = isam.calculateEstimate();
        }
        EXPECT_EQ(manager.totalPlaneBridgesAdded(), 1u);
        EXPECT_GT(observed_sn_deg, 1.7);
    }
}

TEST(StructuralPriorManagerTest, InterSegmentBridgeRejectsCurvedChainAndNoisyParent)
{
    auto make_wall_at_pose = [](const double bend_deg, const Eigen::Isometry3d& pose) {
        const double b = bend_deg * M_PI / 180.0;
        const Eigen::Vector3d n_w(0.0, std::cos(b), std::sin(b));
        const Eigen::Vector3d u = Eigen::Vector3d::UnitX();
        const Eigen::Vector3d v = n_w.cross(u).normalized();
        const Eigen::Vector3d c_proj = pose.translation() + (-2.5) * n_w;
        pcl::PointCloud<pcl::PointXYZINormal>::Ptr c(new pcl::PointCloud<pcl::PointXYZINormal>());
        for(double s = -3.0; s <= 3.0; s += 0.25)
            for(double t = -1.5; t <= 1.5; t += 0.25)
            {
                const Eigen::Vector3d pw = c_proj + s * u + t * v;
                const Eigen::Vector3d pl = pose.inverse() * pw;
                pcl::PointXYZINormal pt{};
                pt.x = static_cast<float>(pl.x());
                pt.y = static_cast<float>(pl.y());
                pt.z = static_cast<float>(pl.z());
                c->push_back(pt);
            }
        return c;
    };

    const auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3).finished());
    pgo::GeometrySnapshot geo = geometry(1.0, 1);
    geo.mu_valid = true;
    geo.mu.setConstant(0.0);

    // Part A: Hop 1 (0 -> 1.8 deg <= 2.0, <= 3.5) succeeds; Hop 2 (1.8 -> 3.6 deg, pairwise <= 2.0, root > 3.5) is rejected!
    {
        pgo::StructuralPriorConfig cfg;
        cfg.structural_backend_mode = "legacy_anchored";
        cfg.enable_plane_priors = true;
        cfg.plane_min_track_obs = 2;
        cfg.plane_max_segment_arc_m = 4.0;
        cfg.enable_inter_segment_plane_bridge = true;
        cfg.plane_bridge_max_angle_deg = 2.0;
        cfg.plane_bridge_max_chain_angle_deg = 3.5;
        cfg.plane_bridge_max_dist_m = 0.20;
        cfg.plane_bridge_max_parent_norm_res = 0.0;
        pgo::StructuralPriorManager manager(cfg);

        gtsam::ISAM2 isam;
        gtsam::Values est;
        const double bends[8] = {0.0, 0.0, 0.0, 1.8, 1.8, 1.8, 3.6, 3.6};
        for(int k = 0; k < 8; ++k)
        {
            const double arc = 2.0 * k;
            const Eigen::Isometry3d pose = Eigen::Translation3d(arc, 0.0, 0.0) * Eigen::Isometry3d::Identity();
            const gtsam::Pose3 gp(gtsam::Rot3(), gtsam::Point3(arc, 0.0, 0.0));
            gtsam::NonlinearFactorGraph gk;
            gtsam::Values vk;
            vk.insert(gtsam::Symbol('x', k), gp);
            if(k == 0) gk.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gp, prior_noise));
            else gk.add(gtsam::BetweenFactor<gtsam::Pose3>(
                gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k), est.at<gtsam::Pose3>(gtsam::Symbol('x', k - 1)).between(gp), prior_noise));
            (void)manager.processKeyframe(
                k, arc, pose, make_wall_at_pose(bends[k], pose), geo, nullptr, false, isam, gk, vk, est, nullptr);
            isam.update(gk, vk);
            est = isam.calculateEstimate();
        }
        EXPECT_EQ(manager.totalPlaneBridgesAdded(), 1u);
    }

    // Part B: Noisy parent segment (mean norm_res > 0.45) is rejected from bridging
    {
        pgo::StructuralPriorConfig cfg;
        cfg.structural_backend_mode = "legacy_anchored";
        cfg.enable_plane_priors = true;
        cfg.plane_min_track_obs = 2;
        cfg.plane_max_segment_arc_m = 4.0;
        cfg.enable_inter_segment_plane_bridge = true;
        cfg.plane_bridge_max_angle_deg = 6.0;
        cfg.plane_bridge_max_chain_angle_deg = 6.0;
        cfg.plane_bridge_max_dist_m = 0.25;
        cfg.plane_bridge_max_parent_norm_res = 0.45;
        pgo::StructuralPriorManager manager(cfg);

        gtsam::ISAM2 isam;
        gtsam::Values est;
        const double bends[5] = {0.0, 0.0, 2.5, 0.0, 0.0};
        for(int k = 0; k < 5; ++k)
        {
            const double arc = 2.0 * k;
            const Eigen::Isometry3d pose = Eigen::Translation3d(arc, 0.0, 0.0) * Eigen::Isometry3d::Identity();
            const gtsam::Pose3 gp(gtsam::Rot3(), gtsam::Point3(arc, 0.0, 0.0));
            gtsam::NonlinearFactorGraph gk;
            gtsam::Values vk;
            vk.insert(gtsam::Symbol('x', k), gp);
            if(k == 0) gk.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gp, prior_noise));
            else gk.add(gtsam::BetweenFactor<gtsam::Pose3>(
                gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k), est.at<gtsam::Pose3>(gtsam::Symbol('x', k - 1)).between(gp), prior_noise));
            (void)manager.processKeyframe(
                k, arc, pose, make_wall_at_pose(bends[k], pose), geo, nullptr, false, isam, gk, vk, est, nullptr);
            isam.update(gk, vk);
            est = isam.calculateEstimate();
        }
        EXPECT_EQ(manager.totalPlaneBridgesAdded(), 0u);
    }
}

TEST(TroM4Lite, M4LiteDefaultPathDisablesLegacyS8AndGainKnobs)
{
    const PgoConfig defaults;
    EXPECT_FALSE(defaults.enable_bidirectional_plane_downweight);
    EXPECT_FALSE(defaults.enable_legacy_u_struct_cap);
    EXPECT_DOUBLE_EQ(defaults.gravity_huber_k_drift, 1.345);
    EXPECT_EQ(defaults.structural.structural_backend_mode, "gauge_free");
    EXPECT_EQ(defaults.structural.reg_min_rank, 5);
    EXPECT_DOUBLE_EQ(defaults.structural.reg_min_norm_eigenvalue, 0.5);
    EXPECT_DOUBLE_EQ(defaults.structural.reg_min_structural_gain, 0.0);

    // Run default PgoBackend on the 2-wall corridor drift scenario and verify:
    //   1) legacy u_struct_cap does not trigger (arb_capped == 0)
    //   2) odom_nis_* and pgo_final_pos_cov.csv are exported with valid finite values
    char pattern[] = "/tmp/fastlio_m4lite_defaults_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);
    PgoConfig config;
    config.enabled = true;
    config.enable_gravity_factors = true;
    config.enable_mu_gravity_gating = true;
    config.gravity_mu_thresh = 1.0;
    config.gravity_mu_hard_cutoff = 50.0;
    config.enable_prior_arbitration = true;
    config.gravity_arbitration_struct_sigma_scale = 2.0;
    config.gravity_arbitration_min_plane_tracks = 2;
    config.gravity_arbitration_strong_drift_ratio = 2.0;
    config.gravity_arb_max_struct_norm_res = 0.8;
    config.gravity_arb_min_chain_span_m = 2.0;
    config.gravity_arb_deadzone_lo_deg = 1.8;
    config.gravity_arb_deadzone_hi_deg = 2.6;
    config.gravity_arb_ema_alpha = 1.0;
    config.gravity_drift_confirm_frames = 3;
    config.gravity_consensus_frames = 3;
    config.gravity_consensus_max_spread_deg = 1.5;
    config.gravity_max_att_res_deg = 15.0;
    config.structural.enable_plane_priors = true;
    config.structural.plane_min_track_obs = 2;
    config.diagnostics_directory = directory;

    auto make_corridor = []() {
        auto c = boost::make_shared<pcl::PointCloud<PointType>>();
        for(double x = -3.0; x <= 3.0; x += 0.25)
        {
            for(double z = -1.2; z <= 2.4; z += 0.25)
            {
                PointType l{}, r{};
                l.x = static_cast<float>(x); l.y = 2.5f;  l.z = static_cast<float>(z);
                r.x = static_cast<float>(x); r.y = -2.5f; r.z = static_cast<float>(z);
                c->push_back(l);
                c->push_back(r);
            }
        }
        return c;
    };

    {
        PgoBackend backend(config);
        backend.start();
        const double pitches_deg[10] = {0.0, 0.0, 0.0, 2.5, 2.5, 2.5, 2.5, 1.0, 0.5, 0.2};
        for(int i = 0; i < 10; ++i)
        {
            auto kf = keyframe(1.0 + i, pitches_deg[i] * M_PI / 180.0);
            kf.odom_pose_lidar = Eigen::Translation3d(1.0 * i, 0.0, 0.0) *
                Eigen::AngleAxisd(pitches_deg[i] * M_PI / 180.0, Eigen::Vector3d::UnitY());
            kf.cloud_lidar = make_corridor();
            kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
            kf.geometry = geometry(kf.stamp, kf.frontend_frame_id);
            kf.geometry.mu_valid = true;
            kf.geometry.mu.setConstant(0.1);
            kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
            kf.geometry.information_imu = pgo::Matrix6::Identity() * (i >= 3 ? 200.0 : 0.1);
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        backend.stop();
        const auto nis_all = backend.computeOdomNisSummary(0);
        const auto nis_win = backend.computeOdomNisSummary(4);
        EXPECT_EQ(nis_all.count, 9u);
        EXPECT_EQ(nis_win.count, 4u);
        EXPECT_TRUE(std::isfinite(nis_all.mean));
        EXPECT_GE(nis_all.mean, 0.0);
        EXPECT_GE(nis_all.in99_ratio, 0.0);
        EXPECT_LE(nis_all.in99_ratio, 1.0);
    }

    const auto gravity = readCsv(directory + "/gravity.csv");
    ASSERT_EQ(gravity.size(), 11u);
    for(std::size_t row = 1; row < gravity.size(); ++row)
    {
        EXPECT_EQ(gravity[row][31], "0"); // legacy arb_capped must stay disabled on default path
    }
    const auto final_rows = readCsv(directory + "/pgo_final.csv");
    ASSERT_EQ(final_rows.size(), 2u);
    auto colVal = [&](const std::string& name) -> std::string {
        for(std::size_t c = 0; c < final_rows[0].size(); ++c)
            if(final_rows[0][c] == name && c < final_rows[1].size())
                return final_rows[1][c];
        return "<missing>";
    };
    EXPECT_EQ(colVal("reg_rejected_consistency"), "0");
    EXPECT_EQ(colVal("odom_nis_count"), "9");
    EXPECT_EQ(colVal("reg_rejected_low_gain"), "0"); // reg_min_structural_gain == 0.0
    EXPECT_EQ(colVal("valid_lidar_update_cov_ratio"), "1");
    EXPECT_EQ(colVal("empty_cloud_keyframes"), "0");

    const auto pos_cov_rows = readCsv(directory + "/pgo_final_pos_cov.csv");
    ASSERT_EQ(pos_cov_rows.size(), 11u);
    EXPECT_EQ(pos_cov_rows[0][0], "id");
    std::filesystem::remove_all(directory);
}

TEST(PgoDiagnostics, PgoBackendStopIsIdempotent)
{
    char pattern[] = "/tmp/fastlio_stop_idem_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);

    PgoConfig config;
    config.enabled = true;
    config.diagnostics_directory = directory;
    {
        PgoBackend backend(config);
        backend.start();
        for(int i = 0; i < 2; ++i)
        {
            auto kf = keyframe(1.0 + i, 0.0);
            kf.odom_pose_lidar.translation().x() = static_cast<double>(i);
            kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        backend.stop();
        backend.stop();
        backend.stop();
    }

    const auto final_rows = readCsv(directory + "/pgo_final.csv");
    ASSERT_EQ(final_rows.size(), 2u);
    const auto pos_cov_rows = readCsv(directory + "/pgo_final_pos_cov.csv");
    ASSERT_EQ(pos_cov_rows.size(), 3u);
    std::filesystem::remove_all(directory);
}
}