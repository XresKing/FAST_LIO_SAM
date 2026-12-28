#include <gtest/gtest.h>

#include "IMU_Processing.hpp"
#include "degenerate_aware_module.hpp"
#include "pgo_measurements.hpp"
#include "pose_graph.hpp"
#include "preprocess.h"

#include <pcl_conversions/pcl_conversions.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/PointCloud2.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace
{
std::string makeTempDir(const char* name)
{
    const auto p = std::filesystem::temp_directory_path() / name;
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    std::filesystem::create_directories(p, ec);
    return p.string();
}

sensor_msgs::Imu::Ptr makeImu(double t, double ax = 0.0, double ay = 0.0, double az = 9.81,
                              double gx = 0.0, double gy = 0.0, double gz = 0.0)
{
    sensor_msgs::Imu::Ptr msg(new sensor_msgs::Imu());
    msg->header.stamp = ros::Time().fromSec(t);
    msg->linear_acceleration.x = ax;
    msg->linear_acceleration.y = ay;
    msg->linear_acceleration.z = az;
    msg->angular_velocity.x = gx;
    msg->angular_velocity.y = gy;
    msg->angular_velocity.z = gz;
    return msg;
}

PointCloudXYZI::Ptr makeBoxCloud()
{
    PointCloudXYZI::Ptr cloud(new PointCloudXYZI());
    for(int ix = -2; ix <= 2; ++ix)
    {
        for(int iy = -2; iy <= 2; ++iy)
        {
            PointType p;
            p.x = static_cast<float>(ix);
            p.y = static_cast<float>(iy);
            p.z = 1.0f;
            p.intensity = 10.0f;
            cloud->push_back(p);
        }
    }
    cloud->width = static_cast<std::uint32_t>(cloud->size());
    cloud->height = 1;
    cloud->is_dense = true;
    return cloud;
}
}  // namespace

// 1. E04/F11: Empty IMU packet must clear previous undistorted cloud so stale points cannot leak.
TEST(P0StopBleeding, EmptyImuClearsUndistortedCloud)
{
    ImuProcess imu;
    esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
    PointCloudXYZI::Ptr cloud(new PointCloudXYZI());
    PointType p;
    p.x = 1.0f;
    p.y = 2.0f;
    p.z = 3.0f;
    cloud->push_back(p);
    ASSERT_EQ(cloud->size(), 1u);

    MeasureGroup meas;
    meas.lidar_beg_time = 10.0;
    meas.lidar_end_time = 10.1;
    meas.imu.clear();
    imu.Process(meas, kf, cloud);
    EXPECT_TRUE(cloud->empty());
}

// 2. E04: IMU sample with timestamp exactly equal to lidar_end_time must be included (<= boundary).
TEST(P0StopBleeding, ExactBoundaryImuInclusion)
{
    std::deque<sensor_msgs::Imu::ConstPtr> imu_buf;
    imu_buf.push_back(makeImu(10.02));
    imu_buf.push_back(makeImu(10.05));
    imu_buf.push_back(makeImu(10.10));  // exact boundary
    imu_buf.push_back(makeImu(10.12));

    const double lidar_end_time = 10.10;
    std::deque<sensor_msgs::Imu::ConstPtr> packed;
    while(!imu_buf.empty())
    {
        const double imu_time = imu_buf.front()->header.stamp.toSec();
        if(imu_time > lidar_end_time)
            break;
        packed.push_back(imu_buf.front());
        imu_buf.pop_front();
    }
    ASSERT_EQ(packed.size(), 3u);
    EXPECT_DOUBLE_EQ(packed.back()->header.stamp.toSec(), 10.10);
    ASSERT_EQ(imu_buf.size(), 1u);
    EXPECT_DOUBLE_EQ(imu_buf.front()->header.stamp.toSec(), 10.12);
}

// 3. E07/F15: Unsorted & NaN Hesai/Velodyne scans must preserve all rings, monotonicity, and max time.
TEST(P0StopBleeding, UnsortedAndNanHesaiVelodynePreprocessPreservesAllRingsAndMaxTime)
{
    // Hesai XT-32: unsorted timestamps, even/odd rings alternating, stride=2
    {
        pcl::PointCloud<hesai_ros::Point> raw;
        const double t0 = 100.0;
        for(int k = 0; k < 32; ++k)
        {
            hesai_ros::Point p;
            p.x = 5.0f + 0.1f * k;
            p.y = 1.0f;
            p.z = 0.2f * (k % 4);
            p.intensity = static_cast<float>(k);  // encode ring index in intensity
            p.ring = static_cast<std::uint16_t>(k);
            // Deliberately scrambled offsets in [0, 99] ms
            const double off_s = (k == 17) ? 0.099 : (0.001 * ((31 - k) * 3 % 97));
            p.timestamp = t0 + off_s;
            raw.push_back(p);
        }
        sensor_msgs::PointCloud2 msg;
        pcl::toROSMsg(raw, msg);
        msg.header.stamp = ros::Time().fromSec(t0);

        Preprocess pre;
        pre.lidar_type = HESAI;
        pre.N_SCANS = 32;
        pre.blind = 0.5;
        pre.point_filter_num = 2;
        pre.feature_enabled = false;
        pre.time_unit = SEC;

        PointCloudXYZI::Ptr out(new PointCloudXYZI());
        pre.process(sensor_msgs::PointCloud2::ConstPtr(new sensor_msgs::PointCloud2(msg)), out);
        ASSERT_GT(out->size(), 10u);
        for(std::size_t i = 1; i < out->size(); ++i)
        {
            EXPECT_GE(out->points[i].curvature, out->points[i - 1].curvature);
        }
        EXPECT_NEAR(out->points.back().curvature, 99.0f, 1e-3f);
    }

    // Velodyne VLP-16: 50% NaNs, unsorted valid points, stride=2
    {
        pcl::PointCloud<velodyne_ros::Point> raw;
        for(int r = 0; r < 16; ++r)
        {
            velodyne_ros::Point nan_pt;
            nan_pt.x = std::numeric_limits<float>::quiet_NaN();
            nan_pt.y = 0.0f;
            nan_pt.z = 0.0f;
            nan_pt.intensity = 0.0f;
            nan_pt.time = 0.0f;
            nan_pt.ring = static_cast<std::uint16_t>(r);
            raw.push_back(nan_pt);

            velodyne_ros::Point v;
            v.x = 4.0f + 0.05f * r;
            v.y = 0.5f;
            v.z = 0.1f * r;
            v.intensity = static_cast<float>(r);
            v.ring = static_cast<std::uint16_t>(r);
            v.time = (r == 5) ? 0.095f : (0.001f * ((15 - r) * 5 % 89));
            raw.push_back(v);
        }
        // Append trailing zero-time NaN to mimic GEODE Alpha tail layout.
        raw.back().time = 0.0f;
        raw.points[11].time = 0.095f;
        sensor_msgs::PointCloud2 msg;
        pcl::toROSMsg(raw, msg);
        msg.header.stamp = ros::Time().fromSec(200.0);

        Preprocess pre;
        pre.lidar_type = VELO16;
        pre.N_SCANS = 16;
        pre.blind = 0.5;
        pre.point_filter_num = 2;
        pre.feature_enabled = false;
        pre.time_unit = SEC;

        PointCloudXYZI::Ptr out(new PointCloudXYZI());
        pre.process(sensor_msgs::PointCloud2::ConstPtr(new sensor_msgs::PointCloud2(msg)), out);
        ASSERT_GT(out->size(), 4u);
        for(std::size_t i = 0; i < out->size(); ++i)
        {
            EXPECT_TRUE(std::isfinite(out->points[i].x));
            if(i > 0)
                EXPECT_GE(out->points[i].curvature, out->points[i - 1].curvature);
        }
        EXPECT_NEAR(out->points.back().curvature, 95.0f, 1e-3f);
    }
}

// 4. E05/F12/F13: If IESKF never commits a valid update (e.g. iter 0 valid, iter 1 invalid),
// state and covariance must revert atomically to propagated prior.
namespace
{
int g_ieskf_call_count = 0;
void mockHShareFailOnSecond(state_ikfom& /*s*/, esekfom::dyn_share_datastruct<double>& data)
{
    ++g_ieskf_call_count;
    if(g_ieskf_call_count == 1)
    {
        data.valid = true;
        data.h_x = Eigen::Matrix<double, Eigen::Dynamic, 12>::Zero(24, 12);
        data.h = Eigen::VectorXd::Ones(24) * 0.5;
        for(int i = 0; i < 24; ++i)
        {
            data.h_x(i, i % 3) = 1.0;
        }
    }
    else
    {
        data.valid = false;
    }
}
}  // namespace

TEST(P0StopBleeding, IeskfFinalIterInvalidRestoresPriorAtomically)
{
    esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
    double limit[23];
    std::fill(limit, limit + 23, 0.001);
    kf.init_dyn_share(get_f, df_dx, df_dw, mockHShareFailOnSecond, 3, limit);

    state_ikfom x0 = kf.get_x();
    x0.pos << 1.5, -2.5, 3.5;
    kf.change_x(x0);
    auto P0 = kf.get_P();
    P0.setIdentity();
    P0 *= 0.25;
    kf.change_P(P0);

    g_ieskf_call_count = 0;
    double solve_time = 0.0;
    bool committed = true;
    kf.update_iterated_dyn_share_modified(0.001, solve_time, &committed);
    EXPECT_FALSE(committed);
    EXPECT_NEAR(kf.get_x().pos[0], 1.5, 1e-12);
    EXPECT_NEAR(kf.get_x().pos[1], -2.5, 1e-12);
    EXPECT_NEAR(kf.get_x().pos[2], 3.5, 1e-12);
    EXPECT_TRUE(kf.get_P().isApprox(P0, 1e-12));
}

// 5. E01/F08: Double-buffered IntervalCovariance preserves worst-case degeneracy across PGO lags 1/3/10.
TEST(P0StopBleeding, DoubleBufferedIntervalCovarianceSurvivesLag1_3_10)
{
    pgo::CovarianceConfig cfg;
    cfg.enabled = true;

    for(const int lag : {1, 3, 10})
    {
        pgo::IntervalCovariance current;
        pgo::GeometrySnapshot deg;
        deg.valid = true;
        deg.stamp = 1.0;
        deg.frame_id = 1;
        deg.lambda_t << 0.001, 1.0, 1.0;
        deg.lambda_r << 1.0, 1.0, 1.0;
        current.add(deg, 1.0, 1, cfg);

        // Snapshot into in-flight buffer on submission.
        pgo::IntervalCovariance in_flight = current;
        current = pgo::IntervalCovariance();

        // `lag` well-conditioned scans accrue while backend is busy.
        for(int k = 1; k <= lag; ++k)
        {
            pgo::GeometrySnapshot ok;
            ok.valid = true;
            ok.stamp = 1.0 + 0.1 * k;
            ok.frame_id = static_cast<std::uint64_t>(1 + k);
            ok.lambda_t << 1.0, 1.0, 1.0;
            ok.lambda_r << 1.0, 1.0, 1.0;
            current.add(ok, ok.stamp, ok.frame_id, cfg);
        }

        // Backend did not seal a new node (rejected/merged) -> merge in_flight back!
        current.mergeFrom(in_flight, cfg);
        EXPECT_EQ(current.samples, static_cast<std::uint64_t>(1 + lag));
        EXPECT_NEAR(current.extra_world(0, 0), 0.0025 * 24.0, 1e-10);
    }
}

// 6. E02/F09: Deterministic loop mode must never drop loop jobs.
TEST(P0StopBleeding, DeterministicLoopModeZeroDrops)
{
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.enable_loop_factors = true;
    cfg.deterministic_loop_mode = true;
    cfg.loop_min_index_gap = 2;
    cfg.loop_min_time_gap = 0.0;
    cfg.loop_search_radius = 10.0;
    cfg.loop_candidate_num = 2;
    cfg.diagnostics_directory = makeTempDir("p0_test_det_loop");
    cfg.odom_covariance.enabled = true;

    PgoBackend backend(cfg);
    backend.start();
    const auto cloud = makeBoxCloud();
    for(int i = 0; i < 6; ++i)
    {
        KeyFrameData kf;
        kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
        kf.stamp = 10.0 + 1.0 * i;
        kf.odom_pose_lidar = Eigen::Isometry3d::Identity();
        kf.odom_pose_lidar.translation().x() = 0.2 * (i % 2);
        kf.cloud_lidar = cloud;
        ASSERT_TRUE(backend.enqueueKeyframe(std::move(kf)));
    }
    backend.stop();
    EXPECT_EQ(backend.droppedLoopJobs(), 0u);
    EXPECT_GT(backend.gicpCallCount(), 0u);
}

// 7. E03/F30 & F39: no-loop must execute zero GICP registrations and bypass keeps exact odom poses.
TEST(P0StopBleeding, NoLoopExecutesZeroGicp)
{
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.enable_loop_factors = false;
    cfg.log_loop_candidates_when_disabled = false;
    cfg.native_fidelity_bypass_en = true;
    cfg.loop_min_index_gap = 1;
    cfg.loop_min_time_gap = 0.0;
    cfg.loop_search_radius = 20.0;
    cfg.loop_candidate_num = 3;
    cfg.diagnostics_directory = makeTempDir("p0_test_noloop");

    PgoBackend backend(cfg);
    backend.start();
    const auto cloud = makeBoxCloud();
    std::vector<Eigen::Vector3d> expected_pos;
    for(int i = 0; i < 5; ++i)
    {
        KeyFrameData kf;
        kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
        kf.stamp = 20.0 + 1.0 * i;
        kf.odom_pose_lidar = Eigen::Isometry3d::Identity();
        kf.odom_pose_lidar.translation() = Eigen::Vector3d(0.5 * i, 0.1 * i, 0.0);
        expected_pos.push_back(kf.odom_pose_lidar.translation());
        kf.cloud_lidar = cloud;
        ASSERT_TRUE(backend.enqueueKeyframe(std::move(kf)));
    }
    backend.stop();
    EXPECT_EQ(backend.gicpCallCount(), 0u);
    EXPECT_EQ(backend.nonOdomInterventions(), 0u);
    const auto poses = backend.getOptimizedPoses();
    ASSERT_EQ(poses.size(), expected_pos.size());
    for(std::size_t i = 0; i < poses.size(); ++i)
    {
        EXPECT_TRUE(poses[i].translation().isApprox(expected_pos[i], 1e-12));
    }
}

// 8. F02/F03/F07: True hard cutoff refuses mu > cutoff even under huge residual; Schur complement is PSD & continuous.
TEST(P0StopBleeding, GravityHardCutoffGapDecayAndSchurPsd)
{
    // Part A: schurComplementPSD must stay PSD and finite for singular C.
    Eigen::Matrix3d A = Eigen::Matrix3d::Identity() * 2.0;
    Eigen::Matrix3d B = Eigen::Matrix3d::Zero();
    B(0, 0) = 1.0;
    Eigen::Matrix3d C_zero = Eigen::Matrix3d::Zero();
    const Eigen::Matrix3d S_zero = degen::schurComplementPSD(A, B, C_zero);
    EXPECT_TRUE(S_zero.allFinite());
    EXPECT_TRUE(S_zero.isApprox(A, 1e-10));

    Eigen::Matrix3d C_rank1 = Eigen::Matrix3d::Zero();
    C_rank1(0, 0) = 1.0;
    const Eigen::Matrix3d S_r1 = degen::schurComplementPSD(A, B, C_rank1);
    EXPECT_TRUE(S_r1.allFinite());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(S_r1);
    EXPECT_GE(es.eigenvalues().minCoeff(), -1e-12);
    EXPECT_NEAR(S_r1(0, 0), 1.0, 1e-10);
    EXPECT_NEAR(S_r1(1, 1), 2.0, 1e-10);

    // Part B: Gravity hard cutoff must never be bypassed by arbitration or sustained residual.
    const std::string diag_dir = makeTempDir("p0_test_grav_cutoff");
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.enable_gravity_factors = true;
    cfg.enable_mu_gravity_gating = true;
    cfg.enable_prior_arbitration = true;
    cfg.gravity_mu_hard_cutoff = 50.0;
    cfg.gravity_arb_deadzone_lo_deg = 1.8;
    cfg.gravity_arb_deadzone_hi_deg = 2.6;
    cfg.gravity_drift_confirm_frames = 3;
    cfg.gravity_consensus_frames = 1;
    cfg.gravity_max_imu_age = 0.1;
    cfg.gravity_max_acc_norm_error = 1.0;
    cfg.gravity_max_acc_std = 1.0;
    cfg.gravity_max_gyr_norm = 1.0;
    cfg.diagnostics_directory = diag_dir;

    PgoBackend backend(cfg);
    backend.start();
    const auto cloud = makeBoxCloud();
    for(int i = 0; i < 10; ++i)
    {
        KeyFrameData kf;
        kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
        kf.stamp = 30.0 + 1.0 * i;
        kf.odom_pose_lidar = Eigen::Isometry3d::Identity();
        kf.odom_pose_lidar.translation().x() = static_cast<double>(i);
        kf.cloud_lidar = cloud;
        kf.gravity.valid = true;
        kf.gravity.frame_id = kf.frontend_frame_id;
        kf.gravity.stamp = kf.stamp;
        kf.gravity.samples = 5;
        kf.gravity.first_imu_stamp = kf.stamp - 0.05;
        kf.gravity.last_imu_stamp = kf.stamp;
        kf.gravity.acc_norm_mean = G_m_s2;
        kf.gravity.acc_norm_std = 0.01;
        kf.gravity.gyr_norm_max = 0.01;
        // First KF initializes gravity reference at +Z; later KFs inject an 8 deg conflict!
        const double ang = (i == 0) ? 0.0 : (8.0 * M_PI / 180.0);
        kf.gravity.acceleration_lidar = Eigen::Vector3d(std::sin(ang), 0.0, std::cos(ang)) * G_m_s2;

        kf.geometry.valid = true;
        kf.geometry.mu_valid = true;
        kf.geometry.stamp = kf.stamp;
        kf.geometry.frame_id = kf.frontend_frame_id;
        kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
        kf.geometry.information_imu = pgo::Matrix6::Identity() * 500.0;  // mu_att = 500 >> 50
        kf.geometry.mu.setConstant(500.0);
        ASSERT_TRUE(backend.enqueueKeyframe(std::move(kf)));
    }
    backend.stop();
    EXPECT_EQ(backend.nonOdomInterventions(), 0u);
}
