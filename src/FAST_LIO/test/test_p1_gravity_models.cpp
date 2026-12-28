#include "pgo_measurements.hpp"
#include "pose_graph.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
constexpr double kG = 9.81;
constexpr double kDeg2Rad = M_PI / 180.0;
constexpr double kRad2Deg = 180.0 / M_PI;

pgo::GravityObservation makeBaseGravityObs(double stamp, std::uint64_t frame_id)
{
    pgo::GravityObservation obs;
    obs.valid = true;
    obs.stamp = stamp;
    obs.first_imu_stamp = stamp - 0.09;
    obs.last_imu_stamp = stamp - 0.005;
    obs.frame_id = frame_id;
    obs.samples = 18;
    obs.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, kG);
    obs.acc_norm_mean = kG;
    obs.acc_norm_std = 0.03;
    obs.gyr_norm_max = 0.02;
    obs.kinematics_valid = true;
    obs.speed_mps = 0.02;
    obs.scan_dt_sec = 0.10;
    obs.lin_acc_world.setZero();
    obs.lin_acc_lidar.setZero();
    obs.lin_acc_sigma_mps2 = 0.05;
    return obs;
}

KeyFrameData makeKf(double stamp, std::uint64_t frame_id, double tx, double mu_val)
{
    KeyFrameData kf;
    kf.stamp = stamp;
    kf.frontend_frame_id = frame_id;
    kf.odom_pose_lidar = Eigen::Isometry3d::Identity();
    kf.odom_pose_lidar.translation() = Eigen::Vector3d(tx, 0.0, 0.0);
    kf.cloud_lidar.reset(new pcl::PointCloud<PointType>());
    PointType pt{};
    pt.x = 1.0f;
    kf.cloud_lidar->push_back(pt);
    kf.imu_T_lidar.setIdentity();
    kf.degen_valid = true;
    kf.geometry.valid = true;
    kf.geometry.stamp = stamp;
    kf.geometry.frame_id = frame_id;
    kf.geometry.mu_valid = true;
    kf.geometry.mu.setConstant(mu_val);
    kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
    kf.geometry.information_imu = pgo::Matrix6::Identity() * mu_val;
    kf.gravity = makeBaseGravityObs(stamp, frame_id);
    return kf;
}

std::vector<std::unordered_map<std::string, std::string>> readCsvDict(const std::string& path)
{
    std::vector<std::unordered_map<std::string, std::string>> out;
    std::ifstream in(path);
    std::string header_line;
    if(!std::getline(in, header_line))
        return out;
    std::vector<std::string> headers;
    {
        std::stringstream ss(header_line);
        std::string col;
        while(std::getline(ss, col, ','))
            headers.push_back(col);
    }
    std::string line;
    while(std::getline(in, line))
    {
        if(line.empty())
            continue;
        std::stringstream ss(line);
        std::string col;
        std::unordered_map<std::string, std::string> row;
        std::size_t idx = 0;
        while(std::getline(ss, col, ',') && idx < headers.size())
        {
            row[headers[idx]] = col;
            ++idx;
        }
        out.push_back(std::move(row));
    }
    return out;
}

TEST(P1GravityModels, GOffNeverInitializesOrInserts)
{
    pgo::GravityModelConfig cfg;
    cfg.mode = pgo::parseGravityModelMode("off");
    EXPECT_EQ(cfg.mode, pgo::GravityModelMode::Off);

    const auto static_obs = makeBaseGravityObs(1.0, 1);
    const auto ev_s = pgo::evaluateGravityObservation(static_obs, 1.0, 1, cfg);
    EXPECT_FALSE(ev_s.valid_for_factor);
    EXPECT_FALSE(ev_s.valid_for_init);

    auto dyn_obs = makeBaseGravityObs(2.0, 2);
    dyn_obs.speed_mps = 0.8;
    dyn_obs.lin_acc_world = Eigen::Vector3d(0.6, 0.0, 0.0);
    dyn_obs.lin_acc_lidar = dyn_obs.lin_acc_world;
    dyn_obs.acceleration_lidar = Eigen::Vector3d(0.6, 0.0, kG);
    dyn_obs.acc_norm_mean = dyn_obs.acceleration_lidar.norm();
    const auto ev_d = pgo::evaluateGravityObservation(dyn_obs, 2.0, 2, cfg);
    EXPECT_FALSE(ev_d.valid_for_factor);
    EXPECT_FALSE(ev_d.valid_for_init);

    char pattern[] = "/tmp/fastlio_p1_goff_XXXXXX";
    const char* tmp = mkdtemp(pattern);
    ASSERT_NE(tmp, nullptr);
    const std::string dir(tmp);

    PgoConfig pcfg;
    pcfg.enabled = true;
    pcfg.enable_gravity_factors = true;
    pcfg.gravity_model_mode = "off";
    pcfg.gravity_consensus_frames = 1;
    pcfg.enable_mu_gravity_gating = true;
    pcfg.gravity_mu_hard_cutoff = 50.0;
    pcfg.diagnostics_directory = dir;

    {
        PgoBackend backend(pcfg);
        backend.start();
        for(int i = 0; i < 4; ++i)
        {
            ASSERT_TRUE(backend.enqueueKeyframe(makeKf(1.0 + i, static_cast<std::uint64_t>(i + 1), 1.0 * i, 5.0)));
        }
        backend.stop();
    }

    const auto grows = readCsvDict(dir + "/gravity.csv");
    ASSERT_EQ(grows.size(), 4u);
    for(const auto& r : grows)
    {
        EXPECT_EQ(r.at("inserted"), "0");
        EXPECT_EQ(r.at("reference_initialized"), "0");
        EXPECT_EQ(r.at("grav_mode"), "0");
    }
    const auto trows = readCsvDict(dir + "/pgo_timing_summary.csv");
    ASSERT_EQ(trows.size(), 1u);
    EXPECT_EQ(trows[0].at("non_odom_interventions"), "0");
    std::filesystem::remove_all(dir);
}

TEST(P1GravityModels, GStaticAcceptsQuasiStaticAndRejectsMoving)
{
    pgo::GravityModelConfig cfg;
    cfg.mode = pgo::GravityModelMode::Static;

    // Stationary quiet frame accepted for both init and factor
    const auto stat_obs = makeBaseGravityObs(1.0, 1);
    const auto ev_ok = pgo::evaluateGravityObservation(stat_obs, 1.0, 1, cfg);
    EXPECT_TRUE(ev_ok.valid_for_factor);
    EXPECT_TRUE(ev_ok.valid_for_init);
    EXPECT_FALSE(ev_ok.used_motion_compensation);
    EXPECT_NEAR(ev_ok.obs_sigma_rad, cfg.base_sigma_deg * kDeg2Rad, 1e-12);

    // Steady cruise: IMU looks quiet, but frontend speed > 0.15 m/s -> rejected
    auto cruise_obs = makeBaseGravityObs(2.0, 2);
    cruise_obs.speed_mps = 0.80;
    cruise_obs.lin_acc_world = Eigen::Vector3d(0.05, 0.0, 0.0);
    const auto ev_cruise = pgo::evaluateGravityObservation(cruise_obs, 2.0, 2, cfg);
    EXPECT_FALSE(ev_cruise.valid_for_factor);
    EXPECT_FALSE(ev_cruise.valid_for_init);

    // Low speed, high linear acceleration -> rejected
    auto accel_obs = makeBaseGravityObs(3.0, 3);
    accel_obs.speed_mps = 0.05;
    accel_obs.lin_acc_world = Eigen::Vector3d(0.60, 0.0, 0.0);
    const auto ev_accel = pgo::evaluateGravityObservation(accel_obs, 3.0, 3, cfg);
    EXPECT_FALSE(ev_accel.valid_for_factor);
    EXPECT_FALSE(ev_accel.valid_for_init);

    // Missing kinematics -> rejected in static mode
    auto nokin_obs = makeBaseGravityObs(4.0, 4);
    nokin_obs.kinematics_valid = false;
    const auto ev_nokin = pgo::evaluateGravityObservation(nokin_obs, 4.0, 4, cfg);
    EXPECT_FALSE(ev_nokin.valid_for_factor);
}

TEST(P1GravityModels, GDynamicRecoversExactGravityUnderLinearAcceleration)
{
    pgo::GravityModelConfig cfg;
    cfg.mode = pgo::GravityModelMode::Dynamic;

    const Eigen::Vector3d g_up_world(0.0, 0.0, kG);
    const Eigen::Vector3d a_world(1.2, -0.4, 0.2);
    const Eigen::Matrix3d R_wi =
        (Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.22, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.18, Eigen::Vector3d::UnitX())).toRotationMatrix();
    const Eigen::Matrix3d R_il =
        (Eigen::AngleAxisd(-0.4, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(0.15, Eigen::Vector3d::UnitX())).toRotationMatrix();

    const Eigen::Vector3d f_imu = R_wi.transpose() * (g_up_world + a_world);
    const Eigen::Vector3d f_lidar = R_il.transpose() * f_imu;
    const Eigen::Vector3d a_lidar = R_il.transpose() * (R_wi.transpose() * a_world);
    const Eigen::Vector3d expected_down_lidar =
        -(R_il.transpose() * (R_wi.transpose() * g_up_world)).normalized();

    auto obs = makeBaseGravityObs(10.0, 10);
    obs.speed_mps = 1.5;
    obs.lin_acc_world = a_world;
    obs.lin_acc_lidar = a_lidar;
    obs.acceleration_lidar = f_lidar;
    obs.acc_norm_mean = f_imu.norm();
    obs.acc_norm_std = 0.25;
    obs.gyr_norm_max = 0.15;
    obs.lin_acc_sigma_mps2 = 0.20;

    const auto ev = pgo::evaluateGravityObservation(obs, 10.0, 10, cfg);
    ASSERT_TRUE(ev.valid_for_factor);
    EXPECT_FALSE(ev.valid_for_init);
    EXPECT_TRUE(ev.used_motion_compensation);
    const double dot = std::clamp(ev.meas_down_lidar.dot(expected_down_lidar), -1.0, 1.0);
    EXPECT_LT(std::acos(dot) * kRad2Deg, 1e-9);
    EXPECT_GT(ev.obs_sigma_rad, cfg.base_sigma_deg * kDeg2Rad);
    EXPECT_GE(ev.obs_sigma_rad, cfg.dynamic_min_sigma_deg * kDeg2Rad);

    // Monotonicity with ||a_W||
    auto obs_hi_a = obs;
    obs_hi_a.lin_acc_world = a_world * 1.1;
    obs_hi_a.lin_acc_lidar = R_il.transpose() * (R_wi.transpose() * obs_hi_a.lin_acc_world);
    obs_hi_a.acceleration_lidar = R_il.transpose() * (R_wi.transpose() * (g_up_world + obs_hi_a.lin_acc_world));
    obs_hi_a.acc_norm_mean = obs_hi_a.acceleration_lidar.norm();
    const auto ev_hi_a = pgo::evaluateGravityObservation(obs_hi_a, 10.0, 10, cfg);
    ASSERT_TRUE(ev_hi_a.valid_for_factor);
    EXPECT_GT(ev_hi_a.obs_sigma_rad, ev.obs_sigma_rad);

    // Monotonicity with lin_acc_sigma_mps2
    auto obs_hi_sig = obs;
    obs_hi_sig.lin_acc_sigma_mps2 = 0.80;
    const auto ev_hi_sig = pgo::evaluateGravityObservation(obs_hi_sig, 10.0, 10, cfg);
    ASSERT_TRUE(ev_hi_sig.valid_for_factor);
    EXPECT_GT(ev_hi_sig.obs_sigma_rad, ev.obs_sigma_rad);
}

TEST(P1GravityModels, GDynamicSO3Invariance)
{
    pgo::GravityModelConfig cfg;
    cfg.mode = pgo::GravityModelMode::Dynamic;

    const Eigen::Vector3d g_up_world(0.0, 0.0, kG);
    const Eigen::Vector3d a_world(0.7, -0.5, 0.15);
    const Eigen::Matrix3d R_wi =
        (Eigen::AngleAxisd(0.6, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitY())).toRotationMatrix();
    const Eigen::Matrix3d R_il = Eigen::Matrix3d::Identity();

    const Eigen::Matrix3d Q =
        (Eigen::AngleAxisd(1.23, Eigen::Vector3d(0.3, -0.7, 0.6).normalized())).toRotationMatrix();

    auto makeObs = [&](const Eigen::Matrix3d& world_rot) {
        const Eigen::Vector3d g_r = world_rot * g_up_world;
        const Eigen::Vector3d a_r = world_rot * a_world;
        const Eigen::Matrix3d R_wi_r = world_rot * R_wi;
        auto o = makeBaseGravityObs(5.0, 5);
        o.speed_mps = 1.0;
        o.lin_acc_world = a_r;
        o.lin_acc_lidar = R_il.transpose() * (R_wi_r.transpose() * a_r);
        o.acceleration_lidar = R_il.transpose() * (R_wi_r.transpose() * (g_r + a_r));
        o.acc_norm_mean = o.acceleration_lidar.norm();
        o.acc_norm_std = 0.2;
        o.gyr_norm_max = 0.12;
        o.lin_acc_sigma_mps2 = 0.15;
        return o;
    };

    const auto ev1 = pgo::evaluateGravityObservation(makeObs(Eigen::Matrix3d::Identity()), 5.0, 5, cfg);
    const auto ev2 = pgo::evaluateGravityObservation(makeObs(Q), 5.0, 5, cfg);
    ASSERT_TRUE(ev1.valid_for_factor);
    ASSERT_TRUE(ev2.valid_for_factor);
    EXPECT_EQ(ev1.valid_for_init, ev2.valid_for_init);
    EXPECT_NEAR(ev1.obs_sigma_rad, ev2.obs_sigma_rad, 1e-12);
    EXPECT_TRUE(ev1.meas_down_lidar.isApprox(ev2.meas_down_lidar, 1e-12));
}

TEST(P1GravityModels, GDynamicRejectsExcessiveAccelAndBadNorm)
{
    pgo::GravityModelConfig cfg;
    cfg.mode = pgo::GravityModelMode::Dynamic;

    // Excessive linear acceleration (> 1.50 m/s^2)
    auto obs_hi = makeBaseGravityObs(1.0, 1);
    obs_hi.speed_mps = 2.0;
    obs_hi.lin_acc_world = Eigen::Vector3d(1.8, 0.0, 0.0);
    obs_hi.lin_acc_lidar = obs_hi.lin_acc_world;
    obs_hi.acceleration_lidar = Eigen::Vector3d(1.8, 0.0, kG);
    obs_hi.acc_norm_mean = obs_hi.acceleration_lidar.norm();
    EXPECT_FALSE(pgo::evaluateGravityObservation(obs_hi, 1.0, 1, cfg).valid_for_factor);

    // Uncompensated bias / impact where | ||f_comp|| - g | > 0.35 m/s^2
    auto obs_bad = makeBaseGravityObs(2.0, 2);
    obs_bad.speed_mps = 1.0;
    obs_bad.lin_acc_world = Eigen::Vector3d(0.5, 0.0, 0.0);
    obs_bad.lin_acc_lidar = Eigen::Vector3d(0.5, 0.0, 0.0);
    obs_bad.acceleration_lidar = Eigen::Vector3d(0.5, 0.0, kG + 0.8);
    obs_bad.acc_norm_mean = obs_bad.acceleration_lidar.norm();
    EXPECT_FALSE(pgo::evaluateGravityObservation(obs_bad, 2.0, 2, cfg).valid_for_factor);
}

TEST(P1GravityModels, PgoBackendIntegrationStaticInitThenDynamicFactorAndF02Cutoff)
{
    char pattern[] = "/tmp/fastlio_p1_gdyn_XXXXXX";
    const char* tmp = mkdtemp(pattern);
    ASSERT_NE(tmp, nullptr);
    const std::string dir(tmp);

    PgoConfig pcfg;
    pcfg.enabled = true;
    pcfg.enable_gravity_factors = true;
    pcfg.gravity_model_mode = "dynamic";
    pcfg.gravity_consensus_frames = 1;
    pcfg.enable_mu_gravity_gating = true;
    pcfg.gravity_mu_thresh = 1.0;
    pcfg.gravity_mu_hard_cutoff = 50.0;
    pcfg.gravity_dynamic_min_sigma_deg = 4.5;
    pcfg.diagnostics_directory = dir;

    {
        PgoBackend backend(pcfg);
        backend.start();

        // Frames 0..1: moving only -> must NOT initialize gravity reference
        for(int i = 0; i < 2; ++i)
        {
            auto kf = makeKf(1.0 + i, static_cast<std::uint64_t>(i + 1), 1.0 * i, 10.0);
            kf.gravity.speed_mps = 1.0;
            kf.gravity.lin_acc_world = Eigen::Vector3d(0.6, 0.0, 0.0);
            kf.gravity.lin_acc_lidar = Eigen::Vector3d(0.6, 0.0, 0.0);
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.6, 0.0, kG);
            kf.gravity.acc_norm_mean = kf.gravity.acceleration_lidar.norm();
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }

        // Frame 2: static -> initializes reference and inserts static factor (used_comp=0)
        ASSERT_TRUE(backend.enqueueKeyframe(makeKf(3.0, 3, 2.0, 10.0)));

        // Frame 3: moving with mu_att=10 <= 50 -> inserts dynamic compensated factor (used_comp=1)
        {
            auto kf = makeKf(4.0, 4, 3.0, 10.0);
            kf.gravity.speed_mps = 1.0;
            kf.gravity.lin_acc_world = Eigen::Vector3d(0.6, 0.0, 0.0);
            kf.gravity.lin_acc_lidar = Eigen::Vector3d(0.6, 0.0, 0.0);
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.6, 0.0, kG);
            kf.gravity.acc_norm_mean = kf.gravity.acceleration_lidar.norm();
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }

        // Frame 4: moving with mu_att=200 > 50 -> rejected by F02 hard cutoff
        {
            auto kf = makeKf(5.0, 5, 4.0, 200.0);
            kf.gravity.speed_mps = 1.0;
            kf.gravity.lin_acc_world = Eigen::Vector3d(0.6, 0.0, 0.0);
            kf.gravity.lin_acc_lidar = Eigen::Vector3d(0.6, 0.0, 0.0);
            kf.gravity.acceleration_lidar = Eigen::Vector3d(0.6, 0.0, kG);
            kf.gravity.acc_norm_mean = kf.gravity.acceleration_lidar.norm();
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        backend.stop();
    }

    const auto grows = readCsvDict(dir + "/gravity.csv");
    ASSERT_EQ(grows.size(), 5u);
    EXPECT_EQ(grows[0].at("reference_initialized"), "0");
    EXPECT_EQ(grows[0].at("inserted"), "0");
    EXPECT_EQ(grows[1].at("reference_initialized"), "0");
    EXPECT_EQ(grows[1].at("inserted"), "0");

    EXPECT_EQ(grows[2].at("reference_initialized"), "1");
    EXPECT_EQ(grows[2].at("inserted"), "1");
    EXPECT_EQ(grows[2].at("used_comp"), "0");

    EXPECT_EQ(grows[3].at("reference_initialized"), "1");
    EXPECT_EQ(grows[3].at("inserted"), "1");
    EXPECT_EQ(grows[3].at("used_comp"), "1");
    EXPECT_GE(std::stod(grows[3].at("sigma_rad")) * kRad2Deg, 4.5 - 1e-6);

    EXPECT_EQ(grows[4].at("inserted"), "0");
    EXPECT_EQ(grows[4].at("used_comp"), "0");
    EXPECT_GT(std::stod(grows[4].at("mu_att")), 50.0);

    std::filesystem::remove_all(dir);
}
} // namespace
