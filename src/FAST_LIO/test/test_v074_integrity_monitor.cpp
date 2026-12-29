#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>

#include "integrity_monitor.hpp"

namespace
{

pgo::IntegrityObservation makeHealthyObs(double stamp, std::uint64_t frame_id, double x)
{
    pgo::IntegrityObservation obs;
    obs.stamp = stamp;
    obs.frame_id = frame_id;
    obs.ieskf_committed = true;
    obs.cloud_empty = false;
    obs.effective_matches = 200;
    obs.pos_world = Eigen::Vector3d(x, 0.0, 0.0);
    obs.vel_world = Eigen::Vector3d(1.0, 0.0, 0.0);
    obs.rot_world_imu = Eigen::Matrix3d::Identity();
    obs.pos_cov_world = Eigen::Matrix3d::Identity() * 0.01;
    obs.grav_world = Eigen::Vector3d(0.0, 0.0, -9.81);
    obs.geometry.valid = true;
    obs.geometry.mu_valid = true;
    obs.geometry.mu = Eigen::Matrix<double, 6, 1>::Constant(1.2);
    obs.geometry.lambda_t = Eigen::Vector3d(0.25, 0.40, 0.60);
    obs.geometry.V_t_imu = Eigen::Matrix3d::Identity();
    obs.residual_rms_m = 0.02;
    obs.trust_score = 0.90;
    obs.quarantined = false;
    return obs;
}

} // namespace

TEST(IntegrityMonitorTest, AllFiveStateTransitions)
{
    pgo::IntegrityConfig cfg;
    cfg.max_coasting_sec = 1.0;
    cfg.alert_limit_m = 2.0;
    cfg.recovery_verify_scans = 3;
    cfg.recovery_min_matches = 25;
    cfg.mu_degen_thresh = 0.30;
    cfg.trust_min_score = 0.35;
    pgo::IntegrityMonitor mon(cfg);

    // 1. NOMINAL
    auto r1 = mon.update(makeHealthyObs(1.0, 1, 0.0));
    EXPECT_EQ(r1.state, pgo::IntegrityState::NOMINAL);
    EXPECT_TRUE(r1.trusted);

    // 2. DEGRADED (low mu)
    auto deg_obs = makeHealthyObs(1.1, 2, 0.1);
    deg_obs.geometry.mu.setConstant(0.10);
    auto r2 = mon.update(deg_obs);
    EXPECT_EQ(r2.state, pgo::IntegrityState::DEGRADED);
    EXPECT_TRUE(r2.trusted);

    // 3. COASTING (empty cloud within max_coasting_sec)
    auto coast_obs = makeHealthyObs(1.5, 3, 0.5);
    coast_obs.ieskf_committed = false;
    coast_obs.cloud_empty = true;
    coast_obs.effective_matches = 0;
    auto r3 = mon.update(coast_obs);
    EXPECT_EQ(r3.state, pgo::IntegrityState::COASTING);
    EXPECT_TRUE(r3.trusted);
    EXPECT_TRUE(mon.allowsCoastingKeyframe());

    // 4. UNAVAILABLE (coasting timeout > 1.0 s)
    auto timeout_obs = makeHealthyObs(2.5, 4, 1.5);
    timeout_obs.ieskf_committed = false;
    timeout_obs.cloud_empty = true;
    timeout_obs.effective_matches = 0;
    auto r4 = mon.update(timeout_obs);
    EXPECT_EQ(r4.state, pgo::IntegrityState::UNAVAILABLE);
    EXPECT_FALSE(r4.trusted);
    EXPECT_FALSE(mon.allowsCoastingKeyframe());
    EXPECT_EQ(r4.reason, "coasting_timeout");

    // 5. RECOVERING (must stay untrusted for recovery_verify_scans - 1 scans)
    auto rec1 = mon.update(makeHealthyObs(2.6, 5, 1.6));
    EXPECT_EQ(rec1.state, pgo::IntegrityState::RECOVERING);
    EXPECT_FALSE(rec1.trusted);

    auto rec2 = mon.update(makeHealthyObs(2.7, 6, 1.7));
    EXPECT_EQ(rec2.state, pgo::IntegrityState::RECOVERING);
    EXPECT_FALSE(rec2.trusted);

    // 6. Back to NOMINAL on 3rd consecutive healthy scan!
    auto rec3 = mon.update(makeHealthyObs(2.8, 7, 1.8));
    EXPECT_EQ(rec3.state, pgo::IntegrityState::NOMINAL);
    EXPECT_TRUE(rec3.trusted);
    EXPECT_EQ(mon.summary().recovery_episodes, 1u);
    EXPECT_EQ(mon.summary().recovery_successes, 1u);
}

TEST(IntegrityMonitorTest, MonotonicProtectionLevelUnderCoasting)
{
    pgo::IntegrityConfig cfg;
    cfg.max_coasting_sec = 2.0;
    cfg.alert_limit_m = 2.0;
    cfg.k_alpha = 3.0;
    pgo::IntegrityMonitor mon(cfg);

    auto r0 = mon.update(makeHealthyObs(0.0, 1, 0.0));
    double prev_sig_w = r0.sigma_weak_m;
    double prev_pl_3d = r0.pl_3d_m;
    bool hit_unavail = false;

    for(int i = 1; i <= 15; ++i)
    {
        auto obs = makeHealthyObs(0.2 * i, static_cast<std::uint64_t>(i + 1), 0.2 * i);
        obs.ieskf_committed = false;
        obs.cloud_empty = true;
        obs.effective_matches = 0;
        // Even if caller passes a constant/reset covariance, monitor MUST grow monotonically!
        obs.pos_cov_world = Eigen::Matrix3d::Identity() * 0.01;
        auto r = mon.update(obs);
        EXPECT_GT(r.sigma_weak_m, prev_sig_w);
        EXPECT_GT(r.pl_3d_m, prev_pl_3d);
        prev_sig_w = r.sigma_weak_m;
        prev_pl_3d = r.pl_3d_m;
        if(r.state == pgo::IntegrityState::UNAVAILABLE)
        {
            hit_unavail = true;
            EXPECT_FALSE(mon.allowsCoastingKeyframe());
        }
    }
    EXPECT_TRUE(hit_unavail);
}

TEST(IntegrityMonitorTest, KinematicSpikeImmediateUnavailable)
{
    pgo::IntegrityConfig cfg;
    cfg.max_plausible_speed_mps = 25.0;
    pgo::IntegrityMonitor mon(cfg);

    auto r1 = mon.update(makeHealthyObs(1.0, 1, 0.0));
    EXPECT_EQ(r1.state, pgo::IntegrityState::NOMINAL);

    auto spike = makeHealthyObs(1.1, 2, 5.0); // 50 m/s jump!
    auto r2 = mon.update(spike);
    EXPECT_EQ(r2.state, pgo::IntegrityState::UNAVAILABLE);
    EXPECT_FALSE(r2.trusted);
    EXPECT_EQ(r2.reason, "kinematic_speed");
}

TEST(IntegrityMonitorTest, ExactDirectionalProtectionLevelFormula)
{
    pgo::IntegrityConfig cfg;
    cfg.k_alpha = 2.75;
    cfg.bias_weak_m = 0.04;
    cfg.bias_vert_m = 0.03;
    cfg.bias_along_m = 0.05;
    cfg.bias_lat_m = 0.02;
    cfg.bias_3d_m = 0.06;
    cfg.alert_limit_m = 100.0;
    pgo::IntegrityMonitor mon(cfg);

    auto obs = makeHealthyObs(1.0, 1, 0.0);
    // Anisotropic diagonal covariance: X=0.04 (sigma=0.2), Y=0.01 (sigma=0.1), Z=0.09 (sigma=0.3)
    obs.pos_cov_world = Eigen::Vector3d(0.04, 0.01, 0.09).asDiagonal();
    obs.vel_world = Eigen::Vector3d(0.0, 1.0, 0.0); // along = +Y, lat = -X
    obs.geometry.V_t_imu = Eigen::Matrix3d::Identity(); // weak = +X
    obs.grav_world = Eigen::Vector3d(0.0, 0.0, -9.81); // vert = +Z
    obs.trust_score = 1.0; // zero fault bias

    auto r = mon.update(obs);
    EXPECT_NEAR(r.sigma_weak_m, 0.20, 1e-12);
    EXPECT_NEAR(r.sigma_along_m, 0.10, 1e-12);
    EXPECT_NEAR(r.sigma_lat_m, 0.20, 1e-12);
    EXPECT_NEAR(r.sigma_vert_m, 0.30, 1e-12);
    EXPECT_NEAR(r.sigma_3d_m, 0.30, 1e-12);

    EXPECT_NEAR(r.pl_weak_m, 2.75 * 0.20 + 0.04, 1e-12);
    EXPECT_NEAR(r.pl_along_m, 2.75 * 0.10 + 0.05, 1e-12);
    EXPECT_NEAR(r.pl_lat_m, 2.75 * 0.20 + 0.02, 1e-12);
    EXPECT_NEAR(r.pl_vert_m, 2.75 * 0.30 + 0.03, 1e-12);
    EXPECT_NEAR(r.pl_3d_m, 2.75 * 0.30 + 0.06, 1e-12);
}

TEST(IntegrityMonitorTest, OpenLoopGlobalDriftDegradesWithoutFalseUnavailable)
{
    pgo::IntegrityConfig cfg;
    cfg.k_alpha = 1.4317;
    cfg.bias_3d_m = 0.25;
    cfg.alert_limit_m = 2.0;
    cfg.local_alert_limit_m = 2.0;
    cfg.hard_global_alert_limit_m = 10.0;
    pgo::IntegrityMonitor mon(cfg);

    // Open-loop healthy outdoor odometry: local cov is tight, global cov grows to PL ~ 3.11 m.
    auto obs = makeHealthyObs(1.0, 1, 100.0);
    obs.local_pos_cov_world = Eigen::Matrix3d::Identity() * 0.01;
    obs.pos_cov_world = Eigen::Matrix3d::Identity() * 4.0;
    auto r1 = mon.update(obs);
    EXPECT_EQ(r1.state, pgo::IntegrityState::DEGRADED);
    EXPECT_TRUE(r1.trusted);
    EXPECT_EQ(r1.reason, "degraded_global_pl");

    // Catastrophic global uncertainty (e.g. prolonged null-space drift): PL > 10 m -> UNAVAILABLE!
    obs.stamp = 1.1;
    obs.frame_id = 2;
    obs.pos_cov_world = Eigen::Matrix3d::Identity() * 64.0;
    auto r2 = mon.update(obs);
    EXPECT_EQ(r2.state, pgo::IntegrityState::UNAVAILABLE);
    EXPECT_FALSE(r2.trusted);
    EXPECT_EQ(r2.reason, "pl_global_catastrophic");
}
