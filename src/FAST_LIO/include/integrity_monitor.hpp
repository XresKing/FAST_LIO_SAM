#ifndef FAST_LIO_INTEGRITY_MONITOR_HPP
#define FAST_LIO_INTEGRITY_MONITOR_HPP

#include <Eigen/Dense>
#include <array>
#include <cstdint>
#include <string>

#include "pgo_measurements.hpp"

namespace pgo
{

/**
 * @brief Unified 5-state localization integrity semantics (gpt6_1.md §5.3 Designs 1-2, N03+N18).
 *
 * Output poses may remain continuous for visualization/logging, but ONLY states with
 * trusted == true may be claimed as valid localization.
 */
enum class IntegrityState : int
{
    NOMINAL = 0,     // Faithful frontend, high-confidence localization (trusted = true)
    DEGRADED = 1,    // Weak-axis uncertainty elevated / degraded regime (trusted = true while PL <= AL)
    COASTING = 2,    // No valid LiDAR update; short pure-IMU dead-reckoning (trusted while coast_s <= max_coasting_sec && PL <= AL)
    UNAVAILABLE = 3, // PL > AL, coast timeout, or kinematic implausibility (trusted = false)
    RECOVERING = 4   // Valid LiDAR resumed after UNAVAILABLE; awaiting independent verification (trusted = false)
};

const char* integrityStateName(IntegrityState state) noexcept;

struct IntegrityConfig
{
    bool enabled = true;

    // Directional Protection Level calibration: PL_i = k_alpha * sigma_i + B_i + B_fault(t).
    // Conformal-calibrated on 4-seq split (exp01, exp07, Offroad1, Tunneling4; alpha=0.01, n=6115).
    double k_alpha = 1.4317;
    double bias_weak_m = 0.25;
    double bias_vert_m = 0.0346;
    double bias_along_m = 0.1887;
    double bias_lat_m = 0.25;
    double bias_3d_m = 0.25;

    // Fault bias term triggered when trust score falls below threshold.
    double fault_bias_gain = 1.5;
    double trust_min_score = 0.35;
    double trust_res_ref_m = 0.030;
    double mu_degen_thresh = 0.30;
    double geom_obs_trans_thresh = 0.065;

    // Operational alert limits:
    //   alert_limit_m (2.0 m): global drift warning -> DEGRADED (trusted = true).
    //   local_alert_limit_m (2.0 m): local IESKF+M1.5+coasting limit -> UNAVAILABLE (trusted = false).
    //   hard_global_alert_limit_m (10.0 m): catastrophic global drift limit -> UNAVAILABLE (trusted = false).
    double alert_limit_m = 2.0;
    double local_alert_limit_m = 2.0;
    double hard_global_alert_limit_m = 10.0;

    // Pure-IMU coasting variance growth & hard termination limit (N03).
    double max_coasting_sec = 2.0;
    double coast_init_vel_sigma_mps = 0.15;
    double coast_acc_sigma_mps2 = 0.35;
    double coast_gyr_bias_sigma_rps = 0.01;
    double gravity_mps2 = 9.81;

    // Physical kinematic plausibility bounds.
    double max_plausible_speed_mps = 25.0;
    double max_plausible_accel_mps2 = 40.0;
    int accel_confirm_scans = 2;

    // Recovery hysteresis before restoring trusted localization from UNAVAILABLE.
    int recovery_verify_scans = 5;
    int recovery_min_matches = 25;
};

struct IntegrityObservation
{
    double stamp = 0.0;
    std::uint64_t frame_id = 0;
    bool ieskf_committed = false;
    bool cloud_empty = false;
    int effective_matches = 0;
    Eigen::Vector3d pos_world = Eigen::Vector3d::Zero();
    Eigen::Vector3d vel_world = Eigen::Vector3d::Zero();
    Eigen::Matrix3d rot_world_imu = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d pos_cov_world = Eigen::Matrix3d::Identity() * 0.01;
    Eigen::Matrix3d local_pos_cov_world = Eigen::Matrix3d::Identity() * 0.01;
    Eigen::Vector3d grav_world = Eigen::Vector3d(0.0, 0.0, -9.81);
    GeometrySnapshot geometry;
    double residual_rms_m = 0.0;
    double trust_score = 1.0;
    bool quarantined = false;
};

struct IntegrityReport
{
    double stamp = 0.0;
    std::uint64_t frame_id = 0;
    IntegrityState state = IntegrityState::NOMINAL;
    bool trusted = true;
    bool ieskf_committed = false;
    bool cloud_empty = false;
    int effective_matches = 0;
    double coasting_s = 0.0;
    double speed_mps = 0.0;
    double mu_min = 1.0;
    double lam_t0 = 1.0;
    double trust_score = 1.0;

    double sigma_weak_m = 0.0;
    double sigma_vert_m = 0.0;
    double sigma_along_m = 0.0;
    double sigma_lat_m = 0.0;
    double sigma_3d_m = 0.0;

    double pl_weak_m = 0.0;
    double pl_vert_m = 0.0;
    double pl_along_m = 0.0;
    double pl_lat_m = 0.0;
    double pl_3d_m = 0.0;
    double pl_local_3d_m = 0.0;

    Eigen::Vector3d u_weak_world = Eigen::Vector3d::UnitX();
    Eigen::Vector3d u_vert_world = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d u_along_world = Eigen::Vector3d::UnitX();
    Eigen::Vector3d u_lat_world = Eigen::Vector3d::UnitY();
    Eigen::Vector3d pos_world = Eigen::Vector3d::Zero();
    std::string reason = "nominal";
};

struct IntegritySummaryStats
{
    std::uint64_t total_scans = 0;
    std::array<std::uint64_t, 5> state_counts{{0, 0, 0, 0, 0}};
    double trusted_ratio = 1.0;
    double first_degraded_t = -1.0;
    double first_unavail_t = -1.0;
    double outage_total_s = 0.0;
    std::uint64_t recovery_episodes = 0;
    std::uint64_t recovery_successes = 0;
};

/**
 * @brief Stateful causal localization integrity monitor with un-reset coasting uncertainty.
 *
 * Key invariant (N03): coasting variance accumulates monotonically across consecutive
 * !ieskf_committed / cloud_empty scans and is NEVER reset by emitting fallback keyframes.
 */
class IntegrityMonitor
{
public:
    explicit IntegrityMonitor(const IntegrityConfig& config = IntegrityConfig());

    void setConfig(const IntegrityConfig& config) { config_ = config; }
    const IntegrityConfig& config() const { return config_; }

    void reset();

    IntegrityReport update(const IntegrityObservation& obs);

    bool allowsCoastingKeyframe() const noexcept
    {
        return state_ == IntegrityState::COASTING &&
               coasting_duration_s_ <= config_.max_coasting_sec;
    }

    IntegrityState state() const noexcept { return state_; }
    const IntegrityReport& latestReport() const noexcept { return latest_; }
    const IntegritySummaryStats& summary() const noexcept { return summary_; }

    /// Exact pure-IMU coasting variance increment at elapsed coasting duration t_c (seconds).
    double coastingVarianceAt(double t_c) const noexcept;

private:
    IntegrityConfig config_;
    IntegrityState state_ = IntegrityState::NOMINAL;
    IntegrityReport latest_;
    IntegritySummaryStats summary_;

    bool has_prev_ = false;
    double prev_stamp_ = 0.0;
    Eigen::Vector3d prev_pos_world_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d prev_vel_world_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d last_along_world_ = Eigen::Vector3d::UnitX();

    bool in_coasting_ = false;
    double coast_start_stamp_ = 0.0;
    double coasting_duration_s_ = 0.0;
    double coast_var_base_ = 0.0;

    int high_accel_streak_ = 0;
    int recovery_healthy_streak_ = 0;
    bool in_outage_episode_ = false;
};

} // namespace pgo

#endif // FAST_LIO_INTEGRITY_MONITOR_HPP
