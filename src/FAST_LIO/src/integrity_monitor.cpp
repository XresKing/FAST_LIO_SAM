#include "integrity_monitor.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

namespace pgo
{

const char* integrityStateName(const IntegrityState state) noexcept
{
    switch(state)
    {
        case IntegrityState::NOMINAL: return "NOMINAL";
        case IntegrityState::DEGRADED: return "DEGRADED";
        case IntegrityState::COASTING: return "COASTING";
        case IntegrityState::UNAVAILABLE: return "UNAVAILABLE";
        case IntegrityState::RECOVERING: return "RECOVERING";
    }
    return "UNKNOWN";
}

IntegrityMonitor::IntegrityMonitor(const IntegrityConfig& config)
    : config_(config)
{
    reset();
}

void IntegrityMonitor::reset()
{
    state_ = IntegrityState::NOMINAL;
    latest_ = IntegrityReport();
    summary_ = IntegritySummaryStats();
    has_prev_ = false;
    prev_stamp_ = 0.0;
    prev_pos_world_.setZero();
    prev_vel_world_.setZero();
    last_along_world_ = Eigen::Vector3d::UnitX();
    in_coasting_ = false;
    coast_start_stamp_ = 0.0;
    coasting_duration_s_ = 0.0;
    coast_var_base_ = 0.0;
    high_accel_streak_ = 0;
    recovery_healthy_streak_ = 0;
    in_outage_episode_ = false;
}

double IntegrityMonitor::coastingVarianceAt(const double t_c) const noexcept
{
    if(!std::isfinite(t_c) || t_c <= 0.0)
        return 0.0;
    const double t2 = t_c * t_c;
    const double t4 = t2 * t2;
    const double t6 = t4 * t2;
    const double sv = std::max(0.0, config_.coast_init_vel_sigma_mps);
    const double sa = std::max(0.0, config_.coast_acc_sigma_mps2);
    const double sg = std::max(0.0, config_.gravity_mps2 * config_.coast_gyr_bias_sigma_rps);
    return (sv * sv) * t2 + 0.25 * (sa * sa) * t4 + (1.0 / 36.0) * (sg * sg) * t6;
}

IntegrityReport IntegrityMonitor::update(const IntegrityObservation& obs)
{
    IntegrityReport rep;
    rep.stamp = obs.stamp;
    rep.frame_id = obs.frame_id;
    rep.ieskf_committed = obs.ieskf_committed;
    rep.cloud_empty = obs.cloud_empty;
    rep.effective_matches = obs.effective_matches;
    rep.trust_score = std::isfinite(obs.trust_score) ? std::clamp(obs.trust_score, 0.0, 1.0) : 0.0;
    rep.pos_world = obs.pos_world;

    double dt = 0.0;
    double fd_speed_mps = 0.0;
    double fd_accel_mps2 = 0.0;
    const bool finite_pose = obs.pos_world.allFinite() && obs.vel_world.allFinite() &&
                             obs.rot_world_imu.allFinite() && std::isfinite(obs.stamp);
    if(has_prev_ && finite_pose && obs.stamp > prev_stamp_ + 1e-4)
    {
        dt = obs.stamp - prev_stamp_;
        fd_speed_mps = (obs.pos_world - prev_pos_world_).norm() / dt;
        const Eigen::Vector3d cur_v = (obs.pos_world - prev_pos_world_) / dt;
        fd_accel_mps2 = (cur_v - prev_vel_world_).norm() / dt;
    }
    const double vel_state_mps = obs.vel_world.allFinite() ? obs.vel_world.norm() : 0.0;
    rep.speed_mps = std::max(fd_speed_mps, vel_state_mps);

    // Kinematic plausibility checks.
    const bool accel_violation = (dt > 1e-4 && fd_accel_mps2 > config_.max_plausible_accel_mps2);
    high_accel_streak_ = accel_violation ? (high_accel_streak_ + 1) : 0;
    const bool kinematic_nonfinite = !finite_pose;
    const bool kinematic_speed_bad = (rep.speed_mps > config_.max_plausible_speed_mps);
    const bool kinematic_accel_bad = (high_accel_streak_ >= std::max(1, config_.accel_confirm_scans));
    const bool kinematic_bad = kinematic_nonfinite || kinematic_speed_bad || kinematic_accel_bad;

    // Extract observability scalars.
    rep.mu_min = (obs.geometry.mu_valid && obs.geometry.mu.allFinite())
        ? std::max(0.0, obs.geometry.mu(0))
        : 1.0;
    rep.lam_t0 = (obs.geometry.valid && obs.geometry.lambda_t.allFinite())
        ? std::max(0.0, obs.geometry.lambda_t(0))
        : 1.0;

    // Un-reset monotonic pure-IMU coasting variance accumulator (N03).
    const bool has_valid_lidar = obs.ieskf_committed && !obs.cloud_empty && !obs.quarantined;
    if(!has_valid_lidar)
    {
        if(!in_coasting_)
        {
            in_coasting_ = true;
            coast_start_stamp_ = has_prev_ ? prev_stamp_ : obs.stamp;
            coasting_duration_s_ = std::max(0.0, obs.stamp - coast_start_stamp_);
            coast_var_base_ = 0.0;
        }
        else if(std::isfinite(obs.stamp) && obs.stamp >= coast_start_stamp_)
        {
            coasting_duration_s_ = obs.stamp - coast_start_stamp_;
        }
        rep.coasting_s = coasting_duration_s_;
    }
    else
    {
        // Only clear coasting timer once we are not in UNAVAILABLE/RECOVERING awaiting verification.
        if(state_ != IntegrityState::UNAVAILABLE && state_ != IntegrityState::RECOVERING)
        {
            in_coasting_ = false;
            coasting_duration_s_ = 0.0;
            coast_var_base_ = 0.0;
        }
        rep.coasting_s = coasting_duration_s_;
    }

    // Build causal 3x3 world-frame position covariance P_p.
    Eigen::Matrix3d P_p_raw = Eigen::Matrix3d::Zero();
    if(obs.pos_cov_world.allFinite())
    {
        P_p_raw = 0.5 * (obs.pos_cov_world + obs.pos_cov_world.transpose());
    }
    else
    {
        P_p_raw = Eigen::Matrix3d::Identity() * 1.0;
    }
    Eigen::Matrix3d P_p = P_p_raw;
    if(in_coasting_)
    {
        const double coast_var = coast_var_base_ + coastingVarianceAt(coasting_duration_s_);
        // Add strictly monotonic isotropic dead-reckoning variance floor.
        P_p.diagonal().array() += coast_var;
    }

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es_raw(P_p_raw);
    const double lam_max_raw = (es_raw.info() == Eigen::Success && es_raw.eigenvalues().allFinite())
        ? std::max(0.0, es_raw.eigenvalues()(2))
        : 0.0;

    // Causal local operational covariance (IESKF + M1.5 delta, plus un-reset coasting floor).
    Eigen::Matrix3d P_local_raw = obs.local_pos_cov_world.allFinite()
        ? (0.5 * (obs.local_pos_cov_world + obs.local_pos_cov_world.transpose())).eval()
        : Eigen::Matrix3d(Eigen::Matrix3d::Identity() * 0.01);
    Eigen::Matrix3d P_local = P_local_raw;
    if(in_coasting_)
    {
        const double coast_var = coast_var_base_ + coastingVarianceAt(coasting_duration_s_);
        P_local.diagonal().array() += coast_var;
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es_loc(P_local);
    const double lam_max_loc = (es_loc.info() == Eigen::Success && es_loc.eigenvalues().allFinite())
        ? std::max(0.0, es_loc.eigenvalues()(2))
        : 0.0;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es_loc_raw(P_local_raw);
    const double lam_max_loc_raw = (es_loc_raw.info() == Eigen::Success && es_loc_raw.eigenvalues().allFinite())
        ? std::max(0.0, es_loc_raw.eigenvalues()(2))
        : 0.0;

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es_p(P_p);
    double lam_max_p = 0.0;
    Eigen::Vector3d dom_cov_dir = Eigen::Vector3d::UnitX();
    if(es_p.info() == Eigen::Success && es_p.eigenvalues().allFinite())
    {
        lam_max_p = std::max(0.0, es_p.eigenvalues()(2));
        dom_cov_dir = es_p.eigenvectors().col(2).normalized();
    }

    // Four key directional unit vectors in world frame.
    if(obs.geometry.valid && obs.geometry.V_t_imu.allFinite() && obs.rot_world_imu.allFinite())
    {
        const Eigen::Vector3d w = obs.rot_world_imu * obs.geometry.V_t_imu.col(0);
        rep.u_weak_world = (w.norm() > 1e-6) ? w.normalized() : dom_cov_dir;
    }
    else
    {
        rep.u_weak_world = dom_cov_dir;
    }

    if(obs.grav_world.allFinite() && obs.grav_world.norm() > 1e-6)
        rep.u_vert_world = (-obs.grav_world).normalized();
    else
        rep.u_vert_world = Eigen::Vector3d::UnitZ();

    if(obs.vel_world.allFinite() && obs.vel_world.norm() > 0.2)
    {
        last_along_world_ = obs.vel_world.normalized();
    }
    else if(obs.rot_world_imu.allFinite())
    {
        const Eigen::Vector3d bx = obs.rot_world_imu.col(0);
        if(bx.norm() > 1e-6)
            last_along_world_ = bx.normalized();
    }
    rep.u_along_world = last_along_world_;

    const Eigen::Vector3d lat_raw = rep.u_vert_world.cross(rep.u_along_world);
    if(lat_raw.norm() > 1e-6)
    {
        rep.u_lat_world = lat_raw.normalized();
    }
    else
    {
        const Eigen::Vector3d fallback = Eigen::Vector3d::UnitX().cross(rep.u_along_world);
        rep.u_lat_world = (fallback.norm() > 1e-6) ? fallback.normalized() : Eigen::Vector3d::UnitY();
    }

    auto dirSigma = [&](const Eigen::Vector3d& u) -> double {
        const double v = u.transpose() * P_p * u;
        return std::sqrt(std::max(0.0, v));
    };
    rep.sigma_weak_m = dirSigma(rep.u_weak_world);
    rep.sigma_vert_m = dirSigma(rep.u_vert_world);
    rep.sigma_along_m = dirSigma(rep.u_along_world);
    rep.sigma_lat_m = dirSigma(rep.u_lat_world);
    rep.sigma_3d_m = std::sqrt(lam_max_p);

    // Fault bias term when trust degrades below trust_min_score.
    double b_fault = 0.0;
    if(rep.trust_score < config_.trust_min_score)
    {
        const double res_scale = std::max(config_.trust_res_ref_m,
                                          std::isfinite(obs.residual_rms_m) ? obs.residual_rms_m : config_.trust_res_ref_m);
        const double deficit = 1.0 - rep.trust_score / std::max(0.05, config_.trust_min_score);
        b_fault = std::max(0.0, config_.fault_bias_gain * deficit * res_scale);
    }

    const double k = std::max(0.0, config_.k_alpha);
    rep.pl_weak_m = k * rep.sigma_weak_m + std::max(0.0, config_.bias_weak_m) + b_fault;
    rep.pl_vert_m = k * rep.sigma_vert_m + std::max(0.0, config_.bias_vert_m) + b_fault;
    rep.pl_along_m = k * rep.sigma_along_m + std::max(0.0, config_.bias_along_m) + b_fault;
    rep.pl_lat_m = k * rep.sigma_lat_m + std::max(0.0, config_.bias_lat_m) + b_fault;
    rep.pl_3d_m = k * rep.sigma_3d_m + std::max(0.0, config_.bias_3d_m) + b_fault;
    rep.pl_local_3d_m = k * std::sqrt(lam_max_loc) + std::max(0.0, config_.bias_3d_m) + b_fault;

    // Two-tier integrity semantics:
    //   DEGRADED (trusted=true): global PL > alert_limit_m OR weak geometry/trust.
    //   UNAVAILABLE (trusted=false): kinematic failure, coast timeout, quarantine,
    //     local PL > local_alert_limit_m, OR catastrophic global PL > hard_global_alert_limit_m.
    const double pl_3d_raw = k * std::sqrt(lam_max_raw) + std::max(0.0, config_.bias_3d_m) + b_fault;
    const double pl_loc_raw = k * std::sqrt(lam_max_loc_raw) + std::max(0.0, config_.bias_3d_m) + b_fault;
    const bool in_recovery_wait = (state_ == IntegrityState::UNAVAILABLE || state_ == IntegrityState::RECOVERING);
    const bool pl_global_warn = (rep.pl_3d_m > config_.alert_limit_m);
    const bool pl_global_cat = (rep.pl_3d_m > config_.hard_global_alert_limit_m);
    const bool pl_global_cat_raw = (pl_3d_raw > config_.hard_global_alert_limit_m);
    const bool pl_local_exceeded = (rep.pl_local_3d_m > config_.local_alert_limit_m);
    const bool pl_local_raw_exceeded = (pl_loc_raw > config_.local_alert_limit_m);
    const bool hard_pl_exceeded = pl_local_exceeded || pl_global_cat;
    const bool hard_pl_raw_exceeded = pl_local_raw_exceeded || pl_global_cat_raw;
    const bool coast_timeout = !has_valid_lidar && in_coasting_ && (coasting_duration_s_ > config_.max_coasting_sec);
    const bool degraded_geom =
        (obs.geometry.mu_valid && rep.mu_min < config_.mu_degen_thresh) ||
        (obs.geometry.valid && rep.lam_t0 < config_.geom_obs_trans_thresh) ||
        (rep.trust_score < config_.trust_min_score);

    const char* reason = "nominal";
    IntegrityState next = state_;

    if(kinematic_bad || coast_timeout || obs.quarantined ||
       (hard_pl_exceeded && !(in_recovery_wait && has_valid_lidar && !hard_pl_raw_exceeded)))
    {
        next = IntegrityState::UNAVAILABLE;
        recovery_healthy_streak_ = 0;
        if(kinematic_nonfinite) reason = "kinematic_nonfinite";
        else if(kinematic_speed_bad) reason = "kinematic_speed";
        else if(kinematic_accel_bad) reason = "kinematic_accel";
        else if(obs.quarantined) reason = "quarantined";
        else if(coast_timeout) reason = "coasting_timeout";
        else if(pl_global_cat) reason = "pl_global_catastrophic";
        else reason = "pl_local_exceeded";
    }
    else if(in_recovery_wait)
    {
        const bool recovery_ok =
            has_valid_lidar &&
            obs.effective_matches >= config_.recovery_min_matches &&
            rep.trust_score >= config_.trust_min_score &&
            !hard_pl_raw_exceeded && !kinematic_bad;
        if(recovery_ok)
        {
            next = IntegrityState::RECOVERING;
            ++recovery_healthy_streak_;
            reason = "recovering_verify";
            if(recovery_healthy_streak_ >= std::max(1, config_.recovery_verify_scans))
            {
                in_coasting_ = false;
                coasting_duration_s_ = 0.0;
                coast_var_base_ = 0.0;
                recovery_healthy_streak_ = 0;
                next = (degraded_geom || pl_global_warn) ? IntegrityState::DEGRADED : IntegrityState::NOMINAL;
                reason = (degraded_geom || pl_global_warn) ? "recovered_degraded" : "recovered_nominal";
                if(in_outage_episode_)
                {
                    ++summary_.recovery_successes;
                    in_outage_episode_ = false;
                }
            }
        }
        else
        {
            recovery_healthy_streak_ = 0;
            next = IntegrityState::UNAVAILABLE;
            reason = has_valid_lidar ? "recovery_rejected" : "coasting_while_unavail";
        }
    }
    else if(!has_valid_lidar)
    {
        next = IntegrityState::COASTING;
        reason = obs.cloud_empty ? "coasting_empty_cloud" : "coasting_uncommitted";
    }
    else if(degraded_geom || pl_global_warn)
    {
        next = IntegrityState::DEGRADED;
        if(pl_global_warn && !degraded_geom) reason = "degraded_global_pl";
        else if(obs.geometry.mu_valid && rep.mu_min < config_.mu_degen_thresh) reason = "degraded_low_mu";
        else if(obs.geometry.valid && rep.lam_t0 < config_.geom_obs_trans_thresh) reason = "degraded_low_eig";
        else reason = "degraded_low_trust";
    }
    else
    {
        next = IntegrityState::NOMINAL;
        reason = "nominal";
    }

    if(next == IntegrityState::UNAVAILABLE && state_ != IntegrityState::UNAVAILABLE &&
       state_ != IntegrityState::RECOVERING)
    {
        ++summary_.recovery_episodes;
        in_outage_episode_ = true;
    }

    state_ = next;
    rep.state = state_;
    rep.trusted = (state_ == IntegrityState::NOMINAL ||
                   state_ == IntegrityState::DEGRADED ||
                   state_ == IntegrityState::COASTING);
    rep.reason = reason;

    // Update summary telemetry.
    ++summary_.total_scans;
    const int sidx = std::clamp(static_cast<int>(state_), 0, 4);
    ++summary_.state_counts[static_cast<std::size_t>(sidx)];
    const std::uint64_t trusted_cnt =
        summary_.state_counts[0] + summary_.state_counts[1] + summary_.state_counts[2];
    summary_.trusted_ratio = static_cast<double>(trusted_cnt) /
                             static_cast<double>(summary_.total_scans);
    if(state_ != IntegrityState::NOMINAL && summary_.first_degraded_t < 0.0)
        summary_.first_degraded_t = obs.stamp;
    if(state_ == IntegrityState::UNAVAILABLE && summary_.first_unavail_t < 0.0)
        summary_.first_unavail_t = obs.stamp;
    if(!rep.trusted && has_prev_ && dt > 0.0)
        summary_.outage_total_s += dt;

    if(finite_pose)
    {
        const Eigen::Vector3d next_vel =
            (has_prev_ && dt > 1e-4)
                ? Eigen::Vector3d((obs.pos_world - prev_pos_world_) / dt)
                : obs.vel_world;
        prev_pos_world_ = obs.pos_world;
        prev_vel_world_ = next_vel;
    }
    prev_stamp_ = obs.stamp;
    has_prev_ = true;
    latest_ = rep;
    return rep;
}

} // namespace pgo
