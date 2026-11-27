#include "dynamic_keyframe.hpp"
#include <algorithm>
#include <cmath>

namespace pgo
{

Matrix6 lidarToImuJacobian(const Eigen::Isometry3d& imu_T_lidar)
{
    Matrix6 result = Matrix6::Zero();
    const Eigen::Matrix3d& R_il = imu_T_lidar.linear();
    const Eigen::Vector3d& t_il = imu_T_lidar.translation();
    result.topLeftCorner<3, 3>() = skew(t_il) * R_il;
    result.topRightCorner<3, 3>() = R_il;
    result.bottomLeftCorner<3, 3>() = R_il;
    return result;
}

Eigen::Matrix<double, 6, 1> se3Log(const Eigen::Isometry3d& relative_pose)
{
    const Eigen::Matrix3d& R = relative_pose.linear();
    const Eigen::Vector3d& t = relative_pose.translation();
    const double cos_theta = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
    const double theta = std::acos(cos_theta);

    const Eigen::Vector3d vee(R(2, 1) - R(1, 2),
                              R(0, 2) - R(2, 0),
                              R(1, 0) - R(0, 1));
    Eigen::Vector3d omega;
    Eigen::Matrix3d V_inv = Eigen::Matrix3d::Identity();
    if(theta < 1e-7)
    {
        const double factor = 0.5 * (1.0 + theta * theta / 6.0);
        omega = factor * vee;
        const Eigen::Matrix3d W = skew(omega);
        V_inv = Eigen::Matrix3d::Identity() - 0.5 * W + (1.0 / 12.0) * (W * W);
    }
    else if(std::abs(M_PI - theta) < 1e-4)
    {
        Eigen::AngleAxisd aa(R);
        omega = aa.angle() * aa.axis();
        const double half_theta = 0.5 * aa.angle();
        const Eigen::Matrix3d W = skew(omega);
        const double coeff =
            (1.0 - half_theta * std::cos(half_theta) / std::sin(half_theta)) /
            (aa.angle() * aa.angle());
        V_inv = Eigen::Matrix3d::Identity() - 0.5 * W + coeff * (W * W);
    }
    else
    {
        omega = (0.5 * theta / std::sin(theta)) * vee;
        const Eigen::Matrix3d W = skew(omega);
        const double half_theta = 0.5 * theta;
        const double coeff =
            (1.0 - half_theta * std::cos(half_theta) / std::sin(half_theta)) /
            (theta * theta);
        V_inv = Eigen::Matrix3d::Identity() - 0.5 * W + coeff * (W * W);
    }

    Eigen::Matrix<double, 6, 1> xi;
    xi.head<3>() = omega;
    xi.tail<3>() = V_inv * t;
    return xi;
}

Matrix6 se3Adjoint(const Eigen::Isometry3d& pose)
{
    Matrix6 Ad = Matrix6::Zero();
    const Eigen::Matrix3d& R = pose.linear();
    const Eigen::Vector3d& t = pose.translation();
    Ad.topLeftCorner<3, 3>() = R;
    Ad.bottomLeftCorner<3, 3>() = skew(t) * R;
    Ad.bottomRightCorner<3, 3>() = R;
    return Ad;
}

Matrix6 computeEffectiveLidarMetric(const GeometrySnapshot& geometry,
                                    const DynamicKeyframeConfig& config)
{
    if(!geometry.valid || geometry.effective_points <= 0 ||
       !geometry.information_imu.allFinite() ||
       !isRotation(geometry.imu_T_lidar.linear()) ||
       !geometry.imu_T_lidar.translation().allFinite())
    {
        return Matrix6::Zero();
    }

    const double alpha_t = std::max(1e-6, config.soft_alpha_trans);
    const double alpha_r = std::max(1e-6, config.soft_alpha_rot);
    const double cut_t = std::max(1e-6, config.soft_cut_ratio * alpha_t);
    const double cut_r = std::max(1e-6, config.soft_cut_ratio * alpha_r);

    Matrix6 P_u_imu = Matrix6::Zero();
    P_u_imu.topLeftCorner<3, 3>() =
        degen::buildSoftProjector3(geometry.lambda_t, geometry.V_t_imu, alpha_t, cut_t);
    P_u_imu.bottomRightCorner<3, 3>() =
        degen::buildSoftProjector3(geometry.lambda_r, geometry.V_r_imu, alpha_r, cut_r);

    const double n_ref = std::max(1.0, config.reference_point_count);
    const Matrix6 H_eff_imu =
        (1.0 / n_ref) * P_u_imu * geometry.information_imu * P_u_imu.transpose();
    const Matrix6 J_il = lidarToImuJacobian(geometry.imu_T_lidar);
    Matrix6 H_eff_lidar = J_il.transpose() * H_eff_imu * J_il;
    H_eff_lidar = (0.5 * (H_eff_lidar + H_eff_lidar.transpose())).eval();
    return H_eff_lidar.allFinite() ? H_eff_lidar : Matrix6::Zero();
}
double computeDifferentialEntropyGain(const Matrix6& omega_new_lidar,
                                      const Matrix6& sigma_local_lidar,
                                      const Eigen::Isometry3d& delta_lidar,
                                      const Matrix6& step_odom_cov)
{
    if(!omega_new_lidar.allFinite() || !sigma_local_lidar.allFinite() ||
       !step_odom_cov.allFinite() || !isRotation(delta_lidar.linear()) ||
       !delta_lidar.translation().allFinite())
    {
        return 0.0;
    }

    const Matrix6 Ad_inv = se3Adjoint(delta_lidar.inverse());
    Matrix6 sigma_pred =
        Ad_inv * sigma_local_lidar * Ad_inv.transpose() + step_odom_cov;
    sigma_pred = (0.5 * (sigma_pred + sigma_pred.transpose())).eval();

    const Matrix6 omega_sym = 0.5 * (omega_new_lidar + omega_new_lidar.transpose());
    Eigen::SelfAdjointEigenSolver<Matrix6> omega_solver(omega_sym);
    if(omega_solver.info() != Eigen::Success)
    {
        return 0.0;
    }
    const Eigen::Matrix<double, 6, 1> sqrt_eigs =
        omega_solver.eigenvalues().cwiseMax(0.0).cwiseSqrt();
    const Matrix6 omega_sqrt =
        omega_solver.eigenvectors() * sqrt_eigs.asDiagonal() *
        omega_solver.eigenvectors().transpose();

    Matrix6 inner = Matrix6::Identity() + omega_sqrt * sigma_pred * omega_sqrt;
    inner = (0.5 * (inner + inner.transpose())).eval();
    Eigen::SelfAdjointEigenSolver<Matrix6> inner_solver(inner);
    if(inner_solver.info() != Eigen::Success)
    {
        return 0.0;
    }

    double delta_h = 0.0;
    for(int i = 0; i < 6; ++i)
    {
        delta_h += 0.5 * std::log(std::max(1.0, inner_solver.eigenvalues()(i)));
    }
    return std::isfinite(delta_h) ? std::max(0.0, delta_h) : 0.0;
}

void DynamicKeyframeGate::reset()
{
    has_prev_scan_ = false;
    prev_scan_stamp_ = 0.0;
    prev_lambda_min_ = 1.0;
    latest_lambda_min_ = 1.0;
    latest_lambda_rate_ = 0.0;
    in_degenerate_regime_ = false;
    last_anchor_stamp_ = -1e9;
    last_merge_stamp_ = -1e9;
    pending_aux_density_ = false;
    safe_bias_ = SafeImuBiasSnapshot();
}

void DynamicKeyframeGate::updateScanMetrics(const GeometrySnapshot& geometry,
                                            const Eigen::Vector3d& bg,
                                            const Eigen::Vector3d& ba,
                                            double& out_lambda_min,
                                            double& out_lambda_rate)
{
    if(!geometry.valid || !std::isfinite(geometry.stamp))
    {
        latest_lambda_min_ = 0.0;
        latest_lambda_rate_ = 0.0;
        out_lambda_min = 0.0;
        out_lambda_rate = 0.0;
        return;
    }

    double lam_min = 0.0;
    if(config.lambda_degen_thresh_trans > 0.0 && config.lambda_degen_thresh_rot > 0.0)
    {
        const double ratio_t = geometry.lambda_t.minCoeff() / config.lambda_degen_thresh_trans;
        const double ratio_r = geometry.lambda_r.minCoeff() / config.lambda_degen_thresh_rot;
        lam_min = std::max(0.0, std::min(ratio_t, ratio_r) * config.lambda_degen_thresh);
    }
    else
    {
        lam_min = std::max(0.0, std::min(geometry.lambda_t.minCoeff(), geometry.lambda_r.minCoeff()));
    }
    double rate = 0.0;
    if(has_prev_scan_ && geometry.stamp > prev_scan_stamp_ + 1e-4)
    {
        const double dt = geometry.stamp - prev_scan_stamp_;
        rate = (lam_min - prev_lambda_min_) / dt;
    }

    has_prev_scan_ = true;
    prev_scan_stamp_ = geometry.stamp;
    prev_lambda_min_ = lam_min;
    latest_lambda_min_ = lam_min;
    latest_lambda_rate_ = rate;

    if(lam_min >= config.lambda_degen_thresh && bg.allFinite() && ba.allFinite())
    {
        safe_bias_.valid = true;
        safe_bias_.stamp = geometry.stamp;
        safe_bias_.frame_id = geometry.frame_id;
        safe_bias_.bg = bg;
        safe_bias_.ba = ba;
    }

    out_lambda_min = latest_lambda_min_;
    out_lambda_rate = latest_lambda_rate_;
}
DynamicKeyframeDecision DynamicKeyframeGate::evaluate(
    bool has_last_keyframe,
    const Eigen::Isometry3d& last_pose_lidar,
    double last_stamp,
    const Eigen::Isometry3d& current_pose_lidar,
    double current_stamp,
    const GeometrySnapshot& geometry,
    const Matrix6& sigma_graph_latest,
    bool has_sigma_graph,
    const Matrix6& step_odom_cov,
    const Eigen::Vector3d& current_bg,
    const Eigen::Vector3d& current_ba)
{
    DynamicKeyframeDecision decision;
    double lam_min = 0.0;
    double lam_rate = 0.0;
    updateScanMetrics(geometry, current_bg, current_ba, lam_min, lam_rate);
    decision.lambda_min = lam_min;
    decision.lambda_min_rate = lam_rate;

    if(!has_last_keyframe)
    {
        decision.action = KeyframeAction::InsertNormal;
        if(geometry.valid && lam_min < config.lambda_degen_thresh)
        {
            in_degenerate_regime_ = true;
        }
        return decision;
    }

    const Eigen::Isometry3d delta = last_pose_lidar.inverse() * current_pose_lidar;
    const double dt = current_stamp - last_stamp;
    const double euclid_dist = delta.translation().norm();

    if(!config.enabled)
    {
        const double angle_deg = Eigen::AngleAxisd(delta.linear()).angle() * (180.0 / M_PI);
        if(euclid_dist >= config.info_distance_thresh ||
           angle_deg >= 10.0 ||
           dt >= config.max_time_interval)
        {
            decision.action = KeyframeAction::InsertNormal;
        }
        return decision;
    }

    const Matrix6 H_eff_lidar = computeEffectiveLidarMetric(geometry, config);
    const Eigen::Matrix<double, 6, 1> xi = se3Log(delta);
    const double quad = std::max(0.0, (xi.transpose() * H_eff_lidar * xi)(0, 0));
    decision.info_distance = std::sqrt(quad * std::max(1e-12, config.laser_point_cov));
    if(!std::isfinite(dt) || dt < std::max(0.0, config.min_time_interval))
    {
        return decision;
    }

    const bool cooldown_passed = (current_stamp - last_anchor_stamp_) >= config.anchor_cooldown_sec;
    if(geometry.valid && cooldown_passed)
    {
        if(!in_degenerate_regime_ &&
           lam_min >= config.lambda_degen_thresh &&
           lam_rate <= -config.grad_enter_thresh &&
           dt >= 0.05)
        {
            decision.action = KeyframeAction::InsertEntryAnchor;
            return decision;
        }
        if(in_degenerate_regime_ &&
           lam_min >= config.lambda_degen_thresh &&
           lam_rate >= config.grad_exit_thresh)
        {
            in_degenerate_regime_ = false;
            decision.action = KeyframeAction::InsertExitAnchor;
            decision.high_leverage_links = true;
            return decision;
        }
    }

    if(geometry.valid && lam_min < config.lambda_degen_thresh)
    {
        in_degenerate_regime_ = true;
    }
    else if(geometry.valid && lam_min >= 1.5 * config.lambda_degen_thresh)
    {
        in_degenerate_regime_ = false;
    }

    const bool time_cap_hit = dt >= config.max_time_interval;
    const bool euclid_cap_hit = euclid_dist >= config.max_euclid_distance;
    const bool cov_cap_hit =
        config.max_odom_cov_trace > 0.0 && step_odom_cov.allFinite() &&
        step_odom_cov.trace() >= config.max_odom_cov_trace;
    const bool aux_density_hit =
        pending_aux_density_ && decision.info_distance >= config.high_leverage_aux_info_thresh;
    const bool geodesic_reached = decision.info_distance >= config.info_distance_thresh;

    if(!geodesic_reached && !time_cap_hit && !euclid_cap_hit && !cov_cap_hit && !aux_density_hit)
    {
        decision.action = KeyframeAction::Skip;
        return decision;
    }

    const Matrix6 omega_new_lidar = H_eff_lidar;
    const Matrix6 sigma_local = has_sigma_graph ? sigma_graph_latest : Matrix6::Zero();
    decision.delta_entropy = computeDifferentialEntropyGain(
        omega_new_lidar, sigma_local, delta, step_odom_cov);

    if(aux_density_hit)
    {
        pending_aux_density_ = false;
        decision.action = KeyframeAction::InsertNormal;
        decision.high_leverage_links = true;
        return decision;
    }

    if(has_sigma_graph && !time_cap_hit && !euclid_cap_hit && !cov_cap_hit &&
       decision.delta_entropy < config.entropy_low_thresh)
    {
        if((current_stamp - last_merge_stamp_) >= config.merge_cooldown_sec)
        {
            last_merge_stamp_ = current_stamp;
            decision.action = KeyframeAction::MergeToLatest;
        }
        else
        {
            decision.action = KeyframeAction::Skip;
        }
        return decision;
    }

    if(decision.delta_entropy > config.entropy_high_thresh)
    {
        decision.action = KeyframeAction::InsertHighLeverage;
        decision.high_leverage_links = true;
        pending_aux_density_ = true;
        return decision;
    }

    decision.action = KeyframeAction::InsertNormal;
    return decision;
}

void DynamicKeyframeGate::notifyAcceptedNode(double stamp, KeyframeAction action)
{
    if(action == KeyframeAction::InsertEntryAnchor ||
       action == KeyframeAction::InsertExitAnchor)
    {
        last_anchor_stamp_ = stamp;
    }
}

} // namespace pgo
