#include "relative_odom_propagator.hpp"

#include <algorithm>
#include <cmath>

namespace pgo
{

namespace
{

RelativeOdomPropagator::Matrix9 sanitizeAndCapVbPrior(
    const RelativeOdomPropagator::Matrix9& raw_prior,
    const RelativeOdomPropagator::PriorCapConfig& cap,
    bool* fallback_triggered,
    bool* cap_clipped)
{
    if(fallback_triggered) *fallback_triggered = false;
    if(cap_clipped) *cap_clipped = false;

    Eigen::Matrix<double, 9, 1> max_var;
    const double v_cap = std::max(1e-6, cap.max_vel_sigma_mps * cap.max_vel_sigma_mps);
    const double bg_cap = std::max(1e-8, cap.max_bg_sigma_rps * cap.max_bg_sigma_rps);
    const double ba_cap = std::max(1e-6, cap.max_ba_sigma_mps2 * cap.max_ba_sigma_mps2);
    max_var.segment<3>(0).setConstant(v_cap);
    max_var.segment<3>(3).setConstant(bg_cap);
    max_var.segment<3>(6).setConstant(ba_cap);

    // N06: Never return zero covariance on non-finite input or eigendecomposition failure,
    // because zero covariance implies infinite certainty and causes catastrophic overconfidence.
    if(!raw_prior.allFinite())
    {
        if(fallback_triggered) *fallback_triggered = true;
        return max_var.asDiagonal();
    }

    RelativeOdomPropagator::Matrix9 sym = 0.5 * (raw_prior + raw_prior.transpose());
    Eigen::SelfAdjointEigenSolver<RelativeOdomPropagator::Matrix9> es(sym);
    if(es.info() != Eigen::Success || !es.eigenvalues().allFinite())
    {
        if(fallback_triggered) *fallback_triggered = true;
        return max_var.asDiagonal();
    }

    RelativeOdomPropagator::Matrix9 psd =
        es.eigenvectors() * es.eigenvalues().cwiseMax(0.0).asDiagonal() *
        es.eigenvectors().transpose();

    // Correlation-preserving congruence cap D * psd * D.
    Eigen::Matrix<double, 9, 1> scale = Eigen::Matrix<double, 9, 1>::Ones();
    bool clipped = false;
    for(int i = 0; i < 9; ++i)
    {
        if(psd(i, i) > max_var(i) && psd(i, i) > 0.0)
        {
            scale(i) = std::sqrt(max_var(i) / psd(i, i));
            clipped = true;
        }
    }
    if(cap_clipped) *cap_clipped = clipped;
    psd = (scale.asDiagonal() * psd * scale.asDiagonal()).eval();
    return (0.5 * (psd + psd.transpose())).eval();
}

} // namespace

void RelativeOdomPropagator::clear()
{
    initialized_ = false;
    anchor_stamp_ = 0.0;
    accumulated_dt_ = 0.0;
    imu_steps_ = 0;
    lidar_updates_ = 0;
    effective_start_pose_lidar_ = Eigen::Isometry3d::Identity();
    anchor_pose_lidar_ = Eigen::Isometry3d::Identity();
    anchor_R_wi_ = Eigen::Matrix3d::Identity();
    anchor_P_vb_.setZero();
    has_prefix_cov_ = false;
    prefix_cov_lidar_.setZero();
    prefix_summary_ = CorrelatedOdomSummary();
    sigma_15_.setZero();
    sigma_21_.setZero();
    M_vb_15_.setZero();
    Q_int_15_.setZero();
}

void RelativeOdomPropagator::resetAtKeyframe(double stamp,
                                             const Eigen::Isometry3d& anchor_pose_lidar,
                                             const Matrix9& P_vb_world)
{
    resetAtKeyframe(stamp, anchor_pose_lidar, P_vb_world, PriorCapConfig{});
}

void RelativeOdomPropagator::resetAtKeyframe(double stamp,
                                             const Eigen::Isometry3d& anchor_pose_lidar,
                                             const Matrix9& P_vb_world,
                                             const PriorCapConfig& cap)
{
    clear();
    if(!std::isfinite(stamp) || !isRotation(anchor_pose_lidar.linear()) ||
       !anchor_pose_lidar.translation().allFinite())
    {
        return;
    }

    initialized_ = true;
    anchor_stamp_ = stamp;
    effective_start_pose_lidar_ = anchor_pose_lidar;
    anchor_pose_lidar_ = anchor_pose_lidar;
    anchor_R_wi_ = anchor_pose_lidar.linear();
    sigma_15_.setZero();
    bool fallback_hit = false;
    bool cap_hit = false;
    const Matrix9 safe_vb = sanitizeAndCapVbPrior(P_vb_world, cap, &fallback_hit, &cap_hit);
    if(fallback_hit) ++prior_fallback_hits_;
    if(cap_hit) ++prior_cap_hits_;
    anchor_P_vb_ = safe_vb;
    sigma_15_.bottomRightCorner<9, 9>() = safe_vb;
    sigma_21_.setZero();
    sigma_21_.block<9, 9>(6, 6) = safe_vb;
    M_vb_15_.setZero();
    M_vb_15_.bottomRows<9>().setIdentity();
    Q_int_15_.setZero();
}

void RelativeOdomPropagator::resetAtKeyframeFull(double stamp,
                                                 const Eigen::Isometry3d& anchor_pose_lidar,
                                                 const Eigen::Matrix3d& R_wi_anchor,
                                                 const Matrix15& P_15_world)
{
    resetAtKeyframeFull(stamp, anchor_pose_lidar, R_wi_anchor, P_15_world, PriorCapConfig{});
}

void RelativeOdomPropagator::resetAtKeyframeFull(double stamp,
                                                 const Eigen::Isometry3d& anchor_pose_lidar,
                                                 const Eigen::Matrix3d& R_wi_anchor,
                                                 const Matrix15& P_15_world,
                                                 const PriorCapConfig& cap)
{
    clear();
    if(!std::isfinite(stamp) || !isRotation(anchor_pose_lidar.linear()) ||
       !anchor_pose_lidar.translation().allFinite() || !isRotation(R_wi_anchor))
    {
        return;
    }

    initialized_ = true;
    anchor_stamp_ = stamp;
    effective_start_pose_lidar_ = anchor_pose_lidar;
    anchor_pose_lidar_ = anchor_pose_lidar;
    anchor_R_wi_ = R_wi_anchor;

    bool fallback_hit = false;
    bool cap_hit = false;
    const Matrix9 safe_vb =
        sanitizeAndCapVbPrior(P_15_world.bottomRightCorner<9, 9>(), cap, &fallback_hit, &cap_hit);
    if(fallback_hit) ++prior_fallback_hits_;
    if(cap_hit) ++prior_cap_hits_;
    anchor_P_vb_ = safe_vb;

    sigma_15_.setZero();
    sigma_15_.bottomRightCorner<9, 9>() = safe_vb;
    M_vb_15_.setZero();
    M_vb_15_.bottomRows<9>().setIdentity();
    Q_int_15_.setZero();

    // 21-DoF stochastic clone: delta_xi_a == delta_xi_k (preserves P_{pose, vb} cross-correlations).
    sigma_21_.setZero();
    if(P_15_world.allFinite() && !fallback_hit)
    {
        Matrix15 sym = 0.5 * (P_15_world + P_15_world.transpose());
        Eigen::SelfAdjointEigenSolver<Matrix15> es(sym);
        if(es.info() == Eigen::Success && es.eigenvalues().allFinite())
        {
            Matrix15 psd = es.eigenvectors() * es.eigenvalues().cwiseMax(0.0).asDiagonal() *
                           es.eigenvectors().transpose();
            // Correlation-preserving congruence cap on [v(6..8), bg(9..11), ba(12..14)].
            Eigen::Matrix<double, 15, 1> scale = Eigen::Matrix<double, 15, 1>::Ones();
            const double caps[9] = {
                std::max(1e-6, cap.max_vel_sigma_mps * cap.max_vel_sigma_mps),
                std::max(1e-6, cap.max_vel_sigma_mps * cap.max_vel_sigma_mps),
                std::max(1e-6, cap.max_vel_sigma_mps * cap.max_vel_sigma_mps),
                std::max(1e-8, cap.max_bg_sigma_rps * cap.max_bg_sigma_rps),
                std::max(1e-8, cap.max_bg_sigma_rps * cap.max_bg_sigma_rps),
                std::max(1e-8, cap.max_bg_sigma_rps * cap.max_bg_sigma_rps),
                std::max(1e-6, cap.max_ba_sigma_mps2 * cap.max_ba_sigma_mps2),
                std::max(1e-6, cap.max_ba_sigma_mps2 * cap.max_ba_sigma_mps2),
                std::max(1e-6, cap.max_ba_sigma_mps2 * cap.max_ba_sigma_mps2),
            };
            for(int i = 0; i < 9; ++i)
            {
                const double d = psd(6 + i, 6 + i);
                if(d > caps[i] && d > 0.0)
                    scale(6 + i) = std::sqrt(caps[i] / d);
            }
            psd = (scale.asDiagonal() * psd * scale.asDiagonal()).eval();
            psd = (0.5 * (psd + psd.transpose())).eval();

            sigma_21_.topLeftCorner<15, 15>() = psd;
            sigma_21_.block<15, 6>(0, 15) = psd.leftCols<6>();
            sigma_21_.block<6, 15>(15, 0) = psd.topRows<6>();
            sigma_21_.block<6, 6>(15, 15) = psd.topLeftCorner<6, 6>();
            return;
        }
    }
    sigma_21_.block<9, 9>(6, 6) = safe_vb;
}

void RelativeOdomPropagator::propagateImuStep(double dt,
                                              const Eigen::Matrix3d& R_wi,
                                              const Eigen::Vector3d& acc_imu_minus_ba,
                                              const Eigen::Vector3d& cov_gyr,
                                              const Eigen::Vector3d& cov_acc,
                                              const Eigen::Vector3d& cov_bg,
                                              const Eigen::Vector3d& cov_ba)
{
    if(!initialized_ || !std::isfinite(dt) || dt <= 0.0 || dt > 1.0 ||
       !isRotation(R_wi) || !acc_imu_minus_ba.allFinite() ||
       !cov_gyr.allFinite() || !cov_acc.allFinite() ||
       !cov_bg.allFinite() || !cov_ba.allFinite())
    {
        return;
    }

    const Eigen::Vector3d a_w = R_wi * acc_imu_minus_ba;
    const Eigen::Matrix3d a_w_skew = skew(a_w);
    const double half_dt2 = 0.5 * dt * dt;

    Matrix15 F = Matrix15::Identity();
    // dp_rel_W(k+1) = dp_rel_W(k) + dv_W * dt - 0.5 * [a_w]_x dtheta_rel_W * dt^2 - 0.5 * R_wi dba * dt^2
    F.block<3, 3>(0, 3) = -a_w_skew * half_dt2;
    F.block<3, 3>(0, 6) = Eigen::Matrix3d::Identity() * dt;
    F.block<3, 3>(0, 12) = -R_wi * half_dt2;
    // dtheta_rel_W(k+1) = dtheta_rel_W(k) - R_wi * dbg * dt
    F.block<3, 3>(3, 9) = -R_wi * dt;
    // dv_W(k+1) = dv_W(k) - [a_w]_x * dtheta_rel_W * dt - R_wi * dba * dt
    F.block<3, 3>(6, 3) = -a_w_skew * dt;
    F.block<3, 3>(6, 12) = -R_wi * dt;

    // Matches esekfom::predict discrete noise scaling: (dt * f_w) * Q * (dt * f_w)^T,
    // with Q = diag(ng, na, nbg, nba).
    Eigen::Matrix<double, 15, 12> G = Eigen::Matrix<double, 15, 12>::Zero();
    G.block<3, 3>(0, 3) = -R_wi * half_dt2;
    G.block<3, 3>(3, 0) = -R_wi * dt;
    G.block<3, 3>(6, 3) = -R_wi * dt;
    G.block<3, 3>(9, 6) = Eigen::Matrix3d::Identity() * dt;
    G.block<3, 3>(12, 9) = Eigen::Matrix3d::Identity() * dt;

    Eigen::Matrix<double, 12, 1> q_diag;
    q_diag.segment<3>(0) = cov_gyr.cwiseMax(0.0);
    q_diag.segment<3>(3) = cov_acc.cwiseMax(0.0);
    q_diag.segment<3>(6) = cov_bg.cwiseMax(0.0);
    q_diag.segment<3>(9) = cov_ba.cwiseMax(0.0);

    const Matrix15 Q_imu = G * q_diag.asDiagonal() * G.transpose();
    Matrix15 next = F * sigma_15_ * F.transpose() + Q_imu;
    next = (0.5 * (next + next.transpose())).eval();
    if(next.allFinite())
    {
        sigma_15_ = next;
        // M1.5 strictly PSD segment-internal recursion: M_vb = F*M_vb, Q_int = F*Q_int*F^T + Q_imu.
        M_vb_15_ = (F * M_vb_15_).eval();
        Matrix15 q_next = F * Q_int_15_ * F.transpose() + Q_imu;
        Q_int_15_ = (0.5 * (q_next + q_next.transpose())).eval();
        // M1.5 21-DoF stochastic cloning evolution: F_21 = blkdiag(F_15, I_6).
        Matrix21 next21 = sigma_21_;
        next21.topLeftCorner<15, 15>() = F * sigma_21_.topLeftCorner<15, 15>() * F.transpose() + Q_imu;
        next21.block<15, 6>(0, 15) = F * sigma_21_.block<15, 6>(0, 15);
        next21.block<6, 15>(15, 0) = next21.block<15, 6>(0, 15).transpose();
        next21 = (0.5 * (next21 + next21.transpose())).eval();
        if(next21.allFinite())
        {
            sigma_21_ = next21;
        }
        accumulated_dt_ += dt;
        ++imu_steps_;
    }
}

RelativeOdomPropagator::SphericalPatchIndex RelativeOdomPropagator::sphericalPatchIndex(
    double x,
    double y,
    double z,
    int azimuth_bins,
    int elevation_bins,
    double range_base_m) noexcept
{
    const int az_n = std::clamp(azimuth_bins, 4, 180);
    const int el_n = std::clamp(elevation_bins, 2, 90);

    const double rho = std::sqrt(x * x + y * y + z * z);
    const double phi = std::atan2(y, x); // [-pi, pi]
    const double az_norm = (phi + M_PI) / (2.0 * M_PI);
    const int az_idx = std::clamp(static_cast<int>(std::floor(az_norm * az_n)), 0, az_n - 1);

    const double sin_el = (rho > 1e-6) ? std::clamp(z / rho, -1.0, 1.0) : 0.0;
    const double theta = std::asin(sin_el); // [-pi/2, pi/2]
    const double el_norm = (theta + 0.5 * M_PI) / M_PI;
    const int el_idx = std::clamp(static_cast<int>(std::floor(el_norm * el_n)), 0, el_n - 1);

    int r_idx = 0;
    if(range_base_m > 0.0)
    {
        const double r0 = std::max(0.25, range_base_m);
        if(rho > r0)
        {
            r_idx = std::clamp(static_cast<int>(std::floor(std::log2(rho / r0))) + 1, 0, 15);
        }
    }

    return SphericalPatchIndex{az_idx, el_idx, r_idx};
}

std::uint32_t RelativeOdomPropagator::encodeSphericalPatchKey(
    const SphericalPatchIndex& idx) noexcept
{
    const std::uint32_t r = static_cast<std::uint32_t>(std::clamp(idx.r, 0, 255));
    const std::uint32_t el = static_cast<std::uint32_t>(std::clamp(idx.el, 0, 255));
    const std::uint32_t az = static_cast<std::uint32_t>(std::clamp(idx.az, 0, 255));
    return (r << 16) | (el << 8) | az;
}

RelativeOdomPropagator::SphericalPatchIndex RelativeOdomPropagator::decodeSphericalPatchKey(
    std::uint32_t key) noexcept
{
    return SphericalPatchIndex{
        static_cast<int>(key & 0xFFu),
        static_cast<int>((key >> 8) & 0xFFu),
        static_cast<int>((key >> 16) & 0xFFu)};
}

int RelativeOdomPropagator::sphericalPatchBitIndex(double x,
                                                   double y,
                                                   double z,
                                                   int azimuth_bins,
                                                   int elevation_bins) noexcept
{
    const int az_n = std::clamp(azimuth_bins, 4, 180);
    const int el_n = std::clamp(elevation_bins, 2, 90);
    const SphericalPatchIndex idx = sphericalPatchIndex(x, y, z, az_n, el_n, 0.0);
    return idx.el * az_n + idx.az;
}

std::uint32_t RelativeOdomPropagator::sphericalPatchKey(double x,
                                                        double y,
                                                        double z,
                                                        int azimuth_bins,
                                                        int elevation_bins,
                                                        double range_base_m) noexcept
{
    return encodeSphericalPatchKey(
        sphericalPatchIndex(x, y, z, azimuth_bins, elevation_bins, range_base_m));
}

int RelativeOdomPropagator::countSphericalPatches(const std::vector<Eigen::Vector3d>& points_body,
                                                  int azimuth_bins,
                                                  int elevation_bins,
                                                  double range_base_m)
{
    if(points_body.empty())
    {
        return 0;
    }
    std::vector<std::uint32_t> keys;
    keys.reserve(points_body.size());
    for(const auto& p : points_body)
    {
        if(!p.allFinite())
        {
            continue;
        }
        keys.push_back(sphericalPatchKey(
            p.x(), p.y(), p.z(), azimuth_bins, elevation_bins, range_base_m));
    }
    if(keys.empty())
    {
        return 0;
    }
    std::sort(keys.begin(), keys.end());
    const auto unique_end = std::unique(keys.begin(), keys.end());
    return static_cast<int>(unique_end - keys.begin());
}

Matrix6 RelativeOdomPropagator::computeEmpiricalBayesFisherWorld(
    const Matrix6& G_pose_world_pos_imu_rot,
    const Eigen::Matrix3d& R_wi,
    int matched_points,
    int occupied_patches,
    double weighted_residual_sq_sum,
    double weight_sq_sum,
    double min_point_rms_m)
{
    if(matched_points <= 0 || !G_pose_world_pos_imu_rot.allFinite() ||
       !isRotation(R_wi) || !std::isfinite(weighted_residual_sq_sum) ||
       weighted_residual_sq_sum < 0.0)
    {
        return Matrix6::Zero();
    }

    const double m = static_cast<double>(matched_points);
    const double patches = static_cast<double>(
        std::max(1, std::min(matched_points, occupied_patches)));
    const double w2_sum =
        (std::isfinite(weight_sq_sum) && weight_sq_sum > 1e-12) ? weight_sq_sum : m;

    const double min_var = std::max(1e-6, min_point_rms_m * min_point_rms_m);
    const double empirical_mse = std::max(min_var, weighted_residual_sq_sum / w2_sum);
    const double spatial_corr_factor = std::max(1.0, m / patches);
    const double sigma_eff_sq = spatial_corr_factor * empirical_mse;

    // Map hShareModel coordinates [dp_W, dtheta_I] to world-anchored [dp_W, dtheta_W].
    Matrix6 M_w_to_h = Matrix6::Zero();
    M_w_to_h.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity();
    M_w_to_h.bottomRightCorner<3, 3>() = R_wi.transpose();

    const Matrix6 G_sym =
        0.5 * (G_pose_world_pos_imu_rot + G_pose_world_pos_imu_rot.transpose());
    const Matrix6 G_world_unit =
        (m / w2_sum) * (M_w_to_h.transpose() * G_sym * M_w_to_h);
    Matrix6 I_world = G_world_unit / std::max(1e-9, sigma_eff_sq);
    I_world = (0.5 * (I_world + I_world.transpose())).eval();
    return I_world.allFinite() ? I_world : Matrix6::Zero();
}

void RelativeOdomPropagator::updateLidarFisher(const Matrix6& I_lidar_world)
{
    if(!initialized_ || !I_lidar_world.allFinite())
    {
        return;
    }

    const Matrix6 I_sym = 0.5 * (I_lidar_world + I_lidar_world.transpose());
    Eigen::SelfAdjointEigenSolver<Matrix6> es(I_sym);
    if(es.info() != Eigen::Success || !es.eigenvalues().allFinite() ||
       !es.eigenvectors().allFinite())
    {
        return;
    }

    int active_modes[6];
    int d = 0;
    for(int r = 0; r < 6; ++r)
    {
        if(es.eigenvalues()(r) > 1e-9)
        {
            active_modes[d++] = r;
        }
    }
    if(d == 0)
    {
        return;
    }

    Eigen::Matrix<double, Eigen::Dynamic, 15> H =
        Eigen::Matrix<double, Eigen::Dynamic, 15>::Zero(d, 15);
    Eigen::MatrixXd R_meas = Eigen::MatrixXd::Zero(d, d);
    for(int j = 0; j < d; ++j)
    {
        const int r = active_modes[j];
        H.block<1, 6>(j, 0) = es.eigenvectors().col(r).transpose();
        R_meas(j, j) = 1.0 / es.eigenvalues()(r);
    }

    Eigen::MatrixXd S = H * sigma_15_ * H.transpose() + R_meas;
    S = (0.5 * (S + S.transpose())).eval();
    Eigen::LDLT<Eigen::MatrixXd> ldlt(S);
    if(ldlt.info() != Eigen::Success)
    {
        return;
    }

    // K = Sigma^- * H^T * S^{-1}
    const Eigen::Matrix<double, 15, Eigen::Dynamic> PHt = sigma_15_ * H.transpose();
    const Eigen::Matrix<double, 15, Eigen::Dynamic> K =
        ldlt.solve(PHt.transpose()).transpose();
    if(!K.allFinite())
    {
        return;
    }

    const Matrix15 I_KH = Matrix15::Identity() - K * H;
    const Matrix15 KRK = K * R_meas * K.transpose();
    Matrix15 post = I_KH * sigma_15_ * I_KH.transpose() + KRK;
    post = (0.5 * (post + post.transpose())).eval();
    if(post.allFinite())
    {
        sigma_15_ = post;
        // Exact closed-form segment-internal update using identical K and I-KH (strictly PSD!).
        M_vb_15_ = (I_KH * M_vb_15_).eval();
        Matrix15 q_post = I_KH * Q_int_15_ * I_KH.transpose() + KRK;
        Q_int_15_ = (0.5 * (q_post + q_post.transpose())).eval();

        // Update 21-DoF cloned covariance consistently with H_21 = [H, 0_{d x 6}].
        Eigen::Matrix<double, Eigen::Dynamic, 21> H21 =
            Eigen::Matrix<double, Eigen::Dynamic, 21>::Zero(d, 21);
        H21.leftCols<15>() = H;
        Eigen::MatrixXd S21 = H21 * sigma_21_ * H21.transpose() + R_meas;
        S21 = (0.5 * (S21 + S21.transpose())).eval();
        Eigen::LDLT<Eigen::MatrixXd> ldlt21(S21);
        if(ldlt21.info() == Eigen::Success)
        {
            const Eigen::Matrix<double, 21, Eigen::Dynamic> P21Ht = sigma_21_ * H21.transpose();
            const Eigen::Matrix<double, 21, Eigen::Dynamic> K21 =
                ldlt21.solve(P21Ht.transpose()).transpose();
            if(K21.allFinite())
            {
                const Matrix21 I_KH21 = Matrix21::Identity() - K21 * H21;
                Matrix21 post21 = I_KH21 * sigma_21_ * I_KH21.transpose() +
                                  K21 * R_meas * K21.transpose();
                post21 = (0.5 * (post21 + post21.transpose())).eval();
                if(post21.allFinite())
                {
                    sigma_21_ = post21;
                }
            }
        }
        ++lidar_updates_;
    }
}

void RelativeOdomPropagator::prependDroppedInterval(
    const Matrix6& older_cov_lidar,
    const Eigen::Isometry3d& older_start_pose_lidar,
    const Eigen::Isometry3d& older_end_pose_lidar)
{
    if(!initialized_ || !older_cov_lidar.allFinite() ||
       !isRotation(older_start_pose_lidar.linear()) ||
       !older_start_pose_lidar.translation().allFinite() ||
       !isRotation(older_end_pose_lidar.linear()) ||
       !older_end_pose_lidar.translation().allFinite())
    {
        return;
    }

    // Transport older_cov_lidar (at older_end_pose_lidar) to anchor_pose_lidar_.
    const Eigen::Isometry3d delta_older_to_anchor =
        older_end_pose_lidar.inverse() * anchor_pose_lidar_;
    const Matrix6 Ad_inv = se3AdjointRight(delta_older_to_anchor.inverse());
    const Matrix6 older_at_anchor =
        Ad_inv * (0.5 * (older_cov_lidar + older_cov_lidar.transpose())) * Ad_inv.transpose();

    if(has_prefix_cov_)
    {
        prefix_cov_lidar_ =
            (0.5 * ((older_at_anchor + prefix_cov_lidar_) +
                    (older_at_anchor + prefix_cov_lidar_).transpose())).eval();
    }
    else
    {
        prefix_cov_lidar_ = (0.5 * (older_at_anchor + older_at_anchor.transpose())).eval();
        has_prefix_cov_ = true;
    }
    effective_start_pose_lidar_ = older_start_pose_lidar;
}

void RelativeOdomPropagator::prependDroppedIntervalCorrelated(
    const CorrelatedOdomSummary& older_summary)
{
    if(!initialized_ || !older_summary.valid)
    {
        return;
    }
    if(prefix_summary_.valid)
    {
        const Eigen::Isometry3d delta_older_to_prefix_end =
            older_summary.end_pose_lidar.inverse() * prefix_summary_.end_pose_lidar;
        prefix_summary_ = composeCorrelatedSummaries(
            delta_older_to_prefix_end, older_summary, prefix_summary_);
    }
    else
    {
        prefix_summary_ = older_summary;
    }
    prependDroppedInterval(
        older_summary.cov_lidar,
        older_summary.start_pose_lidar,
        older_summary.end_pose_lidar);
}

bool RelativeOdomPropagator::terminalCorrelatedSummary(
    const Eigen::Matrix3d& R_wi_end,
    const Eigen::Isometry3d& imu_T_lidar,
    const Eigen::Isometry3d& current_pose_lidar,
    CorrelatedOdomSummary& out_summary) const
{
    out_summary = CorrelatedOdomSummary();
    if(!initialized_ || !isRotation(R_wi_end) ||
       !isRotation(imu_T_lidar.linear()) || !imu_T_lidar.translation().allFinite() ||
       !isRotation(current_pose_lidar.linear()) ||
       !current_pose_lidar.translation().allFinite())
    {
        return false;
    }

    Matrix6 world_to_imu = Matrix6::Zero();
    world_to_imu.topLeftCorner<3, 3>() = R_wi_end.transpose();
    world_to_imu.bottomRightCorner<3, 3>() = R_wi_end.transpose();
    const Matrix6 J_end = imuToLidarJacobian(imu_T_lidar) * world_to_imu;

    // Build segment-local summary from strictly PSD recursion (zero prior double-counting).
    CorrelatedOdomSummary seg;
    seg.valid = true;
    seg.start_pose_lidar = anchor_pose_lidar_;
    seg.end_pose_lidar = current_pose_lidar;
    seg.J_xi_vb = J_end * M_vb_15_.topRows<6>();
    seg.Phi_vb = M_vb_15_.bottomRows<9>();

    Matrix15 T_end = Matrix15::Identity();
    T_end.topLeftCorner<6, 6>() = J_end;
    seg.Q_int_lidar_15 = T_end * Q_int_15_ * T_end.transpose();
    seg.Q_int_lidar_15 = (0.5 * (seg.Q_int_lidar_15 + seg.Q_int_lidar_15.transpose())).eval();
    seg.P_vb_anchor = anchor_P_vb_;
    seg.cov_lidar = seg.J_xi_vb * seg.P_vb_anchor * seg.J_xi_vb.transpose() +
                    seg.Q_int_lidar_15.topLeftCorner<6, 6>();
    seg.cov_lidar = (0.5 * (seg.cov_lidar + seg.cov_lidar.transpose())).eval();

    if(!seg.cov_lidar.allFinite() || !seg.Q_int_lidar_15.allFinite() ||
       !seg.J_xi_vb.allFinite() || !seg.Phi_vb.allFinite())
    {
        return false;
    }

    if(prefix_summary_.valid)
    {
        const Eigen::Isometry3d delta_anchor_to_curr =
            anchor_pose_lidar_.inverse() * current_pose_lidar;
        const CorrelatedOdomSummary composed =
            composeCorrelatedSummaries(delta_anchor_to_curr, prefix_summary_, seg);
        if(composed.valid)
        {
            out_summary = composed;
            return true;
        }
    }
    out_summary = seg;
    return true;
}

bool RelativeOdomPropagator::terminalLidarRightCovariance(
    const Eigen::Matrix3d& R_wi_end,
    const Eigen::Isometry3d& imu_T_lidar,
    const Eigen::Isometry3d& current_pose_lidar,
    Matrix6& out_cov_lidar) const
{
    if(!initialized_ || !isRotation(R_wi_end) ||
       !isRotation(imu_T_lidar.linear()) || !imu_T_lidar.translation().allFinite() ||
       !isRotation(current_pose_lidar.linear()) ||
       !current_pose_lidar.translation().allFinite())
    {
        return false;
    }

    // M1.5: prefer strictly PSD correlated summary when prefix is correlated.
    if(prefix_summary_.valid)
    {
        CorrelatedOdomSummary summary;
        if(terminalCorrelatedSummary(R_wi_end, imu_T_lidar, current_pose_lidar, summary))
        {
            out_cov_lidar = summary.cov_lidar;
            return true;
        }
    }

    Matrix6 world_to_imu = Matrix6::Zero();
    world_to_imu.topLeftCorner<3, 3>() = R_wi_end.transpose();
    world_to_imu.bottomRightCorner<3, 3>() = R_wi_end.transpose();
    const Matrix6 J_end = imuToLidarJacobian(imu_T_lidar) * world_to_imu;

    Matrix6 cov_lidar = J_end * sigma_15_.topLeftCorner<6, 6>() * J_end.transpose();
    if(use_stochastic_cloning_ && !has_prefix_cov_)
    {
        // Use 21-DoF cloned anchor-current pose block when available (captures P_{pose, vb}!).
        Matrix6 world_to_imu_a = Matrix6::Zero();
        world_to_imu_a.topLeftCorner<3, 3>() = anchor_R_wi_.transpose();
        world_to_imu_a.bottomRightCorner<3, 3>() = anchor_R_wi_.transpose();
        const Matrix6 J_anchor = imuToLidarJacobian(imu_T_lidar) * world_to_imu_a;
        const Eigen::Isometry3d T_ak = anchor_pose_lidar_.inverse() * current_pose_lidar;
        const Matrix6 Ad_ak_inv = se3AdjointRight(T_ak.inverse());

        Eigen::Matrix<double, 6, 12> J_pair;
        J_pair.leftCols<6>() = J_end;
        J_pair.rightCols<6>() = -Ad_ak_inv * J_anchor;

        Eigen::Matrix<double, 12, 12> P_pair;
        P_pair.topLeftCorner<6, 6>() = sigma_21_.topLeftCorner<6, 6>();
        P_pair.topRightCorner<6, 6>() = sigma_21_.block<6, 6>(0, 15);
        P_pair.bottomLeftCorner<6, 6>() = sigma_21_.block<6, 6>(15, 0);
        P_pair.bottomRightCorner<6, 6>() = sigma_21_.block<6, 6>(15, 15);

        const Matrix6 cov_cloned = J_pair * P_pair * J_pair.transpose();
        if(cov_cloned.allFinite())
        {
            cov_lidar = cov_cloned;
        }
    }
    if(has_prefix_cov_)
    {
        const Eigen::Isometry3d delta_anchor_to_curr =
            anchor_pose_lidar_.inverse() * current_pose_lidar;
        const Matrix6 Ad_inv = se3AdjointRight(delta_anchor_to_curr.inverse());
        cov_lidar = Ad_inv * prefix_cov_lidar_ * Ad_inv.transpose() + cov_lidar;
    }
    cov_lidar = (0.5 * (cov_lidar + cov_lidar.transpose())).eval();
    if(!cov_lidar.allFinite())
    {
        return false;
    }
    out_cov_lidar = cov_lidar;
    return true;
}

} // namespace pgo
