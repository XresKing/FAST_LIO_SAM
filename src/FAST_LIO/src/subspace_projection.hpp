#ifndef FAST_LIO_SUBSPACE_PROJECTION_HPP
#define FAST_LIO_SUBSPACE_PROJECTION_HPP

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>

namespace degen
{
inline Eigen::Matrix3d buildSoftProjector3(const Eigen::Vector3d& eigenvalues,
                                           const Eigen::Matrix3d& eigenvectors,
                                           double alpha,
                                           double deadband)
{
    const double safe_alpha = std::max(alpha, 1e-12);
    const double safe_deadband = std::max(deadband, 0.0);
    Eigen::Vector3d weights = Eigen::Vector3d::Zero();
    for(int k = 0; k < 3; ++k)
    {
        const double lam = eigenvalues(k);
        if(std::isfinite(lam) && lam >= safe_deadband)
        {
            weights(k) = lam / (lam + safe_alpha);
        }
    }
    Eigen::Matrix3d proj = eigenvectors * weights.asDiagonal() * eigenvectors.transpose();
    return 0.5 * (proj + proj.transpose());
}

inline Eigen::Matrix<double, 6, 6> buildPoseSoftProjector(const Eigen::Vector3d& lambda_t,
                                                          const Eigen::Matrix3d& V_t_imu,
                                                          const Eigen::Vector3d& lambda_r,
                                                          const Eigen::Matrix3d& V_r_imu,
                                                          const Eigen::Matrix3d& R_wi,
                                                          double alpha,
                                                          double deadband_t,
                                                          double deadband_r)
{
    const Eigen::Matrix3d P_u_t = buildSoftProjector3(lambda_t, V_t_imu, alpha, deadband_t);
    const Eigen::Matrix3d P_u_r = buildSoftProjector3(lambda_r, V_r_imu, alpha, deadband_r);

    Eigen::Matrix<double, 6, 6> P_u = Eigen::Matrix<double, 6, 6>::Zero();
    P_u.topLeftCorner<3, 3>() = R_wi * P_u_t * R_wi.transpose();
    P_u.bottomRightCorner<3, 3>() = P_u_r;
    return 0.5 * (P_u + P_u.transpose());
}

/**
 * @brief Build an in-loop orthogonal SE(3) Jacobian projector gated by Schur-marginal
 *        information gain ratio mu along translation and rotation eigenbases.
 *
 * Modifies h_x *before* IESKF Kalman gain and covariance inverse are solved, preserving
 * exact joint Bayes consistency across pose, velocity, bias, and gravity states while
 * attenuating LiDAR updates along degenerate subspaces (mu < mu_thresh).
 */
inline bool buildMuPoseProjector(const Eigen::Matrix<double, 6, 6>& G_pose,
                                 const Eigen::Matrix3d& R_wi,
                                 const Eigen::Matrix<double, 6, 6>& P_pose_prior,
                                 double lidar_point_cov,
                                 double mu_thresh,
                                 double min_weight,
                                 Eigen::Matrix<double, 6, 6>& P_mu_out,
                                 double* min_mu_dir_out = nullptr)
{
    P_mu_out.setIdentity();
    if(mu_thresh <= 0.0 || !std::isfinite(lidar_point_cov) || lidar_point_cov <= 0.0 ||
       !G_pose.allFinite() || !R_wi.allFinite() || !P_pose_prior.allFinite())
    {
        return false;
    }

    const double eps = 1e-9;
    Eigen::Matrix<double, 6, 6> T_mat = Eigen::Matrix<double, 6, 6>::Zero();
    T_mat.topLeftCorner<3, 3>() = R_wi;
    T_mat.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity();

    Eigen::Matrix<double, 6, 6> A_meas = (T_mat.transpose() * G_pose * T_mat) / lidar_point_cov;
    A_meas = 0.5 * (A_meas + A_meas.transpose());
    if(!A_meas.allFinite())
        return false;

    Eigen::Matrix3d A_tt = 0.5 * (A_meas.topLeftCorner<3, 3>() + A_meas.topLeftCorner<3, 3>().transpose());
    Eigen::Matrix3d A_rr = 0.5 * (A_meas.bottomRightCorner<3, 3>() + A_meas.bottomRightCorner<3, 3>().transpose());

    Eigen::Matrix3d P_body_t = R_wi.transpose() * P_pose_prior.topLeftCorner<3, 3>() * R_wi;
    P_body_t = 0.5 * (P_body_t + P_body_t.transpose()) + eps * Eigen::Matrix3d::Identity();
    Eigen::Matrix3d P_body_r = 0.5 * (P_pose_prior.bottomRightCorner<3, 3>() + P_pose_prior.bottomRightCorner<3, 3>().transpose())
        + eps * Eigen::Matrix3d::Identity();

    const Eigen::Matrix3d I_prior_t = P_body_t.ldlt().solve(Eigen::Matrix3d::Identity());
    const Eigen::Matrix3d I_prior_r = P_body_r.ldlt().solve(Eigen::Matrix3d::Identity());
    if(!I_prior_t.allFinite() || !I_prior_r.allFinite())
        return false;

    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es_t(A_tt);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es_r(A_rr);
    if(es_t.info() != Eigen::Success || es_r.info() != Eigen::Success ||
       !es_t.eigenvectors().allFinite() || !es_r.eigenvectors().allFinite())
    {
        return false;
    }

    const double safe_min_w = std::clamp(min_weight, 0.0, 1.0);
    Eigen::Vector3d w_t = Eigen::Vector3d::Ones();
    Eigen::Vector3d w_r = Eigen::Vector3d::Ones();
    double min_mu = std::numeric_limits<double>::infinity();
    bool need_project = false;

    for(int j = 0; j < 3; ++j)
    {
        const Eigen::Vector3d ut = es_t.eigenvectors().col(j);
        const double info_t = std::max(0.0, ut.dot(A_tt * ut));
        const double prior_t = std::max(ut.dot(I_prior_t * ut), 1e-12);
        const double mu_t = info_t / prior_t;
        min_mu = std::min(min_mu, mu_t);
        if(mu_t < mu_thresh)
        {
            w_t(j) = std::clamp(std::sqrt(mu_t / mu_thresh), safe_min_w, 1.0);
            need_project = true;
        }

        const Eigen::Vector3d ur = es_r.eigenvectors().col(j);
        const double info_r = std::max(0.0, ur.dot(A_rr * ur));
        const double prior_r = std::max(ur.dot(I_prior_r * ur), 1e-12);
        const double mu_r = info_r / prior_r;
        min_mu = std::min(min_mu, mu_r);
        if(mu_r < mu_thresh)
        {
            w_r(j) = std::clamp(std::sqrt(mu_r / mu_thresh), safe_min_w, 1.0);
            need_project = true;
        }
    }
    if(min_mu_dir_out != nullptr)
        *min_mu_dir_out = min_mu;
    if(!need_project)
        return false;

    Eigen::Matrix3d P_u_t = es_t.eigenvectors() * w_t.asDiagonal() * es_t.eigenvectors().transpose();
    P_u_t = 0.5 * (P_u_t + P_u_t.transpose());
    Eigen::Matrix3d P_u_r = es_r.eigenvectors() * w_r.asDiagonal() * es_r.eigenvectors().transpose();
    P_u_r = 0.5 * (P_u_r + P_u_r.transpose());

    P_mu_out.setZero();
    P_mu_out.topLeftCorner<3, 3>() = 0.5 * (R_wi * P_u_t * R_wi.transpose() + (R_wi * P_u_t * R_wi.transpose()).transpose());
    P_mu_out.bottomRightCorner<3, 3>() = P_u_r;
    return P_mu_out.allFinite();
}

struct MuDecoupleParams
{
    double mu_pose_thresh = 0.0;
    double mu_vel_thresh = 0.0;
    double mu_bias_thresh = 1.0;
    bool decouple_gravity = false;
    bool mix_prior_cov = false;
};

struct MuDecoupleReport
{
    bool applied = false;
    bool pose_blocked = false;
    bool vel_blocked = false;
    bool bias_blocked = false;
    bool grav_blocked = false;
    double min_mu = 0.0;
};

inline Eigen::Matrix3d buildMuBlockTensor3(
    const Eigen::Matrix<double, 6, 1>& mu,
    const Eigen::Matrix<double, 6, 6>& V_mu,
    double L_char,
    double mu_thresh,
    bool rotation_block)
{
    if(mu_thresh <= 0.0)
        return Eigen::Matrix3d::Zero();
    const double safe_thresh = mu_thresh;
    const double L = std::max(L_char, 1.0);
    Eigen::Matrix3d block = Eigen::Matrix3d::Zero();
    bool any = false;
    for(int k = 0; k < 6; ++k)
    {
        const double m = std::max(0.0, mu(k));
        if(m >= safe_thresh)
            continue;
        const double w = 1.0 - (m / safe_thresh);
        const Eigen::Vector3d ut = V_mu.block<3, 1>(0, k);
        const Eigen::Vector3d ur = V_mu.block<3, 1>(3, k);
        const double nt2 = ut.squaredNorm();
        const double nr2 = (L * ur).squaredNorm();
        const double denom = nt2 + nr2;
        if(denom <= 1e-18)
            continue;
        const double share = rotation_block ? (nr2 / denom) : (nt2 / denom);
        if(share <= 0.08)
            continue;
        const double eff_w = w * std::min(1.0, share / 0.5);
        const Eigen::Vector3d vec = rotation_block ? ur : ut;
        const double vnorm = vec.norm();
        if(vnorm <= 1e-9)
            continue;
        const Eigen::Vector3d d = vec / vnorm;
        block.noalias() += eff_w * (d * d.transpose());
        any = true;
    }
    if(!any)
        return Eigen::Matrix3d::Zero();
    block = 0.5 * (block + block.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(block);
    if(es.info() != Eigen::Success || !es.eigenvalues().allFinite() || !es.eigenvectors().allFinite())
        return Eigen::Matrix3d::Zero();
    const Eigen::Vector3d ev = es.eigenvalues().cwiseMax(0.0).cwiseMin(1.0);
    Eigen::Matrix3d clamped = es.eigenvectors() * ev.asDiagonal() * es.eigenvectors().transpose();
    return 0.5 * (clamped + clamped.transpose());
}

template <typename StateT, typename CovT>
inline MuDecoupleReport applyMuNullspaceDecoupling(
    const StateT& x_prior,
    const CovT& P_prior,
    const Eigen::Matrix<double, 6, 1>& mu,
    const Eigen::Matrix<double, 6, 6>& V_mu,
    double L_char,
    const MuDecoupleParams& params,
    StateT& x_post,
    CovT& P_post)
{
    MuDecoupleReport report;
    if(!mu.allFinite() || !V_mu.allFinite() || !std::isfinite(L_char) || L_char <= 0.0)
        return report;

    report.min_mu = std::max(0.0, mu.minCoeff());
    const double max_thresh = std::max({params.mu_pose_thresh, params.mu_vel_thresh, params.mu_bias_thresh});
    if(report.min_mu >= max_thresh)
        return report;

    const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d R_wi = x_prior.rot.toRotationMatrix();

    const Eigen::Matrix3d block_t_bias = buildMuBlockTensor3(mu, V_mu, L_char, params.mu_bias_thresh, false);
    const Eigen::Matrix3d block_r_bias = buildMuBlockTensor3(mu, V_mu, L_char, params.mu_bias_thresh, true);
    const Eigen::Matrix3d block_t_vel = buildMuBlockTensor3(mu, V_mu, L_char, params.mu_vel_thresh, false);
    const Eigen::Matrix3d block_t_pose = buildMuBlockTensor3(mu, V_mu, L_char, params.mu_pose_thresh, false);
    const Eigen::Matrix3d block_r_pose = buildMuBlockTensor3(mu, V_mu, L_char, params.mu_pose_thresh, true);

    const Eigen::Matrix3d block_t_w_bias = 0.5 * (R_wi * block_t_bias * R_wi.transpose() + (R_wi * block_t_bias * R_wi.transpose()).transpose());
    const Eigen::Matrix3d block_t_w_vel = 0.5 * (R_wi * block_t_vel * R_wi.transpose() + (R_wi * block_t_vel * R_wi.transpose()).transpose());
    const Eigen::Matrix3d block_t_w_pose = 0.5 * (R_wi * block_t_pose * R_wi.transpose() + (R_wi * block_t_pose * R_wi.transpose()).transpose());

    const Eigen::Matrix3d keep_t_w_pose = I3 - block_t_w_pose;
    const Eigen::Matrix3d keep_r_pose = I3 - block_r_pose;
    const Eigen::Matrix3d keep_t_w_vel = I3 - block_t_w_vel;
    const Eigen::Matrix3d keep_bg = I3 - block_r_bias;
    const Eigen::Matrix3d keep_ba = I3 - block_t_bias;

    if(block_t_pose.norm() > 1e-6 || block_r_pose.norm() > 1e-6)
    {
        const Eigen::Vector3d p_prior(x_prior.pos[0], x_prior.pos[1], x_prior.pos[2]);
        const Eigen::Vector3d p_post(x_post.pos[0], x_post.pos[1], x_post.pos[2]);
        const Eigen::Vector3d p_corr = p_prior + keep_t_w_pose * (p_post - p_prior);
        for(int i = 0; i < 3; ++i)
            x_post.pos[i] = p_corr(i);

        const Eigen::Matrix3d R_post = x_post.rot.toRotationMatrix();
        const Eigen::AngleAxisd aa(R_wi.transpose() * R_post);
        const Eigen::Vector3d dtheta = aa.angle() * aa.axis();
        const Eigen::Vector3d dtheta_keep = keep_r_pose * dtheta;
        const double ang_keep = dtheta_keep.norm();
        if(ang_keep > 1e-12)
        {
            x_post.rot = typename std::decay<decltype(x_post.rot)>::type(
                Eigen::Matrix3d(R_wi * Eigen::AngleAxisd(ang_keep, dtheta_keep / ang_keep).toRotationMatrix()));
        }
        else
        {
            x_post.rot = x_prior.rot;
        }
        report.pose_blocked = true;
    }

    if(block_t_vel.norm() > 1e-6)
    {
        const Eigen::Vector3d v_prior(x_prior.vel[0], x_prior.vel[1], x_prior.vel[2]);
        const Eigen::Vector3d v_post(x_post.vel[0], x_post.vel[1], x_post.vel[2]);
        const Eigen::Vector3d v_corr = v_prior + keep_t_w_vel * (v_post - v_prior);
        for(int i = 0; i < 3; ++i)
            x_post.vel[i] = v_corr(i);
        report.vel_blocked = true;
    }

    if(block_t_bias.norm() > 1e-6 || block_r_bias.norm() > 1e-6)
    {
        const Eigen::Vector3d bg_prior(x_prior.bg[0], x_prior.bg[1], x_prior.bg[2]);
        const Eigen::Vector3d bg_post(x_post.bg[0], x_post.bg[1], x_post.bg[2]);
        const Eigen::Vector3d bg_corr = bg_prior + keep_bg * (bg_post - bg_prior);
        for(int i = 0; i < 3; ++i)
            x_post.bg[i] = bg_corr(i);

        const Eigen::Vector3d ba_prior(x_prior.ba[0], x_prior.ba[1], x_prior.ba[2]);
        const Eigen::Vector3d ba_post(x_post.ba[0], x_post.ba[1], x_post.ba[2]);
        const Eigen::Vector3d ba_corr = ba_prior + keep_ba * (ba_post - ba_prior);
        for(int i = 0; i < 3; ++i)
            x_post.ba[i] = ba_corr(i);
        report.bias_blocked = true;
    }

    double keep_g = 1.0;
    const Eigen::Vector3d g_prior(x_prior.grav[0], x_prior.grav[1], x_prior.grav[2]);
    const Eigen::Vector3d g_post(x_post.grav[0], x_post.grav[1], x_post.grav[2]);
    const double g_norm = g_prior.norm();
    if(params.decouple_gravity && g_norm > 1e-6 && (block_t_bias.norm() > 1e-6 || block_r_bias.norm() > 1e-6))
    {
        const Eigen::Vector3d g_hat = g_prior / g_norm;
        const Eigen::Matrix3d P_perp = I3 - g_hat * g_hat.transpose();
        const Eigen::Matrix3d block_t_horiz = P_perp * block_t_w_bias * P_perp;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es_gt(0.5 * (block_t_horiz + block_t_horiz.transpose()));
        const double max_gt_block = (es_gt.info() == Eigen::Success) ? std::clamp(es_gt.eigenvalues()(2), 0.0, 1.0) : 0.0;
        const Eigen::Matrix3d R_r_w = R_wi * block_r_bias * R_wi.transpose();
        const Eigen::Matrix3d block_r_horiz = P_perp * R_r_w * P_perp;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es_gr(0.5 * (block_r_horiz + block_r_horiz.transpose()));
        const double max_gr_block = (es_gr.info() == Eigen::Success) ? std::clamp(es_gr.eigenvalues()(2), 0.0, 1.0) : 0.0;
        const double block_g = std::max(max_gt_block, max_gr_block);
        keep_g = std::clamp(1.0 - block_g, 0.0, 1.0);
        if(block_g > 1e-6)
        {
            const Eigen::Vector3d g_blended = g_prior + keep_g * (g_post - g_prior);
            if(g_blended.norm() > 1e-6)
            {
                x_post.grav = typename std::decay<decltype(x_post.grav)>::type(
                    Eigen::Vector3d(g_blended.normalized() * g_norm));
            }
            report.grav_blocked = true;
        }
    }

    report.applied = report.pose_blocked || report.vel_blocked || report.bias_blocked || report.grav_blocked;
    if(!report.applied || !params.mix_prior_cov)
        return report;

    CovT A = CovT::Identity();
    // Keep pose covariance block (0:6) from P_post so A_prior = P_pose^-1 cannot
    // collapse over prolonged degeneracy and artificially inflate future mu_k.
    A.template block<3, 3>(12, 12) = keep_t_w_vel;
    A.template block<3, 3>(15, 15) = keep_bg;
    A.template block<3, 3>(18, 18) = keep_ba;
    A.template block<2, 2>(21, 21) = Eigen::Matrix2d::Identity() * keep_g;
    const CovT B = CovT::Identity() - A;
    P_post = A * P_post * A.transpose() + B * P_prior * B.transpose();
    P_post = 0.5 * (P_post + P_post.transpose());
    return report;
}

/**
 * @brief Pre-update symmetric congruence tightening of IMU bias prior blocks (bg, ba)
 *        gated by previous scan's mu < mu_bias_thresh.
 *
 * Applying P_prior' = D P_prior D^T before update_iterated_dyn_share_modified preserves
 * exact SPD structure, leaves H_pose lever arms untouched, and attenuates Kalman gain into
 * biases along degenerate modes while letting IESKF solve (pose, vel, bias, grav) jointly.
 */
template <typename CovT>
inline bool tightenBiasPriorByMu(const Eigen::Matrix<double, 6, 1>& mu,
                                 const Eigen::Matrix<double, 6, 6>& V_mu,
                                 double L_char,
                                 double mu_bias_thresh,
                                 double min_scale,
                                 CovT& P_prior)
{
    if(mu_bias_thresh <= 0.0 || !mu.allFinite() || !V_mu.allFinite() ||
       !std::isfinite(L_char) || L_char <= 0.0)
    {
        return false;
    }
    const double min_mu = std::max(0.0, mu.minCoeff());
    if(min_mu >= mu_bias_thresh)
        return false;

    const Eigen::Matrix3d block_t = buildMuBlockTensor3(mu, V_mu, L_char, mu_bias_thresh, false);
    const Eigen::Matrix3d block_r = buildMuBlockTensor3(mu, V_mu, L_char, mu_bias_thresh, true);
    if(block_t.norm() <= 1e-6 && block_r.norm() <= 1e-6)
        return false;

    const double safe_min = std::clamp(min_scale, 0.01, 1.0);
    Eigen::Matrix3d S_bg = Eigen::Matrix3d::Identity() - (1.0 - safe_min) * block_r;
    Eigen::Matrix3d S_ba = Eigen::Matrix3d::Identity() - (1.0 - safe_min) * block_t;
    S_bg = 0.5 * (S_bg + S_bg.transpose());
    S_ba = 0.5 * (S_ba + S_ba.transpose());

    CovT D = CovT::Identity();
    D.template block<3, 3>(15, 15) = S_bg;
    D.template block<3, 3>(18, 18) = S_ba;
    P_prior = D * P_prior * D.transpose();
    P_prior = 0.5 * (P_prior + P_prior.transpose());
    return P_prior.allFinite();
}
} // namespace degen

#endif // FAST_LIO_SUBSPACE_PROJECTION_HPP
