#include "risk_limited_fusion.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <vector>

namespace pgo
{
namespace
{

constexpr double kDeg2Rad = M_PI / 180.0;
constexpr double kMaxBiasEigM2 = 100.0;
constexpr double kActiveEigRelTol = 1e-6;
constexpr double kActiveEigAbsTol = 1e-12;

Matrix6 symmetrize6(const Matrix6& M)
{
    return (0.5 * (M + M.transpose())).eval();
}

Eigen::Matrix3d symmetrize3(const Eigen::Matrix3d& M)
{
    return (0.5 * (M + M.transpose())).eval();
}

Matrix6 makeScaleDL(double char_length_m)
{
    const double L = std::clamp(char_length_m, 1.0, 50.0);
    Matrix6 D = Matrix6::Identity();
    D.diagonal().head<3>().setConstant(L);
    return D;
}

Matrix6 makeScaleDLInv(double char_length_m)
{
    const double L = std::clamp(char_length_m, 1.0, 50.0);
    Matrix6 D_inv = Matrix6::Identity();
    D_inv.diagonal().head<3>().setConstant(1.0 / L);
    return D_inv;
}

// Restrict quadratic form M_tilde to the active eigenspace of variance-reduction matrix G_tilde.
bool evaluateActiveMargin(const Matrix6& G_tilde,
                          const Matrix6& M_tilde,
                          double& min_active_margin_out,
                          double& trace_gain_out)
{
    const Matrix6 Gs = symmetrize6(G_tilde);
    const Matrix6 Ms = symmetrize6(M_tilde);
    trace_gain_out = Ms.trace();

    Eigen::SelfAdjointEigenSolver<Matrix6> es(Gs);
    if(es.info() != Eigen::Success || !es.eigenvalues().allFinite())
        return false;

    const double lam_max = es.eigenvalues()(5);
    if(lam_max <= kActiveEigAbsTol)
    {
        min_active_margin_out = 0.0;
        return true;
    }

    const double thresh = std::max(kActiveEigAbsTol, kActiveEigRelTol * lam_max);
    std::vector<Eigen::Matrix<double, 6, 1>> basis;
    basis.reserve(6);
    for(int k = 0; k < 6; ++k)
    {
        if(es.eigenvalues()(k) > thresh)
            basis.push_back(es.eigenvectors().col(k));
    }
    if(basis.empty())
    {
        min_active_margin_out = 0.0;
        return true;
    }

    Eigen::MatrixXd Q(6, static_cast<Eigen::Index>(basis.size()));
    for(std::size_t i = 0; i < basis.size(); ++i)
        Q.col(static_cast<Eigen::Index>(i)) = basis[i];

    Eigen::MatrixXd M_red = Q.transpose() * Ms * Q;
    M_red = (0.5 * (M_red + M_red.transpose())).eval();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_m(M_red);
    if(es_m.info() != Eigen::Success || !es_m.eigenvalues().allFinite())
        return false;

    min_active_margin_out = es_m.eigenvalues()(0);
    return true;
}

} // namespace

Matrix6 buildLoopBiasEllipsoid(const Matrix6& H_gicp,
                               double char_length_m,
                               double fitness_score,
                               double inlier_ratio,
                               double voxel_leaf_m,
                               const RiskLimitedConfig& cfg)
{
    if(!H_gicp.allFinite() || !std::isfinite(fitness_score) || fitness_score < 0.0 ||
       !std::isfinite(char_length_m) || char_length_m <= 0.0)
    {
        return Matrix6::Identity() * kMaxBiasEigM2;
    }

    const Matrix6 D_inv = makeScaleDLInv(char_length_m);
    const Matrix6 H_tilde = symmetrize6(D_inv * symmetrize6(H_gicp) * D_inv);
    Eigen::SelfAdjointEigenSolver<Matrix6> es(H_tilde);
    if(es.info() != Eigen::Success || !es.eigenvalues().allFinite() || es.eigenvalues()(5) <= 1e-12)
    {
        return Matrix6::Identity() * kMaxBiasEigM2;
    }

    const double lam_max = es.eigenvalues()(5);
    const double safe_inlier = std::isfinite(inlier_ratio) ? std::clamp(inlier_ratio, 0.1, 1.0) : 0.5;
    const double inlier_penalty = std::clamp(2.0 - safe_inlier, 1.0, 2.0);
    const double safe_voxel = (std::isfinite(voxel_leaf_m) && voxel_leaf_m > 0.0) ? voxel_leaf_m : 0.3;

    const double fit_term = cfg.loop_bias_fit_scale * inlier_penalty;
    const double vox_term = cfg.loop_bias_voxel_scale * safe_voxel;
    const double b_base2 = fit_term * fit_term * fitness_score + vox_term * vox_term;

    Eigen::Matrix<double, 6, 1> b_eig;
    for(int k = 0; k < 6; ++k)
    {
        const double ratio_k = std::max(1e-4, es.eigenvalues()(k) / lam_max);
        b_eig(k) = std::clamp(b_base2 / ratio_k, 1e-9, kMaxBiasEigM2);
    }

    const Matrix6 B_tilde = (es.eigenvectors() * b_eig.asDiagonal() * es.eigenvectors().transpose()).eval();
    return symmetrize6(D_inv * B_tilde * D_inv);
}

RiskEvaluationResult evaluateLoopRiskLimited(const Matrix6& P_prior,
                                             const Matrix6& R_meas,
                                             const Matrix6& B_bias,
                                             double char_length_m,
                                             const Eigen::Matrix<double, 6, 1>* weak_dir,
                                             const RiskLimitedConfig& cfg)
{
    RiskEvaluationResult out;
    if(!P_prior.allFinite() || !R_meas.allFinite() || !B_bias.allFinite() ||
       !std::isfinite(char_length_m) || char_length_m <= 0.0)
    {
        out.rejection_reason = "risk_invalid_input";
        return out;
    }

    const Matrix6 P = symmetrize6(P_prior);
    const Matrix6 R = symmetrize6(R_meas);
    const Matrix6 B = symmetrize6(B_bias);
    const Matrix6 S = symmetrize6(P + R);

    Eigen::LDLT<Matrix6> ldlt_S(S);
    if(ldlt_S.info() != Eigen::Success || (ldlt_S.vectorD().array() <= 0.0).any())
    {
        out.rejection_reason = "risk_S_not_spd";
        return out;
    }

    // K = P * S^{-1} (H = I_6)
    const Matrix6 K = ldlt_S.solve(P).transpose();
    const Matrix6 I6 = Matrix6::Identity();
    const Matrix6 I_minus_K = I6 - K;
    // Joseph form for posterior covariance P^+
    const Matrix6 P_post = symmetrize6(I_minus_K * P * I_minus_K.transpose() + K * R * K.transpose());
    const Matrix6 G = symmetrize6(P - P_post);
    const Matrix6 bias_penalty = symmetrize6(K * B * K.transpose());
    const Matrix6 M_mse = symmetrize6(G - bias_penalty);

    const Matrix6 D_L = makeScaleDL(char_length_m);
    const Matrix6 G_tilde = symmetrize6(D_L * G * D_L);
    const Matrix6 M_tilde = symmetrize6(D_L * M_mse * D_L);
    const Matrix6 BP_tilde = symmetrize6(D_L * bias_penalty * D_L);

    Eigen::SelfAdjointEigenSolver<Matrix6> es_bp(BP_tilde);
    if(es_bp.info() == Eigen::Success && es_bp.eigenvalues().allFinite())
        out.max_bias_penalty = std::max(0.0, es_bp.eigenvalues()(5));

    if(!evaluateActiveMargin(G_tilde, M_tilde, out.min_active_mse_margin, out.normalized_trace_gain))
    {
        out.rejection_reason = "risk_eig_failed";
        return out;
    }

    if(weak_dir && weak_dir->allFinite() && weak_dir->norm() > 1e-9)
    {
        const Eigen::Matrix<double, 6, 1> u = weak_dir->normalized();
        out.weak_dir_mse_gain = u.transpose() * M_mse * u;
    }
    else
    {
        out.weak_dir_mse_gain = out.min_active_mse_margin;
    }

    out.valid = true;
    if(out.min_active_mse_margin < cfg.loop_min_worst_eig_margin)
    {
        out.admitted = false;
        out.rejection_reason = "risk_mse_margin_negative";
    }
    else if(out.normalized_trace_gain <= cfg.loop_min_trace_gain)
    {
        out.admitted = false;
        out.rejection_reason = "risk_mse_trace_too_small";
    }
    else
    {
        out.admitted = true;
        out.rejection_reason = "accepted";
    }
    return out;
}

Eigen::Matrix3d buildPlaneBiasEllipsoid(double plane_rmse_m,
                                        double span_m,
                                        bool is_floor,
                                        double floor_scale,
                                        const RiskLimitedConfig& cfg)
{
    const double safe_rmse = (std::isfinite(plane_rmse_m) && plane_rmse_m >= 0.0) ? plane_rmse_m : 0.03;
    const double safe_span = (std::isfinite(span_m) && span_m > 0.5) ? span_m : 0.5;
    const double fs = (is_floor && std::isfinite(floor_scale) && floor_scale >= 1.0) ? floor_scale : 1.0;

    const double b_d = std::max(cfg.plane_bias_dist_floor_m, cfg.plane_bias_rmse_scale * safe_rmse) * fs;
    const double b_n = std::max(cfg.plane_bias_normal_floor_deg * kDeg2Rad,
                                cfg.plane_bias_rmse_scale * safe_rmse / safe_span) * fs;
    Eigen::Matrix3d B = Eigen::Matrix3d::Zero();
    B(0, 0) = b_n * b_n;
    B(1, 1) = b_n * b_n;
    B(2, 2) = b_d * b_d;
    return B;
}

RiskEvaluationResult evaluatePlaneRiskLimited(const Matrix6& P_prior_pose,
                                              const Eigen::Matrix<double, 3, 6>& H_pose,
                                              const Eigen::Matrix3d& R_plane,
                                              const Eigen::Matrix3d& B_plane,
                                              double char_length_m,
                                              const RiskLimitedConfig& cfg)
{
    RiskEvaluationResult out;
    if(!P_prior_pose.allFinite() || !H_pose.allFinite() || !R_plane.allFinite() ||
       !B_plane.allFinite() || !std::isfinite(char_length_m) || char_length_m <= 0.0)
    {
        out.rejection_reason = "risk_invalid_input";
        return out;
    }

    const Matrix6 P = symmetrize6(P_prior_pose);
    const Eigen::Matrix3d R = symmetrize3(R_plane);
    const Eigen::Matrix3d B = symmetrize3(B_plane);
    const Eigen::Matrix3d S = symmetrize3(H_pose * P * H_pose.transpose() + R);

    Eigen::LDLT<Eigen::Matrix3d> ldlt_S(S);
    if(ldlt_S.info() != Eigen::Success || (ldlt_S.vectorD().array() <= 0.0).any())
    {
        out.rejection_reason = "risk_S_not_spd";
        return out;
    }

    // K = P * H^T * S^{-1} (6x3)
    const Eigen::Matrix<double, 6, 3> PHt = P * H_pose.transpose();
    const Eigen::Matrix<double, 6, 3> K = ldlt_S.solve(PHt.transpose()).transpose();
    const Matrix6 I6 = Matrix6::Identity();
    const Matrix6 I_minus_KH = I6 - K * H_pose;
    const Matrix6 P_post = symmetrize6(I_minus_KH * P * I_minus_KH.transpose() + K * R * K.transpose());
    const Matrix6 G = symmetrize6(P - P_post);
    const Matrix6 bias_penalty = symmetrize6(K * B * K.transpose());
    const Matrix6 M_mse = symmetrize6(G - bias_penalty);

    const Matrix6 D_L = makeScaleDL(char_length_m);
    const Matrix6 G_tilde = symmetrize6(D_L * G * D_L);
    const Matrix6 M_tilde = symmetrize6(D_L * M_mse * D_L);
    const Matrix6 BP_tilde = symmetrize6(D_L * bias_penalty * D_L);

    Eigen::SelfAdjointEigenSolver<Matrix6> es_bp(BP_tilde);
    if(es_bp.info() == Eigen::Success && es_bp.eigenvalues().allFinite())
        out.max_bias_penalty = std::max(0.0, es_bp.eigenvalues()(5));

    if(!evaluateActiveMargin(G_tilde, M_tilde, out.min_active_mse_margin, out.normalized_trace_gain))
    {
        out.rejection_reason = "risk_eig_failed";
        return out;
    }
    out.weak_dir_mse_gain = out.min_active_mse_margin;

    out.valid = true;
    if(out.min_active_mse_margin < cfg.plane_min_worst_eig_margin)
    {
        out.admitted = false;
        out.rejection_reason = "risk_plane_mse_margin_negative";
    }
    else if(out.normalized_trace_gain <= 0.0)
    {
        out.admitted = false;
        out.rejection_reason = "risk_plane_trace_nonpositive";
    }
    else
    {
        out.admitted = true;
        out.rejection_reason = "accepted";
    }
    return out;
}

} // namespace pgo
