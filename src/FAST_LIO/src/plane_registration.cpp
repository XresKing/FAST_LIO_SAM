#include "plane_registration.hpp"

#include <gtsam/linear/LossFunctions.h>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace pgo
{
namespace
{
constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;

Eigen::Matrix3d safeSpdInverse3(const Eigen::Matrix3d& cov)
{
    const Eigen::Matrix3d sym = 0.5 * (cov + cov.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(sym);
    if(eig.info() != Eigen::Success || !sym.allFinite())
        return Eigen::Matrix3d::Identity() * 100.0;
    Eigen::Vector3d inv_vals = Eigen::Vector3d::Zero();
    for(int i = 0; i < 3; ++i)
        inv_vals(i) = 1.0 / std::max(1e-10, eig.eigenvalues()(i));
    Eigen::Matrix3d inv = eig.eigenvectors() * inv_vals.asDiagonal() * eig.eigenvectors().transpose();
    return 0.5 * (inv + inv.transpose());
}

double gncTlsWeight(const double r_sq, const double c_sq, const double mu)
{
    if(r_sq <= 0.0)
        return 1.0;
    const double lo = (mu / (mu + 1.0)) * c_sq;
    const double hi = ((mu + 1.0) / std::max(1e-9, mu)) * c_sq;
    if(r_sq <= lo)
        return 1.0;
    if(r_sq >= hi)
        return 0.0;
    const double r = std::sqrt(r_sq);
    const double num = std::sqrt(c_sq * mu * (mu + 1.0));
    return std::clamp(num / std::max(1e-9, r) - mu, 0.0, 1.0);
}

// Exact minimum-cost bipartite matching on small planar constellations (|A|, |B| <= 8)
void searchBestMatching(
    const std::vector<std::vector<double>>& cost,
    const std::size_t row,
    std::vector<bool>& col_used,
    std::vector<int>& curr_assign,
    int curr_cnt,
    double curr_sum,
    int& best_cnt,
    double& best_sum,
    std::vector<int>& best_assign)
{
    const std::size_t n_rows = cost.size();
    const std::size_t n_cols = cost.empty() ? 0u : cost.front().size();
    const int remaining_possible = static_cast<int>(n_rows - row);
    if(curr_cnt + remaining_possible < best_cnt)
        return;

    if(row == n_rows)
    {
        if(curr_cnt > best_cnt || (curr_cnt == best_cnt && curr_sum < best_sum))
        {
            best_cnt = curr_cnt;
            best_sum = curr_sum;
            best_assign = curr_assign;
        }
        return;
    }

    // Try matching row -> col
    for(std::size_t c = 0; c < n_cols; ++c)
    {
        if(col_used[c] || !std::isfinite(cost[row][c]))
            continue;
        col_used[c] = true;
        curr_assign[row] = static_cast<int>(c);
        searchBestMatching(cost, row + 1, col_used, curr_assign,
                           curr_cnt + 1, curr_sum + cost[row][c],
                           best_cnt, best_sum, best_assign);
        col_used[c] = false;
    }
    // Or leave row unmatched
    curr_assign[row] = -1;
    searchBestMatching(cost, row + 1, col_used, curr_assign,
                       curr_cnt, curr_sum, best_cnt, best_sum, best_assign);
}

} // namespace

double chi2Upper99(const int dof)
{
    static constexpr std::array<double, 25> kTable = {{
        0.0,     // 0 (unused)
        6.635,   // 1
        9.210,   // 2
        11.345,  // 3
        13.277,  // 4
        15.086,  // 5
        16.812,  // 6
        18.475,  // 7
        20.090,  // 8
        21.666,  // 9
        23.209,  // 10
        24.725,  // 11
        26.217,  // 12
        27.688,  // 13
        29.141,  // 14
        30.578,  // 15
        32.000,  // 16
        33.409,  // 17
        34.805,  // 18
        36.191,  // 19
        37.566,  // 20
        38.932,  // 21
        40.289,  // 22
        41.638,  // 23
        42.980   // 24
    }};
    if(dof <= 0)
        return 0.0;
    if(dof < static_cast<int>(kTable.size()))
        return kTable[static_cast<std::size_t>(dof)];
    // Wilson-Hilferty approximation for df >= 25 (z_0.99 = 2.32634787)
    const double df = static_cast<double>(dof);
    const double term = 1.0 - 2.0 / (9.0 * df) + 2.32634787 * std::sqrt(2.0 / (9.0 * df));
    return df * term * term * term;
}

gtsam::SharedNoiseModel PlaneRegistrationFactor::makeNoiseModel(
    const Eigen::VectorXd& precisions_r,
    const double cauchy_c)
{
    const Eigen::Index r = precisions_r.size();
    Eigen::VectorXd safe_prec = Eigen::VectorXd::Ones(std::max<Eigen::Index>(1, r));
    for(Eigen::Index i = 0; i < r; ++i)
        safe_prec(i) = std::max(1e-6, precisions_r(i));
    const gtsam::SharedNoiseModel gauss = gtsam::noiseModel::Diagonal::Precisions(safe_prec);
    if(std::isfinite(cauchy_c) && cauchy_c > 0.0)
    {
        return gtsam::noiseModel::Robust::Create(
            gtsam::noiseModel::mEstimator::Cauchy::Create(cauchy_c),
            gauss);
    }
    return gauss;
}

PlaneRegistrationFactor::PlaneRegistrationFactor(
    const gtsam::Key pose_a_key,
    const gtsam::Key pose_b_key,
    const gtsam::Pose3& measured_A_T_B,
    const Eigen::Matrix<double, 6, Eigen::Dynamic>& W_r,
    const Eigen::VectorXd& precisions_r,
    const double cauchy_c)
    : Base(makeNoiseModel(precisions_r, cauchy_c), pose_a_key, pose_b_key),
      measured_A_T_B_(measured_A_T_B),
      W_r_(W_r),
      precisions_r_(precisions_r),
      cauchy_c_(cauchy_c)
{
}

gtsam::Vector PlaneRegistrationFactor::evaluateError(
    const gtsam::Pose3& w_T_a,
    const gtsam::Pose3& w_T_b,
    boost::optional<gtsam::Matrix&> H1,
    boost::optional<gtsam::Matrix&> H2) const
{
    const bool need_J = static_cast<bool>(H1) || static_cast<bool>(H2);
    gtsam::Matrix66 rel_H_A, rel_H_B, delta_H_rel, log_H_delta;
    const gtsam::Pose3 pred_A_T_B = w_T_a.between(
        w_T_b,
        H1 ? &rel_H_A : nullptr,
        H2 ? &rel_H_B : nullptr);
    const gtsam::Pose3 delta = measured_A_T_B_.between(
        pred_A_T_B,
        boost::none,
        need_J ? &delta_H_rel : nullptr);
    const gtsam::Vector6 xi = gtsam::Pose3::Logmap(
        delta,
        need_J ? &log_H_delta : nullptr);

    if(H1)
        *H1 = W_r_.transpose() * (log_H_delta * delta_H_rel * rel_H_A);
    if(H2)
        *H2 = W_r_.transpose() * (log_H_delta * delta_H_rel * rel_H_B);
    return W_r_.transpose() * xi;
}

gtsam::NonlinearFactor::shared_ptr PlaneRegistrationFactor::clone() const
{
    return boost::static_pointer_cast<gtsam::NonlinearFactor>(
        gtsam::NonlinearFactor::shared_ptr(new PlaneRegistrationFactor(*this)));
}

bool PlaneRegistrationFactor::equals(const gtsam::NonlinearFactor& other, const double tol) const
{
    const auto* rhs = dynamic_cast<const PlaneRegistrationFactor*>(&other);
    return rhs && Base::equals(other, tol) &&
           measured_A_T_B_.equals(rhs->measured_A_T_B_, tol) &&
           W_r_.rows() == rhs->W_r_.rows() && W_r_.cols() == rhs->W_r_.cols() &&
           W_r_.isApprox(rhs->W_r_, tol) &&
           precisions_r_.isApprox(rhs->precisions_r_, tol) &&
           std::abs(cauchy_c_ - rhs->cauchy_c_) <= tol;
}

PlaneRegistrationResult registerPlaneConstellations(
    const SegmentConstellation& seg_a,
    const SegmentConstellation& seg_b,
    const gtsam::Pose3& seed_A_T_B,
    const Matrix6& seed_cov_A_T_B,
    const PlaneRegistrationConfig& config)
{
    PlaneRegistrationResult res;
    res.T_AB = seed_A_T_B;

    if(seg_a.planes.empty() || seg_b.planes.empty())
    {
        res.reject_reason = "empty_constellation";
        return res;
    }

    const std::size_t ma = std::min<std::size_t>(seg_a.planes.size(), 8u);
    const std::size_t mb = std::min<std::size_t>(seg_b.planes.size(), 8u);
    const double min_dot = std::cos(config.max_match_angle_deg * kDeg2Rad);
    const Matrix6 seed_cov_sym = 0.5 * (seed_cov_A_T_B + seed_cov_A_T_B.transpose());

    // Precompute errorVector-to-retract inverse Jacobians for segment A planes
    std::vector<Eigen::Matrix3d> pa_err_to_retract(ma, Eigen::Matrix3d::Identity());
    for(std::size_t i = 0; i < ma; ++i)
    {
        gtsam::Matrix33 H_meas_a = gtsam::Matrix33::Identity();
        (void)seg_a.planes[i].plane_seg.errorVector(seg_a.planes[i].plane_seg, boost::none, H_meas_a);
        if(std::abs(H_meas_a.determinant()) > 1e-12)
            pa_err_to_retract[i] = H_meas_a.inverse();
    }

    // Build Mahalanobis matching cost matrix
    std::vector<std::vector<double>> cost(
        ma, std::vector<double>(mb, std::numeric_limits<double>::infinity()));
    const Eigen::Matrix3d R_ab0 = seed_A_T_B.rotation().matrix();
    const Eigen::Vector3d t_ab0 = seed_A_T_B.translation();

    for(std::size_t i = 0; i < ma; ++i)
    {
        const auto& pa = seg_a.planes[i];
        const Eigen::Vector3d n_a = pa.plane_seg.normal().unitVector();
        const double d_a = pa.plane_seg.distance();

        gtsam::Matrix33 H_pa, H_err;
        gtsam::Matrix36 H_T;
        const gtsam::OrientedPlane3 pred_b = pa.plane_seg.transform(seed_A_T_B, &H_pa, &H_T);
        const Eigen::Vector3d pred_nb = pred_b.normal().unitVector();

        for(std::size_t j = 0; j < mb; ++j)
        {
            const auto& pb = seg_b.planes[j];
            if(pa.is_floor_candidate != pb.is_floor_candidate)
                continue;
            const Eigen::Vector3d n_b = pb.plane_seg.normal().unitVector();
            if(pred_nb.dot(n_b) < min_dot)
                continue;

            const Eigen::Vector3d c_b_in_a = R_ab0 * pb.centroid_seg + t_ab0;
            const double cent_dist = std::abs(n_a.dot(c_b_in_a) + d_a);
            if(cent_dist > config.max_match_centroid_dist_m)
                continue;

            const gtsam::Vector3 e_ij = pred_b.errorVector(pb.plane_seg, &H_err);
            const Eigen::Matrix3d J_pa = H_err * H_pa * pa_err_to_retract[i];
            const Eigen::Matrix<double, 3, 6> J_T = H_err * H_T;
            const Eigen::Matrix3d Sigma_pair =
                J_pa * pa.cov_tangent * J_pa.transpose() +
                pb.cov_tangent +
                J_T * seed_cov_sym * J_T.transpose();
            const double dm_sq = e_ij.dot(safeSpdInverse3(Sigma_pair) * e_ij);
            if(std::isfinite(dm_sq) && dm_sq <= config.match_chi2_gate_3dof)
            {
                cost[i][j] = dm_sq;
            }
        }
    }

    int best_cnt = 0;
    double best_sum = std::numeric_limits<double>::infinity();
    std::vector<int> best_assign(ma, -1);
    std::vector<int> curr_assign(ma, -1);
    std::vector<bool> col_used(mb, false);
    searchBestMatching(cost, 0u, col_used, curr_assign, 0, 0.0,
                       best_cnt, best_sum, best_assign);

    const int min_pairs = std::max(1, config.min_inlier_pairs);
    if(best_cnt < min_pairs)
    {
        res.reject_reason = (best_cnt <= 0) ? "no_matches" : "insufficient_matches";
        return res;
    }

    for(std::size_t i = 0; i < ma; ++i)
    {
        if(best_assign[i] >= 0)
        {
            const std::size_t j = static_cast<std::size_t>(best_assign[i]);
            res.matches.push_back(PlaneMatchPair{i, j, cost[i][j]});
        }
    }
    res.matched_pairs = static_cast<int>(res.matches.size());

    // Scale normalization matrix D_L = diag(L0, L0, L0, 1, 1, 1)
    const double L0 = std::max(0.5, config.length_scale_m);
    Matrix6 D_L = Matrix6::Identity();
    D_L(0, 0) = L0;
    D_L(1, 1) = L0;
    D_L(2, 2) = L0;
    Matrix6 D_L_inv = Matrix6::Identity();
    D_L_inv(0, 0) = 1.0 / L0;
    D_L_inv(1, 1) = 1.0 / L0;
    D_L_inv(2, 2) = 1.0 / L0;

    // Local GNC-TLS optimization over SE(3) restricted to observable subspace
    static constexpr std::array<double, 5> kGncMu = {{0.25, 0.6, 1.5, 5.0, 1e6}};
    const int n_stages = std::clamp(config.max_gnc_stages, 1, static_cast<int>(kGncMu.size()));
    const int n_gn = std::max(1, config.max_gn_iters_per_stage);

    gtsam::Pose3 T_curr = seed_A_T_B;
    int damped_steps = 0;

    for(int stage = 0; stage < n_stages; ++stage)
    {
        const double mu = (stage + 1 == n_stages && n_stages > 1)
            ? kGncMu.back()
            : kGncMu[static_cast<std::size_t>(stage)];
        for(int it = 0; it < n_gn; ++it)
        {
            Matrix6 H = Matrix6::Zero();
            gtsam::Vector6 g = gtsam::Vector6::Zero();
            for(std::size_t m = 0; m < res.matches.size(); ++m)
            {
                const auto& pa = seg_a.planes[res.matches[m].idx_a];
                const auto& pb = seg_b.planes[res.matches[m].idx_b];
                gtsam::Matrix33 H_pa, H_err;
                gtsam::Matrix36 H_T;
                const gtsam::OrientedPlane3 pred_b = pa.plane_seg.transform(T_curr, &H_pa, &H_T);
                if(pred_b.normal().unitVector().dot(pb.plane_seg.normal().unitVector()) < 0.2)
                {
                    continue;
                }
                const gtsam::Vector3 e_ij = pred_b.errorVector(pb.plane_seg, &H_err);
                const Eigen::Matrix3d J_pa = H_err * H_pa * pa_err_to_retract[res.matches[m].idx_a];
                const Eigen::Matrix3d Sigma_meas =
                    J_pa * pa.cov_tangent * J_pa.transpose() + pb.cov_tangent;
                const Eigen::Matrix3d Omega = safeSpdInverse3(Sigma_meas);
                const double r_sq = std::max(0.0, e_ij.dot(Omega * e_ij));
                const double w = gncTlsWeight(r_sq, config.gnc_tls_c_sq, mu);
                if(w <= 1e-6)
                    continue;

                const Eigen::Matrix<double, 3, 6> J_T = H_err * H_T;
                H.noalias() += w * (J_T.transpose() * Omega * J_T);
                g.noalias() += w * (J_T.transpose() * Omega * e_ij);
            }

            const Matrix6 H_norm = 0.5 * (D_L_inv * H * D_L_inv + (D_L_inv * H * D_L_inv).transpose());
            Eigen::SelfAdjointEigenSolver<Matrix6> eig(H_norm);
            if(eig.info() != Eigen::Success || eig.eigenvalues().maxCoeff() <= 1e-9)
                break;

            // Truncated pseudoinverse: move strictly inside observable modes, zero in kernel
            const gtsam::Vector6 g_norm = D_L_inv * g;
            gtsam::Vector6 step_norm = gtsam::Vector6::Zero();
            const double eig_cut = std::max(config.min_norm_eigenvalue * 0.25, 1e-6);
            for(int k = 0; k < 6; ++k)
            {
                if(eig.eigenvalues()(k) > eig_cut)
                {
                    const auto u = eig.eigenvectors().col(k);
                    step_norm -= (u.dot(g_norm) / (eig.eigenvalues()(k) + 1e-6)) * u;
                }
            }
            const gtsam::Vector6 delta_xi = D_L_inv * step_norm;
            if(!delta_xi.allFinite() || delta_xi.norm() < 1e-7)
                break;
            // Limit cumulative trust region to stay consistent with initial matching, damping before giving up.
            auto withinTrustRegion = [&](const gtsam::Pose3& candidate) {
                return seed_A_T_B.between(candidate).translation().norm() <= 1.5 &&
                       Eigen::AngleAxisd(seed_A_T_B.rotation().between(candidate.rotation()).matrix()).angle() <= 0.35;
            };
            gtsam::Pose3 T_next = T_curr.retract(delta_xi);
            if(!withinTrustRegion(T_next))
            {
                bool accepted_damped = false;
                if(damped_steps < 3)
                {
                    double step_scale = 0.5;
                    for(int attempt = 0; attempt < 3; ++attempt, step_scale *= 0.5)
                    {
                        const gtsam::Pose3 T_damped = T_curr.retract(step_scale * delta_xi);
                        if(withinTrustRegion(T_damped))
                        {
                            T_next = T_damped;
                            accepted_damped = true;
                            ++damped_steps;
                            break;
                        }
                    }
                }
                if(!accepted_damped)
                    break;
            }
            T_curr = T_next;
        }
    }

    // Recompute final Fisher information & post-fit chi^2 on TLS inliers
    Matrix6 fisher = Matrix6::Zero();
    double post_chi2 = 0.0;
    int inliers = 0;
    for(std::size_t m = 0; m < res.matches.size(); ++m)
    {
        const auto& pa = seg_a.planes[res.matches[m].idx_a];
        const auto& pb = seg_b.planes[res.matches[m].idx_b];
        gtsam::Matrix33 H_pa, H_err;
        gtsam::Matrix36 H_T;
        const gtsam::OrientedPlane3 pred_b = pa.plane_seg.transform(T_curr, &H_pa, &H_T);
        if(pred_b.normal().unitVector().dot(pb.plane_seg.normal().unitVector()) < 0.2)
            continue;
        const gtsam::Vector3 e_ij = pred_b.errorVector(pb.plane_seg, &H_err);
        const Eigen::Matrix3d J_pa = H_err * H_pa * pa_err_to_retract[res.matches[m].idx_a];
        const Eigen::Matrix3d Sigma_meas =
            J_pa * pa.cov_tangent * J_pa.transpose() + pb.cov_tangent;
        const Eigen::Matrix3d Omega = safeSpdInverse3(Sigma_meas);
        const double r_sq = std::max(0.0, e_ij.dot(Omega * e_ij));
        const double w = gncTlsWeight(r_sq, config.gnc_tls_c_sq, kGncMu.back());
        if(w <= 0.5)
            continue;
        ++inliers;
        post_chi2 += r_sq;
        const Eigen::Matrix<double, 3, 6> J_T = H_err * H_T;
        fisher.noalias() += J_T.transpose() * Omega * J_T;
    }

    fisher = 0.5 * (fisher + fisher.transpose());
    res.fisher_info = fisher;
    res.inlier_pairs = inliers;
    res.post_fit_chi2 = post_chi2;
    res.T_AB = T_curr;

    if(inliers < min_pairs)
    {
        res.reject_reason = (inliers == 0) ? "no_gnc_inliers" : "insufficient_inliers";
        return res;
    }

    const Matrix6 fisher_norm = 0.5 * (D_L_inv * fisher * D_L_inv + (D_L_inv * fisher * D_L_inv).transpose());
    Eigen::SelfAdjointEigenSolver<Matrix6> eig_f(fisher_norm);
    if(eig_f.info() != Eigen::Success || !eig_f.eigenvalues().allFinite())
    {
        res.reject_reason = "eig_failed";
        return res;
    }

    std::vector<int> keep_cols;
    for(int k = 5; k >= 0; --k)
    {
        if(eig_f.eigenvalues()(k) > config.min_norm_eigenvalue)
            keep_cols.push_back(k);
    }
    const int r = static_cast<int>(keep_cols.size());
    res.rank = r;
    if(r <= 0 || r < std::max(1, config.min_rank))
    {
        res.reject_reason = (r <= 0) ? "zero_rank" : "low_rank";
        return res;
    }

    const int raw_dof = 3 * inliers - r;
    if(raw_dof < 1)
    {
        res.reject_reason = "zero_redundancy";
        return res;
    }
    res.dof = raw_dof;
    const double chi2_thresh = chi2Upper99(raw_dof) * std::max(0.1, config.post_fit_chi2_alpha_99_per_dof);
    res.chi2_threshold = chi2_thresh;
    if(post_chi2 > chi2_thresh)
    {
        res.reject_reason = "post_fit_chi2_exceeded";
        return res;
    }

    res.W_r.resize(6, r);
    res.precisions_r.resize(r);
    for(int j = 0; j < r; ++j)
    {
        const int idx = keep_cols[static_cast<std::size_t>(j)];
        res.W_r.col(j) = D_L * eig_f.eigenvectors().col(idx);
        res.precisions_r(j) = eig_f.eigenvalues()(idx);
    }
    res.delta_S = res.W_r * res.precisions_r.asDiagonal() * res.W_r.transpose();
    res.delta_S = 0.5 * (res.delta_S + res.delta_S.transpose());
    res.effective_rank = r;
    res.success = true;
    res.reject_reason = "verified";
    return res;
}

RegistrationGainMetrics evaluateRegistrationStructuralGain(
    const PlaneRegistrationResult& reg,
    const Matrix6& prior_rel_cov,
    const double min_gain_thresh)
{
    RegistrationGainMetrics out;
    const Eigen::Index r = reg.W_r.cols();
    if(!reg.success || r <= 0 || reg.W_r.rows() != 6 || reg.precisions_r.size() != r)
        return out;
    if(!reg.W_r.allFinite() || !reg.precisions_r.allFinite() || !prior_rel_cov.allFinite())
        return out;

    const Matrix6 cov_sym = 0.5 * (prior_rel_cov + prior_rel_cov.transpose());
    Eigen::SelfAdjointEigenSolver<Matrix6> eig_cov(cov_sym);
    if(eig_cov.info() != Eigen::Success || !eig_cov.eigenvalues().allFinite())
        return out;
    Eigen::Matrix<double, 6, 1> cov_evals = eig_cov.eigenvalues();
    for(int i = 0; i < 6; ++i)
        cov_evals(i) = std::max(1e-12, cov_evals(i));
    const Matrix6 safe_cov =
        eig_cov.eigenvectors() * cov_evals.asDiagonal() * eig_cov.eigenvectors().transpose();

    Eigen::VectorXd sqrt_prec(r);
    for(Eigen::Index j = 0; j < r; ++j)
        sqrt_prec(j) = std::sqrt(std::max(1e-12, reg.precisions_r(j)));

    const Eigen::Matrix<double, 6, Eigen::Dynamic> S_sqrt =
        reg.W_r * sqrt_prec.asDiagonal(); // S_sqrt * S_sqrt^T == delta_S
    Eigen::MatrixXd G_r = S_sqrt.transpose() * safe_cov * S_sqrt;
    G_r = 0.5 * (G_r + G_r.transpose());

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig_g(G_r);
    if(eig_g.info() != Eigen::Success || !eig_g.eigenvalues().allFinite())
        return out;

    out.mode_gains = eig_g.eigenvalues();
    out.G_eigvecs = eig_g.eigenvectors();
    for(Eigen::Index k = 0; k < r; ++k)
    {
        out.mode_gains(k) = std::max(0.0, out.mode_gains(k));
        out.shannon_gain += 0.5 * std::log1p(out.mode_gains(k));
        if(out.mode_gains(k) >= min_gain_thresh)
            ++out.passing_modes;
    }
    out.gain_min = out.mode_gains(0);
    out.gain_max = out.mode_gains(r - 1);

    // Weakest prior direction strictly inside span(W_r) (orthogonal to any nullspace of delta_S)
    Eigen::HouseholderQR<Eigen::Matrix<double, 6, Eigen::Dynamic>> qr(reg.W_r);
    const Eigen::Matrix<double, 6, Eigen::Dynamic> Q_r =
        qr.householderQ() * Eigen::MatrixXd::Identity(6, r);
    Eigen::MatrixXd cov_sub = Q_r.transpose() * safe_cov * Q_r;
    cov_sub = 0.5 * (cov_sub + cov_sub.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig_sub(cov_sub);
    if(eig_sub.info() != Eigen::Success || !eig_sub.eigenvalues().allFinite())
        return out;

    const double max_sub_var = std::max(1e-12, eig_sub.eigenvalues()(r - 1));
    const Eigen::Matrix<double, 6, 1> u_weak = Q_r * eig_sub.eigenvectors().col(r - 1);
    const double dir_info = (S_sqrt.transpose() * u_weak).squaredNorm();
    out.gain_weak_prior = max_sub_var * dir_info;
    out.valid = std::isfinite(out.gain_weak_prior) && std::isfinite(out.shannon_gain);
    return out;
}

bool applyStructuralGainGate(
    PlaneRegistrationResult& reg,
    const Matrix6& prior_rel_cov,
    const PlaneRegistrationConfig& config)
{
    if(!reg.success)
        return false;

    const double thresh = std::max(0.0, config.min_structural_gain);
    const RegistrationGainMetrics metrics =
        evaluateRegistrationStructuralGain(reg, prior_rel_cov, thresh);
    reg.gain_min = metrics.gain_min;
    reg.gain_weak_prior = metrics.gain_weak_prior;
    reg.gain_max = metrics.gain_max;
    reg.shannon_gain = metrics.shannon_gain;

    if(!metrics.valid)
    {
        reg.success = false;
        reg.effective_rank = 0;
        reg.reject_reason = "gain_eval_failed";
        return false;
    }

    if(thresh <= 0.0)
    {
        reg.effective_rank = reg.rank;
        return true;
    }

    if(reg.rank < std::max(1, config.min_rank))
    {
        reg.success = false;
        reg.effective_rank = 0;
        reg.reject_reason = "low_rank";
        return false;
    }

    if(!config.prune_redundant_gain_modes)
    {
        if(metrics.gain_weak_prior < thresh)
        {
            reg.success = false;
            reg.effective_rank = 0;
            reg.reject_reason = "low_structural_gain";
            return false;
        }
        reg.effective_rank = reg.rank;
        return true;
    }

    // M3.5b: Prune redundant eigenmodes of G_r (mu_k < thresh), preserving exact PSD sub-factor.
    std::vector<Eigen::Index> keep_modes;
    const Eigen::Index r = metrics.mode_gains.size();
    for(Eigen::Index k = r - 1; k >= 0; --k)
    {
        if(metrics.mode_gains(k) >= thresh)
            keep_modes.push_back(k);
    }
    const int r_eff = static_cast<int>(keep_modes.size());
    if(r_eff <= 0 || r_eff < std::max(1, config.min_rank))
    {
        reg.success = false;
        reg.effective_rank = 0;
        reg.reject_reason = (r_eff <= 0) ? "low_structural_gain" : "low_rank";
        return false;
    }

    if(r_eff < r)
    {
        Eigen::VectorXd sqrt_prec(r);
        for(Eigen::Index j = 0; j < r; ++j)
            sqrt_prec(j) = std::sqrt(std::max(1e-12, reg.precisions_r(j)));
        const Eigen::Matrix<double, 6, Eigen::Dynamic> S_sqrt = reg.W_r * sqrt_prec.asDiagonal();

        Eigen::Matrix<double, 6, Eigen::Dynamic> new_W(6, r_eff);
        Eigen::VectorXd new_prec(r_eff);
        double new_shannon = 0.0;
        double new_min_gain = std::numeric_limits<double>::infinity();
        double new_max_gain = 0.0;
        int valid_cols = 0;
        for(int j = 0; j < r_eff; ++j)
        {
            const Eigen::Index k = keep_modes[static_cast<std::size_t>(j)];
            const Eigen::Matrix<double, 6, 1> w_scaled = S_sqrt * metrics.G_eigvecs.col(k);
            const double norm_sq = w_scaled.squaredNorm();
            if(norm_sq <= 1e-12)
                continue;
            new_W.col(valid_cols) = w_scaled / std::sqrt(norm_sq);
            new_prec(valid_cols) = norm_sq;
            const double gk = metrics.mode_gains(k);
            new_shannon += 0.5 * std::log1p(gk);
            new_min_gain = std::min(new_min_gain, gk);
            new_max_gain = std::max(new_max_gain, gk);
            ++valid_cols;
        }
        if(valid_cols <= 0 || valid_cols < std::max(1, config.min_rank))
        {
            reg.success = false;
            reg.effective_rank = 0;
            reg.reject_reason = "low_structural_gain";
            return false;
        }
        reg.W_r = new_W.leftCols(valid_cols);
        reg.precisions_r = new_prec.head(valid_cols);
        reg.delta_S = reg.W_r * reg.precisions_r.asDiagonal() * reg.W_r.transpose();
        reg.delta_S = 0.5 * (reg.delta_S + reg.delta_S.transpose());
        reg.rank = valid_cols;
        reg.effective_rank = valid_cols;
        reg.gain_min = new_min_gain;
        reg.gain_max = new_max_gain;
        reg.shannon_gain = new_shannon;
        const RegistrationGainMetrics pruned_metrics =
            evaluateRegistrationStructuralGain(reg, prior_rel_cov, thresh);
        if(pruned_metrics.valid)
            reg.gain_weak_prior = pruned_metrics.gain_weak_prior;
    }
    else
    {
        reg.effective_rank = r;
    }
    return true;
}

bool applyBridgeConsistencyGate(
    PlaneRegistrationResult& reg,
    const gtsam::Pose3& prior_graph_A_T_B,
    const Matrix6& prior_rel_cov,
    const gtsam::Pose3& prior_odom_A_T_B,
    const PlaneRegistrationConfig& config)
{
    if(!reg.success || reg.W_r.cols() <= 0 || reg.W_r.rows() != 6 ||
       reg.precisions_r.size() != reg.W_r.cols() ||
       !reg.W_r.allFinite() || !reg.precisions_r.allFinite() ||
       !prior_rel_cov.allFinite())
    {
        reg.success = false;
        reg.effective_rank = 0;
        reg.reject_reason = "prior_consistency_exceeded";
        return false;
    }

    const int r = static_cast<int>(reg.W_r.cols());
    const gtsam::Vector6 xi_graph = gtsam::Pose3::Logmap(reg.T_AB.between(prior_graph_A_T_B));
    const gtsam::Vector6 xi_odom = gtsam::Pose3::Logmap(reg.T_AB.between(prior_odom_A_T_B));
    if(!xi_graph.allFinite() || !xi_odom.allFinite())
    {
        reg.success = false;
        reg.effective_rank = 0;
        reg.reject_reason = "prior_consistency_exceeded";
        return false;
    }

    reg.prior_rot_diff_deg = xi_odom.head<3>().norm() / kDeg2Rad;
    reg.prior_trans_diff_m = xi_odom.tail<3>().norm();

    const Matrix6 cov_sym = 0.5 * (prior_rel_cov + prior_rel_cov.transpose());
    Eigen::SelfAdjointEigenSolver<Matrix6> eig_cov(cov_sym);
    if(eig_cov.info() != Eigen::Success || !eig_cov.eigenvalues().allFinite())
    {
        reg.success = false;
        reg.effective_rank = 0;
        reg.reject_reason = "prior_consistency_exceeded";
        return false;
    }
    Eigen::Matrix<double, 6, 1> cov_evals = eig_cov.eigenvalues().cwiseMax(1e-12);
    const Matrix6 safe_cov =
        eig_cov.eigenvectors() * cov_evals.asDiagonal() * eig_cov.eigenvectors().transpose();

    const Eigen::VectorXd z = reg.W_r.transpose() * xi_graph;
    Eigen::MatrixXd S_pred = reg.W_r.transpose() * safe_cov * reg.W_r;
    for(int j = 0; j < r; ++j)
    {
        S_pred(j, j) += 1.0 / std::max(1e-12, reg.precisions_r(j));
    }
    S_pred = 0.5 * (S_pred + S_pred.transpose());

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig_s(S_pred);
    if(eig_s.info() != Eigen::Success || !eig_s.eigenvalues().allFinite())
    {
        reg.success = false;
        reg.effective_rank = 0;
        reg.reject_reason = "prior_consistency_exceeded";
        return false;
    }
    const Eigen::VectorXd inv_evals = eig_s.eigenvalues().cwiseMax(1e-12).cwiseInverse();
    const Eigen::MatrixXd S_pred_inv =
        eig_s.eigenvectors() * inv_evals.asDiagonal() * eig_s.eigenvectors().transpose();

    reg.prior_consistency_chi2 = std::max(0.0, z.dot(S_pred_inv * z));
    reg.prior_consistency_thresh =
        chi2Upper99(r) * std::max(0.1, config.consistency_chi2_scale);

    if(!config.enable_consistency_gate)
        return true;

    const bool chi2_bad = !std::isfinite(reg.prior_consistency_chi2) ||
                          reg.prior_consistency_chi2 > reg.prior_consistency_thresh;
    const bool rot_bad = (config.max_prior_rot_diff_deg > 0.0) &&
                         (reg.prior_rot_diff_deg > config.max_prior_rot_diff_deg);
    const bool trn_bad = (config.max_prior_trans_diff_m > 0.0) &&
                         (reg.prior_trans_diff_m > config.max_prior_trans_diff_m);
    if(chi2_bad || rot_bad || trn_bad)
    {
        reg.success = false;
        reg.effective_rank = 0;
        reg.reject_reason = "prior_consistency_exceeded";
        return false;
    }
    return true;
}

} // namespace pgo
