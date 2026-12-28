#ifndef FAST_LIO_PLANE_REGISTRATION_HPP
#define FAST_LIO_PLANE_REGISTRATION_HPP

#include <Eigen/Dense>
#include <gtsam/geometry/OrientedPlane3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Key.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <cstddef>
#include <vector>

#include "pgo_measurements.hpp"

namespace pgo
{

struct SegmentPlaneFeature
{
    gtsam::OrientedPlane3 plane_seg;
    Eigen::Vector3d centroid_seg = Eigen::Vector3d::Zero();
    Eigen::Matrix3d cov_tangent = Eigen::Matrix3d::Identity() * 0.01;
    int obs_count = 0;
    bool is_floor_candidate = false;
};

struct SegmentConstellation
{
    std::size_t segment_id = 0;
    std::size_t anchor_kf_id = 0;
    std::size_t last_kf_id = 0;
    double start_arc_len_m = 0.0;
    double end_arc_len_m = 0.0;
    double inherited_chain_span_m = 0.0;
    bool has_chain_root = false;
    Eigen::Matrix3d root_R_seg = Eigen::Matrix3d::Identity();
    Eigen::Isometry3d anchor_odom_pose = Eigen::Isometry3d::Identity();
    std::vector<SegmentPlaneFeature> planes;
};

struct PlaneRegistrationConfig
{
    double length_scale_m = 5.0;
    // Normalized eigenvalues > min_norm_eig are retained in U_r (0.5 m^-2 => sigma_trans <= 1.4m, sigma_rot <= 16deg)
    double min_norm_eigenvalue = 0.5;
    double max_match_angle_deg = 18.0;
    double max_match_centroid_dist_m = 0.55;
    double match_chi2_gate_3dof = 16.27;   // chi2(3, 0.999) for pairing (incl. seed uncertainty)
    double gnc_tls_c_sq = 11.345;          // chi2(3, 0.99)
    double post_fit_chi2_alpha_99_per_dof = 1.0; // multiplier on chi2_nu,0.99
    double safety_cauchy_c = 0.0;          // optional extra Cauchy safety kernel (0 = pure Gaussian)
    int max_gnc_stages = 5;
    int max_gn_iters_per_stage = 6;
    int min_inlier_pairs = 2;
    int min_rank = 5;
    double min_structural_gain = 0.0; // <= 0.0 disables Proposition-2 gain gating (diagnostic only by default)
    bool prune_redundant_gain_modes = false; // M3.5b: retain only G_r modes with gain >= min_structural_gain
    bool enable_consistency_gate = false;
    double consistency_chi2_scale = 1.0;
    double max_prior_rot_diff_deg = 3.0;
    double max_prior_trans_diff_m = 0.20;
};

struct PlaneMatchPair
{
    std::size_t idx_a = 0;
    std::size_t idx_b = 0;
    double mahalanobis_sq = 0.0;
};

struct PlaneRegistrationResult
{
    bool success = false;
    std::string reject_reason = "not_attempted";
    gtsam::Pose3 T_AB = gtsam::Pose3();
    int rank = 0;
    int effective_rank = 0;
    int matched_pairs = 0;
    int inlier_pairs = 0;
    int dof = 0;
    double post_fit_chi2 = 0.0;
    double chi2_threshold = 0.0;
    // W_r (6 x r) and precisions lambda_r (r x 1): W_r diag(lambda_r) W_r^T = delta_S
    Eigen::Matrix<double, 6, Eigen::Dynamic> W_r;
    Eigen::VectorXd precisions_r;
    Matrix6 fisher_info = Matrix6::Zero();
    Matrix6 delta_S = Matrix6::Zero();
    double gain_min = 0.0;
    double gain_weak_prior = 0.0;
    double gain_max = 0.0;
    double shannon_gain = 0.0;
    double prior_consistency_chi2 = 0.0;
    double prior_consistency_thresh = 0.0;
    double prior_rot_diff_deg = 0.0;
    double prior_trans_diff_m = 0.0;
    std::vector<PlaneMatchPair> matches;
};

struct RegistrationGainMetrics
{
    bool valid = false;
    double gain_min = 0.0;
    double gain_weak_prior = 0.0;
    double gain_max = 0.0;
    double shannon_gain = 0.0;
    int passing_modes = 0;
    Eigen::VectorXd mode_gains;
    Eigen::MatrixXd G_eigvecs;
};

/**
 * @brief Partial-rank SE(3) relative pose factor between pose A and pose B:
 *        constrains only the r observable eigenmodes W_r^T Logmap(T_AB^{-1} (x_A^{-1} x_B))
 *        with diagonal precisions lambda_r, leaving ker(I_reg) identically unconstrained.
 */
class PlaneRegistrationFactor : public gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Pose3>
{
public:
    using Base = gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Pose3>;

    PlaneRegistrationFactor() = default;

    PlaneRegistrationFactor(gtsam::Key pose_a_key,
                            gtsam::Key pose_b_key,
                            const gtsam::Pose3& measured_A_T_B,
                            const Eigen::Matrix<double, 6, Eigen::Dynamic>& W_r,
                            const Eigen::VectorXd& precisions_r,
                            double cauchy_c = 0.0);

    ~PlaneRegistrationFactor() override = default;

    gtsam::Vector evaluateError(
        const gtsam::Pose3& w_T_a,
        const gtsam::Pose3& w_T_b,
        boost::optional<gtsam::Matrix&> H1 = boost::none,
        boost::optional<gtsam::Matrix&> H2 = boost::none) const override;

    gtsam::NonlinearFactor::shared_ptr clone() const override;
    bool equals(const gtsam::NonlinearFactor& other, double tol = 1e-9) const override;

    int rank() const { return static_cast<int>(W_r_.cols()); }
    const gtsam::Pose3& measuredRelPose() const { return measured_A_T_B_; }
    const Eigen::Matrix<double, 6, Eigen::Dynamic>& projectionMatrix() const { return W_r_; }
    const Eigen::VectorXd& precisions() const { return precisions_r_; }

private:
    static gtsam::SharedNoiseModel makeNoiseModel(const Eigen::VectorXd& precisions_r, double cauchy_c);

    gtsam::Pose3 measured_A_T_B_;
    Eigen::Matrix<double, 6, Eigen::Dynamic> W_r_;
    Eigen::VectorXd precisions_r_;
    double cauchy_c_ = 0.0;
};

/**
 * @brief Register segment B plane constellation against segment A using covariance-gated
 *        one-to-one plane matching, GNC-TLS SE(3) refinement on observable subspace,
 *        scale-normalized Fisher SVD rank truncation, and post-fit chi^2 gating.
 */
PlaneRegistrationResult registerPlaneConstellations(
    const SegmentConstellation& seg_a,
    const SegmentConstellation& seg_b,
    const gtsam::Pose3& seed_A_T_B,
    const Matrix6& seed_cov_A_T_B = Matrix6::Identity() * 0.05,
    const PlaneRegistrationConfig& config = PlaneRegistrationConfig());

/**
 * @brief Chi^2 upper 0.99 critical value helper (exact Wilson-Hilferty / tabulated for df >= 1).
 */
double chi2Upper99(int dof);

/**
 * @brief Proposition 2 generalized structural gain G_r = Lambda_r^{1/2} W_r^T Sigma_0 W_r Lambda_r^{1/2}
 *        evaluated strictly inside span(W_r) to avoid unobservable axial nullspace traps.
 */
RegistrationGainMetrics evaluateRegistrationStructuralGain(
    const PlaneRegistrationResult& reg,
    const Matrix6& prior_rel_cov,
    double min_gain_thresh = 0.05);

/**
 * @brief Enforce Proposition 2 structural gain gate (factor-level M3.5a or mode-pruning M3.5b).
 *        Returns true if registration retains rank >= min_rank and passes gain gate.
 */
bool applyStructuralGainGate(
    PlaneRegistrationResult& reg,
    const Matrix6& prior_rel_cov,
    const PlaneRegistrationConfig& config);

/**
 * @brief P1.2 condition 2: innovation consistency check comparing registered A_T_B against
 *        local graph prior A_T_B within span(W_r) and bounding raw odometry discrepancy.
 */
bool applyBridgeConsistencyGate(
    PlaneRegistrationResult& reg,
    const gtsam::Pose3& prior_graph_A_T_B,
    const Matrix6& prior_rel_cov,
    const gtsam::Pose3& prior_odom_A_T_B,
    const PlaneRegistrationConfig& config);

} // namespace pgo

#endif // FAST_LIO_PLANE_REGISTRATION_HPP
