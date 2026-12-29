#ifndef FAST_LIO_RELATIVE_PLANE_FACTOR_HPP
#define FAST_LIO_RELATIVE_PLANE_FACTOR_HPP

#include <Eigen/Dense>
#include <gtsam/geometry/OrientedPlane3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Key.h>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/nonlinear/Values.h>
#include <vector>

namespace pgo
{

struct SmartPlaneObs
{
    gtsam::OrientedPlane3 measured_plane;
    Eigen::Matrix3d cov_tangent = Eigen::Matrix3d::Identity() * 0.01;
    double robust_dcs_c = 0.0;
};

/**
 * @brief Gauge-free 2-pose relative plane factor phi(x_a, x_b) without any plane landmark
 *        variable. Propagates both anchor tangent covariance Sigma_a and current Sigma_b:
 *        Sigma_obs = (H_err * H_pa) Sigma_a (H_err * H_pa)^T + Sigma_b.
 */
class RelativePlaneFactor : public gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Pose3>
{
public:
    using Base = gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Pose3>;

    RelativePlaneFactor() = default;

    RelativePlaneFactor(gtsam::Key pose_a_key,
                        gtsam::Key pose_b_key,
                        const gtsam::OrientedPlane3& plane_a,
                        const Eigen::Matrix3d& cov_a_tangent,
                        const gtsam::OrientedPlane3& plane_b,
                        const Eigen::Matrix3d& cov_b_tangent,
                        double dcs_c = 0.0);

    ~RelativePlaneFactor() override = default;

    gtsam::Vector evaluateError(
        const gtsam::Pose3& w_T_a,
        const gtsam::Pose3& w_T_b,
        boost::optional<gtsam::Matrix&> H1 = boost::none,
        boost::optional<gtsam::Matrix&> H2 = boost::none) const override;

    gtsam::NonlinearFactor::shared_ptr clone() const override;
    bool equals(const gtsam::NonlinearFactor& other, double tol = 1e-9) const override;

    const gtsam::OrientedPlane3& planeA() const { return plane_a_; }
    const gtsam::OrientedPlane3& planeB() const { return plane_b_; }
    const Eigen::Matrix3d& covA() const { return cov_a_; }
    const Eigen::Matrix3d& covB() const { return cov_b_; }

private:
    static gtsam::SharedNoiseModel makeUnitNoise(double dcs_c);

    gtsam::OrientedPlane3 plane_a_;
    gtsam::OrientedPlane3 plane_b_;
    Eigen::Matrix3d cov_a_ = Eigen::Matrix3d::Identity() * 0.01;
    Eigen::Matrix3d cov_b_ = Eigen::Matrix3d::Identity() * 0.01;
    double dcs_c_ = 0.0;
};

/**
 * @brief Multi-frame nonlinear plane track factor with exact dynamic 3x3 Schur elimination
 *        of the latent world plane variable on every linearize() call (zero 'p' landmarks in graph).
 */
class SmartPlaneTrackFactor : public gtsam::NonlinearFactor
{
public:
    using Base = gtsam::NonlinearFactor;
    using shared_ptr = boost::shared_ptr<SmartPlaneTrackFactor>;

    SmartPlaneTrackFactor() = default;

    SmartPlaneTrackFactor(const gtsam::KeyVector& pose_keys,
                          const std::vector<SmartPlaneObs>& observations);

    ~SmartPlaneTrackFactor() override = default;

    size_t dim() const override
    {
        return keys_.size() > 1 ? 3u * (keys_.size() - 1u) : 3u;
    }

    double error(const gtsam::Values& c) const override;

    boost::shared_ptr<gtsam::GaussianFactor> linearize(const gtsam::Values& c) const override;

    gtsam::NonlinearFactor::shared_ptr clone() const override;

    bool equals(const gtsam::NonlinearFactor& f, double tol = 1e-9) const override;

    void print(const std::string& s = "",
               const gtsam::KeyFormatter& keyFormatter = gtsam::DefaultKeyFormatter) const override;

    const std::vector<SmartPlaneObs>& observations() const { return obs_; }

    /**
     * @brief M5 (v0.7.2): Per-observation Schur blocks exposed for O(M) incremental drop-loss evaluation.
     */
    struct SchurObsBlocks
    {
        std::vector<Eigen::Matrix<double, 6, 6>> A_diag;
        std::vector<Eigen::Matrix<double, 6, 3>> B_cols;
        std::vector<Eigen::Matrix3d> C_obs;
        Eigen::Matrix3d C_total = Eigen::Matrix3d::Zero();
        std::vector<bool> valid;
    };

    /**
     * @brief Compute Schur-eliminated pose-only Hessian blocks (and optional dense 6M x 6M Delta S).
     */
    bool computeSchurSystem(const gtsam::Values& c,
                            std::vector<gtsam::Matrix>& Gs_upper,
                            std::vector<gtsam::Vector>& gs,
                            double& f_const,
                            Eigen::MatrixXd* dense_delta_S = nullptr,
                            SchurObsBlocks* obs_blocks_out = nullptr) const;

    /**
     * @brief M5 (v0.7.2): Evaluates incremental drop loss L_j for removing each unprotected
     *        observation j using C_{-j} = C_total - C_obs[j]. Returns +inf for protected indices
     *        or indices whose removal renders C_{-j} singular.
     */
    std::vector<double> evaluateWeakSubspaceDropLosses(
        const gtsam::Values& c,
        const Eigen::Vector3d& weak_dir_world,
        const std::vector<bool>& protected_mask,
        bool use_weak_subspace = true,
        double* retained_weak_ratio_out = nullptr) const;

    /**
     * @brief Trace of the Schur-eliminated pose information matrix Delta S = sum diag(G_aa).
     */
    double schurInformationTrace(const gtsam::Values& c) const;

private:
    gtsam::OrientedPlane3 solveBestWorldPlane(const gtsam::Values& c) const;

    std::vector<SmartPlaneObs> obs_;
};

} // namespace pgo

#endif // FAST_LIO_RELATIVE_PLANE_FACTOR_HPP
