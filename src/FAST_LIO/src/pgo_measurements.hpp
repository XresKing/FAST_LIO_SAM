#ifndef FAST_LIO_PGO_MEASUREMENTS_HPP
#define FAST_LIO_PGO_MEASUREMENTS_HPP

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace pgo
{
using Matrix6 = Eigen::Matrix<double, 6, 6>;
using Matrix9 = Eigen::Matrix<double, 9, 9>;
using Matrix15 = Eigen::Matrix<double, 15, 15>;
using Matrix6x9 = Eigen::Matrix<double, 6, 9>;
using Matrix15x9 = Eigen::Matrix<double, 15, 9>;

/**
 * @brief M1.5 (v0.7.0) strictly PSD associative summary for correlation-preserving
 *        relative odometry uncertainty propagation across keyframes.
 *
 * State ordering:
 *   - Relative LiDAR pose tangent dxi_ak: [rot_L(3), trans_L(3)] (right-local at end pose k)
 *   - Shared inertial nuisance state z: [dv_W(3), dbg(3), dba(3)] in R^9
 *   - Joint chain vector: [dxi_0k(6); z_k(9)] in R^15
 *
 * Exact affine stochastic recursion for segment k (a -> k):
 *   dxi_ak = J_xi_vb * z_a + eps_xi,    z_k = Phi_vb * z_a + eps_z,
 *   Cov([eps_xi; eps_z]) = Q_int_lidar_15 >= 0  (internal IMU + LiDAR noise only, zero prior!).
 */
struct CorrelatedOdomSummary
{
    bool valid = false;
    Eigen::Isometry3d start_pose_lidar = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d end_pose_lidar = Eigen::Isometry3d::Identity();
    Matrix6 cov_lidar = Matrix6::Zero();
    Matrix6x9 J_xi_vb = Matrix6x9::Zero();
    Matrix9 Phi_vb = Matrix9::Identity();
    Matrix15 Q_int_lidar_15 = Matrix15::Zero();
    Matrix9 P_vb_anchor = Matrix9::Zero();
};

inline CorrelatedOdomSummary composeCorrelatedSummaries(const Eigen::Isometry3d& delta_2,
                                                        const CorrelatedOdomSummary& s1,
                                                        const CorrelatedOdomSummary& s2);

enum class OdomCovarianceMode : int
{
    LoewnerEnvelope = 0,
    StochasticPropagated = 1
};

inline OdomCovarianceMode parseOdomCovarianceMode(const std::string& mode)
{
    if(mode == "stochastic_propagated" || mode == "propagated" || mode == "m1_stochastic")
    {
        return OdomCovarianceMode::StochasticPropagated;
    }
    return OdomCovarianceMode::LoewnerEnvelope;
}

inline const char* odomCovarianceModeName(OdomCovarianceMode mode)
{
    return (mode == OdomCovarianceMode::StochasticPropagated)
        ? "stochastic_propagated"
        : "loewner_envelope";
}

struct CovarianceConfig
{
    bool enabled = false;
    OdomCovarianceMode mode = OdomCovarianceMode::LoewnerEnvelope;
    double rotation_sigma = 0.01;
    double translation_sigma = 0.05;
    double lambda_floor = 0.04;
    double max_inflation = 25.0; // Variance multiplier, not standard deviation.
    bool use_mu_coupled_covariance = false;
    double mu_cov_floor = 0.5;

    // M1 Empirical-Bayes solid-angle macro-facet correlation & numerical SPD bounds
    double min_point_rms_m = 0.015;
    int patch_azimuth_bins = 10;
    int patch_elevation_bins = 6;
    double patch_range_base_m = 0.0; // <=0 disables range-octave splitting (range-scale-invariant S^2 facets)
    double min_propagated_rot_sigma = 1e-4;
    double min_propagated_trans_sigma = 5e-4;
    double max_propagated_rot_sigma = 0.50;
    double max_propagated_trans_sigma = 5.0;

    bool valid() const
    {
        return std::isfinite(rotation_sigma) && rotation_sigma > 0.0 &&
               std::isfinite(translation_sigma) && translation_sigma > 0.0 &&
               std::isfinite(lambda_floor) && lambda_floor > 0.0 &&
               std::isfinite(max_inflation) && max_inflation >= 1.0 &&
               std::isfinite(mu_cov_floor) && mu_cov_floor > 0.0 &&
               std::isfinite(min_point_rms_m) && min_point_rms_m > 0.0 &&
               patch_azimuth_bins >= 4 && patch_elevation_bins >= 2 &&
               std::isfinite(patch_range_base_m) && patch_range_base_m >= 0.0 &&
               std::isfinite(min_propagated_rot_sigma) && min_propagated_rot_sigma > 0.0 &&
               std::isfinite(min_propagated_trans_sigma) && min_propagated_trans_sigma > 0.0 &&
               std::isfinite(max_propagated_rot_sigma) &&
               max_propagated_rot_sigma >= min_propagated_rot_sigma &&
               std::isfinite(max_propagated_trans_sigma) &&
               max_propagated_trans_sigma >= min_propagated_trans_sigma;
    }
};

enum class SupervisionRegime
{
    WellConditionedHighTrust,
    WellConditionedLowTrust,
    DegradedHighTrust,
    DegradedLowTrust,
    PhysicallyUnobservable
};

struct SupervisionConfig
{
    bool enable_three_quantity_gate = false;
    double geom_obs_trans_thresh = 0.065;
    double geom_obs_rot_thresh = 0.015;
    double mu_native_floor = 0.30;
    double trust_res_ref_m = 0.030;
    double trust_res_scale_m = 0.030;
    double trust_min_inlier_ratio = 0.35;
    double trust_min_score = 0.35;
    int min_effective_points = 30;
};

struct GeometrySnapshot
{
    bool valid = false;
    double stamp = 0.0;
    std::uint64_t frame_id = 0;
    int effective_points = 0;
    double L_char = 0.0;
    // Linearization coordinates: [translation_IMU, rotation_IMU].
    Matrix6 information_imu = Matrix6::Zero();
    Eigen::Isometry3d world_T_imu = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d imu_T_lidar = Eigen::Isometry3d::Identity();
    Eigen::Vector3d lambda_t = Eigen::Vector3d::Ones();
    Eigen::Vector3d lambda_r = Eigen::Vector3d::Ones();
    Eigen::Matrix3d V_t_imu = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d V_r_imu = Eigen::Matrix3d::Identity();
    // Generalized eigenpairs of A_meas * v = mu * A_prior * v in [translation_IMU, rotation_IMU].
    bool mu_valid = false;
    Eigen::Matrix<double, 6, 1> mu = Eigen::Matrix<double, 6, 1>::Ones();
    Matrix6 V_mu = Matrix6::Identity();
    Matrix6 A_prior_imu = Matrix6::Identity();
    // P1.1 three-quantity supervision metadata (read-only wrt frontend IESKF).
    double mean_residual_m = 0.0;
    double inlier_ratio = 1.0;
    double meas_trust_score = 1.0;
    SupervisionRegime regime = SupervisionRegime::WellConditionedHighTrust;
};

inline SupervisionRegime classifySupervisionRegime(const GeometrySnapshot& geo,
                                                   const SupervisionConfig& cfg,
                                                   double* trust_out = nullptr)
{
    if(!geo.valid || geo.effective_points < std::max(1, cfg.min_effective_points) ||
       !geo.lambda_t.allFinite() || !geo.lambda_r.allFinite())
    {
        if(trust_out)
            *trust_out = 0.0;
        return SupervisionRegime::PhysicallyUnobservable;
    }
    const double res_excess = std::max(0.0, geo.mean_residual_m - cfg.trust_res_ref_m);
    const double res_term = std::exp(-res_excess / std::max(1e-4, cfg.trust_res_scale_m));
    const double inlier_term = std::clamp(
        geo.inlier_ratio / std::max(1e-3, cfg.trust_min_inlier_ratio), 0.0, 1.0);
    const double trust = std::clamp(res_term * inlier_term, 0.0, 1.0);
    if(trust_out)
        *trust_out = trust;

    const bool geom_ok =
        (geo.lambda_t.minCoeff() >= cfg.geom_obs_trans_thresh) &&
        (geo.lambda_r.minCoeff() >= cfg.geom_obs_rot_thresh);
    const bool mu_ok = (!geo.mu_valid || !geo.mu.allFinite())
        ? true
        : (geo.mu(0) >= cfg.mu_native_floor);
    const bool well_cond = geom_ok && mu_ok;
    const bool high_trust = (trust >= cfg.trust_min_score);

    if(well_cond && high_trust)
        return SupervisionRegime::WellConditionedHighTrust;
    if(well_cond && !high_trust)
        return SupervisionRegime::WellConditionedLowTrust;
    if(!well_cond && high_trust)
        return SupervisionRegime::DegradedHighTrust;
    return SupervisionRegime::DegradedLowTrust;
}

inline bool isRotation(const Eigen::Matrix3d& rotation)
{
    return rotation.allFinite() &&
           (rotation.transpose() * rotation).isApprox(Eigen::Matrix3d::Identity(), 1e-6) &&
           std::abs(rotation.determinant() - 1.0) < 1e-6;
}

inline double computeDirectionalMu(const GeometrySnapshot& geometry,
                                   const Eigen::Matrix<double, 6, 1>& direction_imu)
{
    if(!geometry.mu_valid || !geometry.information_imu.allFinite() ||
       !geometry.A_prior_imu.allFinite() || !direction_imu.allFinite())
    {
        return -1.0;
    }
    const double den = (direction_imu.transpose() * geometry.A_prior_imu * direction_imu)(0, 0);
    if(!std::isfinite(den) || den <= 1e-12)
    {
        return -1.0;
    }
    const double num = (direction_imu.transpose() * geometry.information_imu * direction_imu)(0, 0);
    if(!std::isfinite(num))
    {
        return -1.0;
    }
    return std::max(0.0, num / den);
}

// Minimum generalized eigenvalue of (A_meas, A_prior) restricted to the 2D roll/pitch
// attitude subspace orthogonal to gravity_dir_imu in [translation_IMU, rotation_IMU].
inline double computeAttitudeSubspaceMinMu(const GeometrySnapshot& geometry,
                                           const Eigen::Vector3d& gravity_dir_imu)
{
    if(!geometry.mu_valid || !geometry.information_imu.allFinite() ||
       !geometry.A_prior_imu.allFinite() || !gravity_dir_imu.allFinite() ||
       gravity_dir_imu.norm() < 1e-6)
    {
        return -1.0;
    }
    const Eigen::Vector3d g = gravity_dir_imu.normalized();
    const Eigen::Vector3d seed = std::abs(g.x()) < 0.9 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
    const Eigen::Vector3d e1 = g.cross(seed).normalized();
    const Eigen::Vector3d e2 = g.cross(e1).normalized();
    Eigen::Matrix<double, 6, 2> U_rp = Eigen::Matrix<double, 6, 2>::Zero();
    U_rp.block<3, 1>(3, 0) = e1;
    U_rp.block<3, 1>(3, 1) = e2;
    Eigen::Matrix2d M2 = U_rp.transpose() * geometry.information_imu * U_rp;
    Eigen::Matrix2d P2 = U_rp.transpose() * geometry.A_prior_imu * U_rp;
    M2 = 0.5 * (M2 + M2.transpose());
    P2 = 0.5 * (P2 + P2.transpose());
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::Matrix2d> gsae(M2, P2);
    if(gsae.info() != Eigen::Success || !gsae.eigenvalues().allFinite())
    {
        return -1.0;
    }
    return std::max(0.0, gsae.eigenvalues().minCoeff());
}

inline Matrix6 baselineCovariance(const CovarianceConfig& config)
{
    const CovarianceConfig safe = config.valid() ? config : CovarianceConfig();
    Matrix6 result = Matrix6::Zero();
    result.diagonal().head<3>().setConstant(safe.rotation_sigma * safe.rotation_sigma);
    result.diagonal().tail<3>().setConstant(safe.translation_sigma * safe.translation_sigma);
    return result;
}

inline Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d result;
    result << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
    return result;
}

inline Matrix6 se3AdjointRight(const Eigen::Isometry3d& pose)
{
    Matrix6 Ad = Matrix6::Zero();
    const Eigen::Matrix3d& R = pose.linear();
    const Eigen::Vector3d& t = pose.translation();
    Ad.topLeftCorner<3, 3>() = R;
    Ad.bottomLeftCorner<3, 3>() = skew(t) * R;
    Ad.bottomRightCorner<3, 3>() = R;
    return Ad;
}

// Conservative, bounded envelope of directional noise adjustments (LoewnerEnvelope),
// extended in M1 (v0.6.14) to carry the 15-state first-principles propagated LiDAR
// right-local covariance [rotation_LiDAR, translation_LiDAR].
struct IntervalCovariance
{
    std::uint64_t samples = 0;
    std::uint64_t invalid_samples = 0;
    std::uint64_t last_frame_id = 0;
    double start_stamp = 0.0;
    double end_stamp = 0.0;
    // [translation_world, rotation_world], both expressed at the IMU origin.
    Matrix6 extra_world = Matrix6::Zero();

    // M1.5 (v0.7.0) strictly PSD associative correlation-preserving segment summary.
    CorrelatedOdomSummary corr_summary;

    // M1 propagated relative covariance in LiDAR right-local tangent [rot_L, trans_L].
    bool has_propagated_lidar_cov = false;
    Eigen::Isometry3d start_pose_lidar = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d end_pose_lidar = Eigen::Isometry3d::Identity();
    Matrix6 propagated_cov_lidar = Matrix6::Zero();

    void setPropagatedLidarCovariance(const Matrix6& cov_lidar,
                                      const Eigen::Isometry3d& start_pose,
                                      const Eigen::Isometry3d& end_pose,
                                      double stamp,
                                      std::uint64_t frame_id,
                                      const CorrelatedOdomSummary* summary = nullptr)
    {
        if(!std::isfinite(stamp) || !cov_lidar.allFinite() ||
           !isRotation(start_pose.linear()) || !start_pose.translation().allFinite() ||
           !isRotation(end_pose.linear()) || !end_pose.translation().allFinite())
        {
            return;
        }
        if(samples == 0)
        {
            start_stamp = stamp;
            samples = 1;
        }
        end_stamp = stamp;
        last_frame_id = frame_id;
        has_propagated_lidar_cov = true;
        start_pose_lidar = start_pose;
        end_pose_lidar = end_pose;
        propagated_cov_lidar = (0.5 * (cov_lidar + cov_lidar.transpose())).eval();
        if(summary && summary->valid)
        {
            corr_summary = *summary;
        }
    }

    void add(const GeometrySnapshot& geometry, double stamp,
             std::uint64_t frame_id, const CovarianceConfig& config)
    {
        if(!config.valid() || !std::isfinite(stamp))
        {
            return;
        }
        if(samples == 0)
        {
            start_stamp = stamp;
        }
        ++samples;
        end_stamp = stamp;
        last_frame_id = frame_id;

        Eigen::Matrix<double, 6, 1> sigmas;
        sigmas.head<3>().setConstant(config.translation_sigma);
        sigmas.tail<3>().setConstant(config.rotation_sigma);
        Matrix6 candidate = Matrix6::Identity() * (config.max_inflation - 1.0);
        const bool usable = geometry.valid && std::isfinite(geometry.stamp) && geometry.frame_id == frame_id &&
                            std::abs(geometry.stamp - stamp) < 1e-6 &&
                            geometry.lambda_t.allFinite() && geometry.lambda_r.allFinite() &&
                            geometry.V_t_imu.allFinite() && geometry.V_r_imu.allFinite() &&
                            (geometry.V_t_imu.transpose() * geometry.V_t_imu).isApprox(Eigen::Matrix3d::Identity(), 1e-6) &&
                            (geometry.V_r_imu.transpose() * geometry.V_r_imu).isApprox(Eigen::Matrix3d::Identity(), 1e-6) &&
                            isRotation(geometry.world_T_imu.linear());
        const bool use_mu_coupled =
            config.use_mu_coupled_covariance && geometry.valid && geometry.mu_valid &&
            std::isfinite(geometry.stamp) && geometry.frame_id == frame_id &&
            std::abs(geometry.stamp - stamp) < 1e-6 &&
            geometry.mu.allFinite() && geometry.V_mu.allFinite() &&
            isRotation(geometry.world_T_imu.linear());
        if(use_mu_coupled)
        {
            Matrix6 world_rot = Matrix6::Zero();
            world_rot.topLeftCorner<3, 3>() = geometry.world_T_imu.linear();
            world_rot.bottomRightCorner<3, 3>() = geometry.world_T_imu.linear();
            const Matrix6 inverse_scale_cand = sigmas.cwiseInverse().asDiagonal();
            Matrix6 coupled_norm = Matrix6::Zero();
            for(int k = 0; k < 6; ++k)
            {
                const double alpha_k = std::min(config.max_inflation,
                                                std::max(1.0, config.mu_cov_floor /
                                                              std::max(geometry.mu(k), 1e-12))) - 1.0;
                if(alpha_k <= 0.0)
                {
                    continue;
                }
                const Eigen::Matrix<double, 6, 1> u_world_norm =
                    inverse_scale_cand * (world_rot * geometry.V_mu.col(k));
                const double u_norm = u_world_norm.norm();
                if(u_norm > 1e-12)
                {
                    const Eigen::Matrix<double, 6, 1> u_hat = u_world_norm / u_norm;
                    coupled_norm += alpha_k * (u_hat * u_hat.transpose());
                }
            }
            Eigen::SelfAdjointEigenSolver<Matrix6> es_cand(0.5 * (coupled_norm + coupled_norm.transpose()));
            if(es_cand.info() == Eigen::Success && es_cand.eigenvalues().allFinite())
            {
                candidate = es_cand.eigenvectors() *
                            es_cand.eigenvalues().cwiseMax(0.0).cwiseMin(config.max_inflation - 1.0).asDiagonal() *
                            es_cand.eigenvectors().transpose();
            }
        }
        else if(usable)
        {
            Eigen::Vector3d t;
            Eigen::Vector3d r;
            for(int i = 0; i < 3; ++i)
            {
                t(i) = std::min(config.max_inflation, std::max(1.0, config.lambda_floor /
                                std::max(geometry.lambda_t(i), 1e-12))) - 1.0;
                r(i) = std::min(config.max_inflation, std::max(1.0, config.lambda_floor /
                                std::max(geometry.lambda_r(i), 1e-12))) - 1.0;
            }
            const Eigen::Matrix3d world_V_t = geometry.world_T_imu.linear() * geometry.V_t_imu;
            const Eigen::Matrix3d world_V_r = geometry.world_T_imu.linear() * geometry.V_r_imu;
            candidate.setZero();
            candidate.topLeftCorner<3, 3>() = world_V_t * t.asDiagonal() * world_V_t.transpose();
            candidate.bottomRightCorner<3, 3>() = world_V_r * r.asDiagonal() * world_V_r.transpose();
        }
        else
        {
            ++invalid_samples;
        }

        // Work in baseline-normalized coordinates to avoid mixing metres and radians.
        const Matrix6 inverse_scale = sigmas.cwiseInverse().asDiagonal();
        Matrix6 envelope = inverse_scale * extra_world * inverse_scale;
        const Matrix6 difference = (candidate - envelope).eval();
        Eigen::SelfAdjointEigenSolver<Matrix6> positive_part(0.5 * (difference + difference.transpose()));
        if(positive_part.info() == Eigen::Success)
        {
            envelope += positive_part.eigenvectors() *
                        positive_part.eigenvalues().cwiseMax(0.0).asDiagonal() *
                        positive_part.eigenvectors().transpose();
        }
        Eigen::SelfAdjointEigenSolver<Matrix6> bounded(0.5 * (envelope + envelope.transpose()));
        if(positive_part.info() != Eigen::Success || bounded.info() != Eigen::Success)
        {
            envelope = Matrix6::Identity() * (config.max_inflation - 1.0);
        }
        else
        {
            envelope = bounded.eigenvectors() * bounded.eigenvalues().cwiseMax(0.0).
                       cwiseMin(config.max_inflation - 1.0).asDiagonal() * bounded.eigenvectors().transpose();
        }
        extra_world = sigmas.asDiagonal() * envelope * sigmas.asDiagonal();
        extra_world = (0.5 * (extra_world + extra_world.transpose())).eval();
    }

    // Double-buffer merge: preserves worst-case Loewner envelope from an unaccepted or
    // in-flight keyframe interval without discarding samples accrued during PGO lag.
    void mergeFrom(const IntervalCovariance& older, const CovarianceConfig& config)
    {
        if(older.samples == 0 || !config.valid())
        {
            return;
        }
        if(samples == 0)
        {
            *this = older;
            return;
        }
        start_stamp = std::min(start_stamp, older.start_stamp);
        samples += older.samples;
        invalid_samples += older.invalid_samples;
        if(older.end_stamp > end_stamp)
        {
            end_stamp = older.end_stamp;
            last_frame_id = older.last_frame_id;
        }

        Eigen::Matrix<double, 6, 1> sigmas;
        sigmas.head<3>().setConstant(config.translation_sigma);
        sigmas.tail<3>().setConstant(config.rotation_sigma);
        const Matrix6 inverse_scale = sigmas.cwiseInverse().asDiagonal();
        Matrix6 envelope = inverse_scale * extra_world * inverse_scale;
        const Matrix6 older_env = inverse_scale * older.extra_world * inverse_scale;
        const Matrix6 difference = (older_env - envelope).eval();
        Eigen::SelfAdjointEigenSolver<Matrix6> positive_part(0.5 * (difference + difference.transpose()));
        if(positive_part.info() == Eigen::Success)
        {
            envelope += positive_part.eigenvectors() *
                        positive_part.eigenvalues().cwiseMax(0.0).asDiagonal() *
                        positive_part.eigenvectors().transpose();
        }
        Eigen::SelfAdjointEigenSolver<Matrix6> bounded(0.5 * (envelope + envelope.transpose()));
        if(positive_part.info() != Eigen::Success || bounded.info() != Eigen::Success)
        {
            envelope = Matrix6::Identity() * (config.max_inflation - 1.0);
        }
        else
        {
            envelope = bounded.eigenvectors() * bounded.eigenvalues().cwiseMax(0.0).
                       cwiseMin(config.max_inflation - 1.0).asDiagonal() * bounded.eigenvectors().transpose();
        }
        extra_world = sigmas.asDiagonal() * envelope * sigmas.asDiagonal();
        extra_world = (0.5 * (extra_world + extra_world.transpose())).eval();

        if(older.has_propagated_lidar_cov && has_propagated_lidar_cov)
        {
            // older covers [t_0, t_1], *this covers [t_1, t_2] (chronological order).
            if(older.end_stamp <= end_stamp)
            {
                const Eigen::Isometry3d delta_12 =
                    older.end_pose_lidar.inverse() * end_pose_lidar;
                if(older.corr_summary.valid && corr_summary.valid)
                {
                    corr_summary = composeCorrelatedSummaries(delta_12, older.corr_summary, corr_summary);
                    if(corr_summary.valid)
                    {
                        propagated_cov_lidar = corr_summary.cov_lidar;
                    }
                    else
                    {
                        const Matrix6 Ad_inv = se3AdjointRight(delta_12.inverse());
                        propagated_cov_lidar =
                            Ad_inv * older.propagated_cov_lidar * Ad_inv.transpose() +
                            propagated_cov_lidar;
                    }
                }
                else
                {
                    const Matrix6 Ad_inv = se3AdjointRight(delta_12.inverse());
                    propagated_cov_lidar =
                        Ad_inv * older.propagated_cov_lidar * Ad_inv.transpose() +
                        propagated_cov_lidar;
                    corr_summary = CorrelatedOdomSummary();
                }
                propagated_cov_lidar =
                    (0.5 * (propagated_cov_lidar + propagated_cov_lidar.transpose())).eval();
                start_pose_lidar = older.start_pose_lidar;
            }
            else
            {
                const Eigen::Isometry3d delta_12 =
                    end_pose_lidar.inverse() * older.end_pose_lidar;
                if(corr_summary.valid && older.corr_summary.valid)
                {
                    corr_summary = composeCorrelatedSummaries(delta_12, corr_summary, older.corr_summary);
                    if(corr_summary.valid)
                    {
                        propagated_cov_lidar = corr_summary.cov_lidar;
                    }
                    else
                    {
                        const Matrix6 Ad_inv = se3AdjointRight(delta_12.inverse());
                        propagated_cov_lidar =
                            Ad_inv * propagated_cov_lidar * Ad_inv.transpose() +
                            older.propagated_cov_lidar;
                    }
                }
                else
                {
                    const Matrix6 Ad_inv = se3AdjointRight(delta_12.inverse());
                    propagated_cov_lidar =
                        Ad_inv * propagated_cov_lidar * Ad_inv.transpose() +
                        older.propagated_cov_lidar;
                    corr_summary = CorrelatedOdomSummary();
                }
                propagated_cov_lidar =
                    (0.5 * (propagated_cov_lidar + propagated_cov_lidar.transpose())).eval();
                end_pose_lidar = older.end_pose_lidar;
            }
        }
        else if(older.has_propagated_lidar_cov && !has_propagated_lidar_cov)
        {
            has_propagated_lidar_cov = true;
            start_pose_lidar = older.start_pose_lidar;
            end_pose_lidar = older.end_pose_lidar;
            propagated_cov_lidar = older.propagated_cov_lidar;
            corr_summary = older.corr_summary;
        }
    }
};

// Maps IMU-frame tangent [translation_IMU, rotation_IMU] to right-local Pose3 tangent at the
// CURRENT LiDAR endpoint in [rotation_LiDAR, translation_LiDAR] order.
// dp_L = R_IL^T (dp_I - [t_IL]x dtheta_I), dtheta_L = R_IL^T dtheta_I.
inline Matrix6 imuToLidarJacobian(const Eigen::Isometry3d& imu_T_lidar)
{
    Matrix6 result = Matrix6::Zero();
    const Eigen::Matrix3d R_li = imu_T_lidar.linear().transpose();
    result.topRightCorner<3, 3>() = R_li;
    result.bottomLeftCorner<3, 3>() = R_li;
    result.bottomRightCorner<3, 3>() = -R_li * skew(imu_T_lidar.translation());
    return result;
}

// Inverse of imuToLidarJacobian: maps right-local LiDAR Pose3 tangent [omega_L, v_L]
// to IMU local perturbation [dp_I, dtheta_I].
inline Matrix6 lidarToImuJacobian(const Eigen::Isometry3d& imu_T_lidar)
{
    Matrix6 result = Matrix6::Zero();
    const Eigen::Matrix3d& R_il = imu_T_lidar.linear();
    const Eigen::Vector3d& t_il = imu_T_lidar.translation();
    result.topLeftCorner<3, 3>() = skew(t_il) * R_il;
    result.topRightCorner<3, 3>() = R_il;
    result.bottomLeftCorner<3, 3>() = R_il;
    return result;
}

inline Matrix6 odomCovariance(const IntervalCovariance& interval,
                              double stamp, std::uint64_t frame_id,
                              const Eigen::Matrix3d& world_R_imu,
                              const Eigen::Isometry3d& imu_T_lidar,
                              const CovarianceConfig& config,
                              const char** diagnostic_status = nullptr)
{
    if(diagnostic_status) *diagnostic_status = "baseline_invalid_or_stale_input";
    const Matrix6 baseline = baselineCovariance(config);
    if(!config.enabled || !config.valid() || interval.samples == 0 ||
       interval.last_frame_id != frame_id || !std::isfinite(interval.end_stamp) ||
       !std::isfinite(stamp) || std::abs(interval.end_stamp - stamp) > 1e-6 ||
       !isRotation(world_R_imu) ||
       !isRotation(imu_T_lidar.linear()) || !imu_T_lidar.translation().allFinite())
    {
        if(diagnostic_status && !config.enabled) *diagnostic_status = "baseline_disabled";
        return baseline;
    }

    if(config.mode == OdomCovarianceMode::StochasticPropagated &&
       interval.has_propagated_lidar_cov && interval.propagated_cov_lidar.allFinite())
    {
        Eigen::Matrix<double, 6, 1> s_floor;
        s_floor.head<3>().setConstant(config.min_propagated_rot_sigma);
        s_floor.tail<3>().setConstant(config.min_propagated_trans_sigma);
        const Matrix6 inv_floor = s_floor.cwiseInverse().asDiagonal();
        Matrix6 norm_prop = inv_floor * interval.propagated_cov_lidar * inv_floor;
        norm_prop = (0.5 * (norm_prop + norm_prop.transpose())).eval();
        Eigen::SelfAdjointEigenSolver<Matrix6> prop_solver(norm_prop);
        if(norm_prop.allFinite() && prop_solver.info() == Eigen::Success &&
           prop_solver.eigenvalues().allFinite())
        {
            const double rot_cap_ratio =
                (config.max_propagated_rot_sigma / config.min_propagated_rot_sigma) *
                (config.max_propagated_rot_sigma / config.min_propagated_rot_sigma);
            const double trans_cap_ratio =
                (config.max_propagated_trans_sigma / config.min_propagated_trans_sigma) *
                (config.max_propagated_trans_sigma / config.min_propagated_trans_sigma);
            const double max_ratio = std::max(1.0, std::max(rot_cap_ratio, trans_cap_ratio));
            const Matrix6 bounded_prop =
                prop_solver.eigenvectors() *
                prop_solver.eigenvalues().cwiseMax(1.0).cwiseMin(max_ratio).asDiagonal() *
                prop_solver.eigenvectors().transpose();
            Matrix6 prop_result = s_floor.asDiagonal() * bounded_prop * s_floor.asDiagonal();
            prop_result = (0.5 * (prop_result + prop_result.transpose())).eval();
            Eigen::LLT<Matrix6> prop_spd(prop_result);
            if(prop_result.allFinite() && prop_spd.info() == Eigen::Success)
            {
                if(diagnostic_status) *diagnostic_status = "stochastic_propagated";
                return prop_result;
            }
        }
    }

    if(!interval.extra_world.allFinite())
    {
        return baseline;
    }
    Matrix6 world_to_imu = Matrix6::Zero();
    world_to_imu.topLeftCorner<3, 3>() = world_R_imu.transpose();
    world_to_imu.bottomRightCorner<3, 3>() = world_R_imu.transpose();
    const Matrix6 J = imuToLidarJacobian(imu_T_lidar) * world_to_imu;
    const Matrix6 covariance = baseline + J * interval.extra_world * J.transpose();
    const Eigen::Matrix<double, 6, 1> sigma = baseline.diagonal().cwiseSqrt();
    const Matrix6 inverse_scale = sigma.cwiseInverse().asDiagonal();
    Matrix6 normalized = inverse_scale * covariance * inverse_scale;
    normalized = (0.5 * (normalized + normalized.transpose())).eval();
    Eigen::SelfAdjointEigenSolver<Matrix6> solver(normalized);
    if(!normalized.allFinite() || solver.info() != Eigen::Success ||
       solver.eigenvalues().minCoeff() < 1.0 - 1e-6)
    {
        if(diagnostic_status) *diagnostic_status = "baseline_invalid_spectrum";
        return baseline;
    }
    const Matrix6 bounded = solver.eigenvectors() *
                            solver.eigenvalues().cwiseMax(1.0).cwiseMin(config.max_inflation).asDiagonal() *
                            solver.eigenvectors().transpose();
    Matrix6 result = sigma.asDiagonal() * bounded * sigma.asDiagonal();
    result = (0.5 * (result + result.transpose())).eval();
    Eigen::LLT<Matrix6> spd(result);
    const bool valid_result = result.allFinite() && spd.info() == Eigen::Success;
    if(diagnostic_status) *diagnostic_status = valid_result ? "adaptive" : "baseline_not_spd";
    return valid_result ? result : baseline;
}

struct GravityObservation
{
    bool valid = false;
    double stamp = 0.0;
    double first_imu_stamp = 0.0;
    double last_imu_stamp = 0.0;
    std::uint64_t frame_id = 0;
    std::size_t samples = 0;
    Eigen::Vector3d acceleration_lidar = Eigen::Vector3d::Zero();
    Eigen::Vector3d raw_acceleration_lidar = Eigen::Vector3d::Zero();
    bool raw_acc_valid = false;
    double acc_norm_mean = 0.0;
    double acc_norm_std = 0.0;
    double gyr_norm_max = 0.0;

    // P1.3 kinematics for G-static and G-dynamic gravity models
    bool kinematics_valid = false;
    double speed_mps = 0.0;
    double scan_dt_sec = 0.0;
    Eigen::Vector3d lin_acc_world = Eigen::Vector3d::Zero();
    Eigen::Vector3d lin_acc_lidar = Eigen::Vector3d::Zero();
    double lin_acc_sigma_mps2 = 0.0;
};

enum class GravityModelMode : int
{
    Off = 0,
    Static = 1,
    Dynamic = 2,
    Legacy = 3
};

inline GravityModelMode parseGravityModelMode(const std::string& mode)
{
    if(mode == "off" || mode == "G-off" || mode == "g_off")
        return GravityModelMode::Off;
    if(mode == "static" || mode == "G-static" || mode == "g_static")
        return GravityModelMode::Static;
    if(mode == "dynamic" || mode == "G-dynamic" || mode == "g_dynamic")
        return GravityModelMode::Dynamic;
    return GravityModelMode::Legacy;
}

struct GravityModelConfig
{
    GravityModelMode mode = GravityModelMode::Legacy;
    double g_norm = 9.81;
    double base_sigma_deg = 3.0;
    double max_imu_age = 0.05;

    double legacy_max_acc_err = 0.35;
    double legacy_max_acc_std = 0.25;
    double legacy_max_gyr_norm = 0.15;

    double static_max_acc_err = 0.25;
    double static_max_acc_std = 0.15;
    double static_max_gyr_norm = 0.08;
    double static_max_speed_mps = 0.15;
    double static_max_lin_acc_mps2 = 0.30;

    double dynamic_max_comp_norm_err = 0.35;
    double dynamic_max_acc_std = 0.60;
    double dynamic_max_gyr_norm = 0.35;
    double dynamic_max_lin_acc_mps2 = 1.50;
    double dynamic_cosource_scale = 2.0;
    double dynamic_min_sigma_deg = 4.5;
};

struct GravityEvaluation
{
    bool valid_for_factor = false;
    bool valid_for_init = false;
    bool used_motion_compensation = false;
    Eigen::Vector3d compensated_acc_lidar = Eigen::Vector3d::Zero();
    Eigen::Vector3d meas_down_lidar = Eigen::Vector3d::Zero();
    double obs_sigma_rad = 0.0;
};

inline GravityEvaluation evaluateGravityObservation(
    const GravityObservation& obs,
    double kf_stamp,
    std::uint64_t kf_frame_id,
    const GravityModelConfig& cfg)
{
    GravityEvaluation out;
    if(cfg.mode == GravityModelMode::Off)
        return out;

    const double g = cfg.g_norm;
    const bool common_valid =
        obs.valid &&
        obs.frame_id == kf_frame_id &&
        obs.samples >= 2 &&
        std::isfinite(g) && g > 1.0 &&
        std::isfinite(cfg.base_sigma_deg) && cfg.base_sigma_deg >= 1.0 &&
        std::isfinite(cfg.max_imu_age) && cfg.max_imu_age > 0.0 &&
        std::isfinite(kf_stamp) && std::isfinite(obs.stamp) &&
        std::abs(obs.stamp - kf_stamp) < 1e-6 &&
        std::isfinite(obs.first_imu_stamp) && std::isfinite(obs.last_imu_stamp) &&
        obs.first_imu_stamp <= obs.last_imu_stamp &&
        (obs.last_imu_stamp - obs.first_imu_stamp) <= 0.5 &&
        obs.last_imu_stamp <= kf_stamp + 1e-6 &&
        (kf_stamp - obs.last_imu_stamp) <= cfg.max_imu_age &&
        obs.acceleration_lidar.allFinite() && obs.acceleration_lidar.norm() > 1e-6 &&
        std::isfinite(obs.acc_norm_mean) && std::isfinite(obs.acc_norm_std) &&
        std::isfinite(obs.gyr_norm_max) &&
        obs.acc_norm_std >= 0.0 && obs.gyr_norm_max >= 0.0;
    if(!common_valid)
        return out;

    constexpr double kDeg2Rad = M_PI / 180.0;
    const double sigma_0 = cfg.base_sigma_deg * kDeg2Rad;

    if(cfg.mode == GravityModelMode::Legacy)
    {
        const bool ok =
            std::isfinite(cfg.legacy_max_acc_err) && cfg.legacy_max_acc_err > 0.0 &&
            std::isfinite(cfg.legacy_max_acc_std) && cfg.legacy_max_acc_std > 0.0 &&
            std::isfinite(cfg.legacy_max_gyr_norm) && cfg.legacy_max_gyr_norm > 0.0 &&
            std::abs(obs.acc_norm_mean - g) <= cfg.legacy_max_acc_err &&
            std::abs(obs.acceleration_lidar.norm() - g) <= cfg.legacy_max_acc_err &&
            obs.acc_norm_std <= cfg.legacy_max_acc_std &&
            obs.gyr_norm_max <= cfg.legacy_max_gyr_norm;
        if(ok)
        {
            out.valid_for_factor = true;
            out.valid_for_init = true;
            out.used_motion_compensation = false;
            out.compensated_acc_lidar = obs.acceleration_lidar;
            out.meas_down_lidar = -obs.acceleration_lidar.normalized();
            out.obs_sigma_rad = sigma_0;
        }
        return out;
    }

    const bool is_static =
        obs.kinematics_valid &&
        obs.lin_acc_world.allFinite() &&
        std::isfinite(obs.speed_mps) && obs.speed_mps >= 0.0 &&
        std::isfinite(cfg.static_max_speed_mps) && cfg.static_max_speed_mps >= 0.0 &&
        std::isfinite(cfg.static_max_lin_acc_mps2) && cfg.static_max_lin_acc_mps2 >= 0.0 &&
        std::isfinite(cfg.static_max_acc_err) && cfg.static_max_acc_err > 0.0 &&
        std::isfinite(cfg.static_max_acc_std) && cfg.static_max_acc_std > 0.0 &&
        std::isfinite(cfg.static_max_gyr_norm) && cfg.static_max_gyr_norm > 0.0 &&
        obs.speed_mps <= cfg.static_max_speed_mps &&
        obs.lin_acc_world.norm() <= cfg.static_max_lin_acc_mps2 &&
        std::abs(obs.acc_norm_mean - g) <= cfg.static_max_acc_err &&
        std::abs(obs.acceleration_lidar.norm() - g) <= cfg.static_max_acc_err &&
        obs.acc_norm_std <= cfg.static_max_acc_std &&
        obs.gyr_norm_max <= cfg.static_max_gyr_norm;
    if(is_static)
    {
        out.valid_for_factor = true;
        out.valid_for_init = true;
        out.used_motion_compensation = false;
        out.compensated_acc_lidar = obs.acceleration_lidar;
        out.meas_down_lidar = -obs.acceleration_lidar.normalized();
        out.obs_sigma_rad = sigma_0;
        return out;
    }

    if(cfg.mode == GravityModelMode::Static)
        return out;

    // Dynamic path: motion-compensated specific force f_comp = f_L - a_L
    // with correlation-aware variance inflation and valid_for_init = false.
    if(!obs.kinematics_valid ||
       !obs.lin_acc_world.allFinite() ||
       !obs.lin_acc_lidar.allFinite() ||
       !std::isfinite(obs.lin_acc_sigma_mps2) || obs.lin_acc_sigma_mps2 < 0.0 ||
       !std::isfinite(cfg.dynamic_max_lin_acc_mps2) || cfg.dynamic_max_lin_acc_mps2 < 0.0 ||
       !std::isfinite(cfg.dynamic_max_acc_std) || cfg.dynamic_max_acc_std <= 0.0 ||
       !std::isfinite(cfg.dynamic_max_gyr_norm) || cfg.dynamic_max_gyr_norm <= 0.0 ||
       !std::isfinite(cfg.dynamic_max_comp_norm_err) || cfg.dynamic_max_comp_norm_err <= 0.0)
    {
        return out;
    }

    const double a_norm = obs.lin_acc_world.norm();
    if(a_norm > cfg.dynamic_max_lin_acc_mps2 ||
       obs.acc_norm_std > cfg.dynamic_max_acc_std ||
       obs.gyr_norm_max > cfg.dynamic_max_gyr_norm)
    {
        return out;
    }

    const Eigen::Vector3d f_comp = obs.acceleration_lidar - obs.lin_acc_lidar;
    if(!f_comp.allFinite() || f_comp.norm() <= 1e-6 ||
       std::abs(f_comp.norm() - g) > cfg.dynamic_max_comp_norm_err)
    {
        return out;
    }

    const double dt_rot = (std::isfinite(obs.scan_dt_sec) && obs.scan_dt_sec > 0.0)
                              ? std::min(obs.scan_dt_sec, 0.5)
                              : std::max(0.0, obs.last_imu_stamp - obs.first_imu_stamp);
    const double term_cosrc = std::max(0.0, cfg.dynamic_cosource_scale) * (a_norm / g);
    const double term_asig = std::min(obs.lin_acc_sigma_mps2, 10.0) / g;
    const double term_std = obs.acc_norm_std / g;
    const double term_rot = 0.5 * obs.gyr_norm_max * dt_rot;
    const double var_dyn = sigma_0 * sigma_0 +
                           term_cosrc * term_cosrc +
                           term_asig * term_asig +
                           term_std * term_std +
                           term_rot * term_rot;
    const double min_dyn_rad =
        std::max(cfg.base_sigma_deg, cfg.dynamic_min_sigma_deg) * kDeg2Rad;
    const double sigma_dyn =
        std::min(45.0 * kDeg2Rad, std::max(min_dyn_rad, std::sqrt(var_dyn)));

    out.valid_for_factor = true;
    out.valid_for_init = false;
    out.used_motion_compensation = true;
    out.compensated_acc_lidar = f_comp;
    out.meas_down_lidar = -f_comp.normalized();
    out.obs_sigma_rad = sigma_dyn;
    return out;
}

// =========================================================================
// P1.4 Unified right-perturbation SE(3) Adjoint propagation & D_L loop cov
// Ordering throughout: [rotation (rad), translation (m)] right-local tangent.
// =========================================================================

// Propagates step covariances along a chain T_0 -> T_1 -> ... -> T_n in right-local
// tangent coordinates [rot, trans] at the terminal node T_n:
//   Sigma_{0:k} = Ad(delta_k^{-1}) Sigma_{0:k-1} Ad(delta_k^{-1})^T + Sigma_k.
// Associatively compose two chronological correlated summaries: s1 (a->b) then s2 (b->c).
// Strictly PSD by construction (no matrix subtractions, zero bias double-counting).
inline CorrelatedOdomSummary composeCorrelatedSummaries(const Eigen::Isometry3d& delta_2,
                                                        const CorrelatedOdomSummary& s1,
                                                        const CorrelatedOdomSummary& s2)
{
    CorrelatedOdomSummary out;
    if(!s1.valid || !s2.valid || !isRotation(delta_2.linear()) || !delta_2.translation().allFinite())
    {
        return out;
    }
    const Matrix6 A2 = se3AdjointRight(delta_2.inverse());
    Matrix15 T2 = Matrix15::Zero();
    T2.topLeftCorner<6, 6>() = A2;
    T2.topRightCorner<6, 9>() = s2.J_xi_vb;
    T2.bottomRightCorner<9, 9>() = s2.Phi_vb;

    out.valid = true;
    out.start_pose_lidar = s1.start_pose_lidar;
    out.end_pose_lidar = s2.end_pose_lidar;
    out.J_xi_vb = A2 * s1.J_xi_vb + s2.J_xi_vb * s1.Phi_vb;
    out.Phi_vb = s2.Phi_vb * s1.Phi_vb;
    out.Q_int_lidar_15 = T2 * s1.Q_int_lidar_15 * T2.transpose() + s2.Q_int_lidar_15;
    out.Q_int_lidar_15 = (0.5 * (out.Q_int_lidar_15 + out.Q_int_lidar_15.transpose())).eval();
    out.P_vb_anchor = s1.P_vb_anchor;
    out.cov_lidar = out.J_xi_vb * out.P_vb_anchor * out.J_xi_vb.transpose() +
                    out.Q_int_lidar_15.topLeftCorner<6, 6>();
    out.cov_lidar = (0.5 * (out.cov_lidar + out.cov_lidar.transpose())).eval();
    if(!out.cov_lidar.allFinite() || !out.Q_int_lidar_15.allFinite() ||
       !out.J_xi_vb.allFinite() || !out.Phi_vb.allFinite())
    {
        return CorrelatedOdomSummary();
    }
    return out;
}

// M1.5 (v0.7.0): O(L) strictly PSD correlation-preserving chain covariance propagation.
// Preserves shared velocity and IMU bias cross-correlations across all segments.
// Falls back to independent Adjoint propagation on any step lacking a valid CorrelatedOdomSummary.
inline Matrix6 propagateCorrelatedChainCovariance(
    const std::vector<Eigen::Isometry3d>& step_deltas,
    const std::vector<Matrix6>& step_covs,
    const std::vector<CorrelatedOdomSummary>& step_summaries,
    Matrix15* out_joint_15 = nullptr)
{
    Matrix15 S_chain = Matrix15::Zero();
    bool seeded_prior = false;
    const std::size_t n = std::min(step_deltas.size(), std::min(step_covs.size(), step_summaries.size()));
    for(std::size_t k = 0; k < n; ++k)
    {
        if(!isRotation(step_deltas[k].linear()) || !step_deltas[k].translation().allFinite())
        {
            continue;
        }
        const Matrix6 A_k = se3AdjointRight(step_deltas[k].inverse());
        const CorrelatedOdomSummary& sk = step_summaries[k];
        if(sk.valid && sk.Q_int_lidar_15.allFinite() && sk.J_xi_vb.allFinite() &&
           sk.Phi_vb.allFinite() && sk.P_vb_anchor.allFinite())
        {
            if(!seeded_prior)
            {
                S_chain.bottomRightCorner<9, 9>() =
                    0.5 * (sk.P_vb_anchor + sk.P_vb_anchor.transpose());
                seeded_prior = true;
            }
            Matrix15 T_k = Matrix15::Zero();
            T_k.topLeftCorner<6, 6>() = A_k;
            T_k.topRightCorner<6, 9>() = sk.J_xi_vb;
            T_k.bottomRightCorner<9, 9>() = sk.Phi_vb;
            S_chain = T_k * S_chain * T_k.transpose() + sk.Q_int_lidar_15;
            S_chain = (0.5 * (S_chain + S_chain.transpose())).eval();
        }
        else if(step_covs[k].allFinite())
        {
            // Graceful independent fallback for steps without M1.5 summary.
            Matrix15 T_k = Matrix15::Zero();
            T_k.topLeftCorner<6, 6>() = A_k;
            S_chain = T_k * S_chain * T_k.transpose();
            S_chain.topLeftCorner<6, 6>() += step_covs[k];
            S_chain = (0.5 * (S_chain + S_chain.transpose())).eval();
            seeded_prior = false;
        }
    }
    if(out_joint_15)
    {
        *out_joint_15 = S_chain;
    }
    return S_chain.topLeftCorner<6, 6>();
}

inline Matrix6 propagateChainCovariance(const std::vector<Eigen::Isometry3d>& step_deltas,
                                        const std::vector<Matrix6>& step_covs)
{
    Matrix6 path_cov = Matrix6::Zero();
    const std::size_t n = std::min(step_deltas.size(), step_covs.size());
    for(std::size_t k = 0; k < n; ++k)
    {
        if(!isRotation(step_deltas[k].linear()) || !step_deltas[k].translation().allFinite() ||
           !step_covs[k].allFinite())
        {
            continue;
        }
        const Matrix6 Ad_inv = se3AdjointRight(step_deltas[k].inverse());
        path_cov = Ad_inv * path_cov * Ad_inv.transpose() + step_covs[k];
        path_cov = (0.5 * (path_cov + path_cov.transpose())).eval();
    }
    return path_cov;
}

struct LoopCovarianceConfig
{
    double sigma_min = 0.05;           // m (normalized meter-space floor)
    double sigma_max = 1.0;            // m (normalized meter-space ceiling)
    double rot_sigma_max = 0.20;       // rad (optional physical rotation variance ceiling; <=0 disables)
    double cosource_sigma_scale = 1.0; // conservative co-source inflation factor (>= 1.0)
    double fitness_var_divisor = 1.0;  // effective independent patch count converting per-point fitness to pose variance
};

struct LoopCovarianceResult
{
    bool valid = false;
    Matrix6 covariance = Matrix6::Identity(); // physical [rad, m] right-local covariance
    double min_eig_ratio = 0.0;               // tilde_lambda_0 / tilde_lambda_5 in D_L-normalized space
    double condition_number = std::numeric_limits<double>::infinity();
};

inline LoopCovarianceResult computeNormalizedLoopCovariance(
    const Matrix6& H_gicp,
    double char_length_m,
    double fitness_score,
    const LoopCovarianceConfig& cfg)
{
    LoopCovarianceResult out;
    if(!H_gicp.allFinite() || !std::isfinite(fitness_score) || fitness_score < 0.0 ||
       !std::isfinite(char_length_m) || char_length_m <= 0.0)
    {
        return out;
    }
    const double L = std::clamp(char_length_m, 1.0, 50.0);
    Matrix6 D_inv = Matrix6::Identity();
    D_inv.diagonal().head<3>().setConstant(1.0 / L);

    const Matrix6 H_sym = (0.5 * (H_gicp + H_gicp.transpose())).eval();
    const Matrix6 H_tilde = (0.5 * (D_inv * H_sym * D_inv + (D_inv * H_sym * D_inv).transpose())).eval();
    Eigen::SelfAdjointEigenSolver<Matrix6> es(H_tilde);
    if(es.info() != Eigen::Success || !es.eigenvalues().allFinite() || es.eigenvalues()(5) <= 1e-12)
    {
        return out;
    }

    const double lam_max = es.eigenvalues()(5);
    const double lam_min = std::max(0.0, es.eigenvalues()(0));
    out.min_eig_ratio = lam_min / lam_max;
    out.condition_number = (lam_min > 1e-12) ? (lam_max / lam_min) : std::numeric_limits<double>::infinity();

    const double s_min2 = std::max(1e-6, cfg.sigma_min * cfg.sigma_min);
    const double s_max2 = std::max(s_min2, cfg.sigma_max * cfg.sigma_max);
    const double c_scale = std::max(1.0, cfg.cosource_sigma_scale);
    const double eff_div = std::max(1.0, cfg.fitness_var_divisor);
    const double base_var = std::clamp(
        std::max(s_min2, (c_scale * c_scale) * (fitness_score / eff_div)), s_min2, s_max2);

    Eigen::Matrix<double, 6, 1> eig_vars;
    for(int k = 0; k < 6; ++k)
    {
        const double lam_k = std::max(1e-12, es.eigenvalues()(k));
        eig_vars(k) = std::clamp(base_var * (lam_max / lam_k), s_min2, s_max2);
    }

    const Matrix6 sigma_tilde =
        (es.eigenvectors() * eig_vars.asDiagonal() * es.eigenvectors().transpose()).eval();
    Matrix6 cov = (D_inv * sigma_tilde * D_inv).eval();
    cov = (0.5 * (cov + cov.transpose())).eval();
    Eigen::LLT<Matrix6> llt(cov);
    if(!cov.allFinite() || llt.info() != Eigen::Success)
    {
        return out;
    }
    out.covariance = cov;
    out.valid = true;
    return out;
}

struct LoopAdmissionMetrics
{
    bool valid = false;
    double mu_loop_min = 0.0;
    double info_gain = 0.0;
    double loop_nis = std::numeric_limits<double>::infinity();
};

// =========================================================================
// P1.5 Canonical statistical consistency & lever-arm covariance functions
// Shared identically between production code and unit tests.
// =========================================================================

inline double chi2Threshold99(int dof)
{
    switch(dof)
    {
        case 1: return 6.634897;
        case 2: return 9.210340;
        case 3: return 11.344867;
        case 4: return 13.276704;
        case 5: return 15.086272;
        case 6: return 16.811894;
        default: return std::numeric_limits<double>::quiet_NaN();
    }
}

template <int D>
inline double computeInnovationNis(const Eigen::Matrix<double, D, 1>& nu,
                                   const Eigen::Matrix<double, D, D>& S)
{
    if(!nu.allFinite() || !S.allFinite())
        return std::numeric_limits<double>::quiet_NaN();
    Eigen::Matrix<double, D, D> S_sym = 0.5 * (S + S.transpose());
    S_sym.diagonal().array() += 1e-12;
    const Eigen::LDLT<Eigen::Matrix<double, D, D>> ldlt(S_sym);
    if(ldlt.info() != Eigen::Success)
        return std::numeric_limits<double>::quiet_NaN();
    const double nis = nu.dot(ldlt.solve(nu));
    return (std::isfinite(nis) && nis >= 0.0) ? nis : std::numeric_limits<double>::quiet_NaN();
}

// Exact position covariance of evaluation point p_E = p_L + R_wl * l_lidar
// under GTSAM right-local Pose3 perturbation [rot, trans]:
//   J_E = [-R_wl * [l_lidar]_x, R_wl],  P_E = J_E * P_6x6 * J_E^T.
inline Eigen::Matrix3d transformEvalPointPositionCovariance(
    const Eigen::Matrix3d& R_wl,
    const Eigen::Vector3d& lever_arm_lidar,
    const Matrix6& P_6x6)
{
    Eigen::Matrix<double, 3, 6> J_E;
    J_E.block<3, 3>(0, 0) = -R_wl * skew(lever_arm_lidar);
    J_E.block<3, 3>(0, 3) = R_wl;
    Eigen::Matrix3d P_E = J_E * (0.5 * (P_6x6 + P_6x6.transpose())) * J_E.transpose();
    return (0.5 * (P_E + P_E.transpose())).eval();
}

inline double computeWeakAxisNees(const Eigen::Vector3d& err_world,
                                  const Eigen::Matrix3d& P_pos_world,
                                  const Eigen::Vector3d& weak_dir_world)
{
    if(!err_world.allFinite() || !P_pos_world.allFinite() || !weak_dir_world.allFinite())
        return std::numeric_limits<double>::quiet_NaN();
    const double nrm = weak_dir_world.norm();
    if(nrm < 1e-6)
        return std::numeric_limits<double>::quiet_NaN();
    const Eigen::Vector3d u = weak_dir_world / nrm;
    const Eigen::Matrix3d P_sym = 0.5 * (P_pos_world + P_pos_world.transpose());
    const double var_w = u.dot(P_sym * u);
    if(!std::isfinite(var_w) || var_w <= 1e-9)
        return std::numeric_limits<double>::quiet_NaN();
    const double e_w = u.dot(err_world);
    const double nees = (e_w * e_w) / var_w;
    return (std::isfinite(nees) && nees >= 0.0) ? nees : std::numeric_limits<double>::quiet_NaN();
}

// Computes dimensionless generalized observability ratio, differential entropy gain,
// and true pre-update 6-DoF Loop NIS = nu^T (path_cov + loop_cov)^{-1} nu.
inline LoopAdmissionMetrics evaluateLoopAdmission(
    const Matrix6& path_cov,
    const Matrix6& loop_cov,
    const Eigen::Matrix<double, 6, 1>& innovation_xi)
{
    LoopAdmissionMetrics out;
    if(!path_cov.allFinite() || !loop_cov.allFinite() || !innovation_xi.allFinite())
    {
        return out;
    }
    Matrix6 P_path = (0.5 * (path_cov + path_cov.transpose())).eval();
    Matrix6 P_loop = (0.5 * (loop_cov + loop_cov.transpose())).eval();
    P_path.diagonal().array() += 1e-12;
    P_loop.diagonal().array() += 1e-12;

    const Matrix6 S = (0.5 * ((P_path + P_loop) + (P_path + P_loop).transpose())).eval();
    const double nis = computeInnovationNis<6>(innovation_xi, S);
    if(!std::isfinite(nis))
    {
        return out;
    }

    // Dimensionless identity: lambda(I_loop, I_path) == lambda(P_path, P_loop)
    Eigen::GeneralizedSelfAdjointEigenSolver<Matrix6> gsae(P_path, P_loop);
    if(gsae.info() != Eigen::Success || !gsae.eigenvalues().allFinite())
    {
        return out;
    }
    double mu_min = std::max(0.0, gsae.eigenvalues()(0));
    double gain = 0.0;
    for(int k = 0; k < 6; ++k)
    {
        const double mu_k = std::max(0.0, gsae.eigenvalues()(k));
        gain += 0.5 * std::log1p(mu_k);
    }
    out.mu_loop_min = mu_min;
    out.info_gain = gain;
    out.loop_nis = nis;
    out.valid = true;
    return out;
}
}

#endif