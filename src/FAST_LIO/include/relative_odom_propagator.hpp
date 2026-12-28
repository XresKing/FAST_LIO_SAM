#ifndef FAST_LIO_RELATIVE_ODOM_PROPAGATOR_HPP
#define FAST_LIO_RELATIVE_ODOM_PROPAGATOR_HPP

#include "pgo_measurements.hpp"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdint>
#include <vector>

namespace pgo
{

/**
 * @brief First-principles 15-DoF keyframe-relative stochastic odometry error propagator (M1).
 *
 * Propagates the world-anchored relative error covariance from keyframe anchor t_a to t_k:
 *   delta_z = [dp_rel_W(3), dtheta_rel_W(3), dv_W(3), dbg(3), dba(3)]^T in R^15,
 * where at k = a:
 *   dp_rel_W(a) == 0,  dtheta_rel_W(a) == 0,
 *   and (dv_W, dbg, dba) inherits the posterior IESKF covariance P_{(v,bg,ba)|a}.
 *
 * Strictly read-only wrt the frontend IESKF state and trajectory.
 */
class RelativeOdomPropagator
{
public:
    using Matrix15 = Eigen::Matrix<double, 15, 15>;
    using Matrix21 = Eigen::Matrix<double, 21, 21>;
    using Matrix9 = Eigen::Matrix<double, 9, 9>;
    using Matrix15x9 = Eigen::Matrix<double, 15, 9>;

    struct PriorCapConfig
    {
        double max_vel_sigma_mps = 0.20;
        double max_bg_sigma_rps = 0.03;
        double max_ba_sigma_mps2 = 0.15;
    };

    RelativeOdomPropagator() = default;

    void clear();

    bool isInitialized() const noexcept { return initialized_; }
    double anchorStamp() const noexcept { return anchor_stamp_; }
    double accumulatedDt() const noexcept { return accumulated_dt_; }
    std::uint64_t imuSteps() const noexcept { return imu_steps_; }
    std::uint64_t lidarUpdates() const noexcept { return lidar_updates_; }
    const Matrix15& covariance15() const noexcept { return sigma_15_; }
    const Matrix21& covariance21() const noexcept { return sigma_21_; }
    bool stochasticCloningEnabled() const noexcept { return use_stochastic_cloning_; }
    void setStochasticCloningEnabled(bool en) noexcept { use_stochastic_cloning_ = en; }
    const Eigen::Isometry3d& effectiveStartPoseLidar() const noexcept
    {
        return effective_start_pose_lidar_;
    }

    /**
     * @brief Extracts the 9x9 [vel(12..14), bg(15..17), ba(18..20)] block from an IKFoM
     *        state covariance matrix (>= 21x21) without coupling headers to esekfom.
     */
    template <typename Derived>
    static Matrix9 extractVbPrior(const Eigen::MatrixBase<Derived>& P_full)
    {
        if(P_full.rows() < 21 || P_full.cols() < 21)
        {
            return Matrix9::Zero();
        }
        Matrix9 P_vb = P_full.template block<9, 9>(12, 12).template cast<double>();
        P_vb = (0.5 * (P_vb + P_vb.transpose())).eval();
        return P_vb.allFinite() ? P_vb : Matrix9::Zero();
    }

    /**
     * @brief M1.5 (v0.7.0): Extracts the full 15x15 [pos(0..2), rot_W(3..5), vel(12..14),
     *        bg(15..17), ba(18..20)] prior covariance from IKFoM state layout (skipping
     *        extrinsic indices 6..11) and transforms rot_I -> rot_W via R_wi.
     */
    template <typename Derived>
    static Matrix15 extractFull15Prior(const Eigen::MatrixBase<Derived>& P_full,
                                       const Eigen::Matrix3d& R_wi)
    {
        if(P_full.rows() < 21 || P_full.cols() < 21 || !isRotation(R_wi))
        {
            return Matrix15::Zero();
        }
        Matrix15 P15 = Matrix15::Zero();
        P15.topLeftCorner<6, 6>() = P_full.template block<6, 6>(0, 0).template cast<double>();
        P15.topRightCorner<6, 9>() = P_full.template block<6, 9>(0, 12).template cast<double>();
        P15.bottomLeftCorner<9, 6>() = P_full.template block<9, 6>(12, 0).template cast<double>();
        P15.bottomRightCorner<9, 9>() = P_full.template block<9, 9>(12, 12).template cast<double>();
        Matrix15 T = Matrix15::Identity();
        T.block<3, 3>(3, 3) = R_wi;
        P15 = T * P15 * T.transpose();
        P15 = (0.5 * (P15 + P15.transpose())).eval();
        return P15.allFinite() ? P15 : Matrix15::Zero();
    }

    /**
     * @brief Resets relative pose covariance to zero at keyframe anchor t_a while seeding
     *        velocity and IMU bias covariance (including cross-correlations) from P_vb_world.
     */
    void resetAtKeyframe(double stamp,
                         const Eigen::Isometry3d& anchor_pose_lidar,
                         const Matrix9& P_vb_world);

    void resetAtKeyframe(double stamp,
                         const Eigen::Isometry3d& anchor_pose_lidar,
                         const Matrix9& P_vb_world,
                         const PriorCapConfig& cap);

    /**
     * @brief M1.5 (v0.7.0) 21-DoF stochastic-cloning reset: preserves full [pose, v, bg, ba]
     *        anchor cross-correlations and initializes strictly PSD segment-internal recursion.
     */
    void resetAtKeyframeFull(double stamp,
                             const Eigen::Isometry3d& anchor_pose_lidar,
                             const Eigen::Matrix3d& R_wi_anchor,
                             const Matrix15& P_15_world);

    void resetAtKeyframeFull(double stamp,
                             const Eigen::Isometry3d& anchor_pose_lidar,
                             const Eigen::Matrix3d& R_wi_anchor,
                             const Matrix15& P_15_world,
                             const PriorCapConfig& cap);

    /**
     * @brief Discrete IMU propagation step matching esekfom::predict noise convention:
     *        Sigma^- = F * Sigma^+ * F^T + (dt * f_w) * diag(Q) * (dt * f_w)^T.
     */
    void propagateImuStep(double dt,
                          const Eigen::Matrix3d& R_wi,
                          const Eigen::Vector3d& acc_imu_minus_ba,
                          const Eigen::Vector3d& cov_gyr,
                          const Eigen::Vector3d& cov_acc,
                          const Eigen::Vector3d& cov_bg,
                          const Eigen::Vector3d& cov_ba);

    struct SphericalPatchIndex
    {
        int az = 0; // bits 0..7
        int el = 0; // bits 8..15
        int r = 0;  // bits 16..23
    };

    /**
     * @brief Authoritative spherical-frustum macro-patch index computation (N01 single source of truth).
     */
    static SphericalPatchIndex sphericalPatchIndex(double x,
                                                   double y,
                                                   double z,
                                                   int azimuth_bins = 10,
                                                   int elevation_bins = 6,
                                                   double range_base_m = 0.0) noexcept;

    static std::uint32_t encodeSphericalPatchKey(const SphericalPatchIndex& idx) noexcept;

    static SphericalPatchIndex decodeSphericalPatchKey(std::uint32_t key) noexcept;

    /**
     * @brief Returns linear bit index [0, az_n * el_n - 1] for range-invariant spherical patches.
     */
    static int sphericalPatchBitIndex(double x,
                                      double y,
                                      double z,
                                      int azimuth_bins = 10,
                                      int elevation_bins = 6) noexcept;

    /**
     * @brief Counts occupied spherical-frustum macro-patches (azimuth sweep sector x elevation
     *        band x octave range shell) among matched body-frame LiDAR points.
     */
    static int countSphericalPatches(const std::vector<Eigen::Vector3d>& points_body,
                                     int azimuth_bins = 10,
                                     int elevation_bins = 6,
                                     double range_base_m = 0.0);

    static std::uint32_t sphericalPatchKey(double x,
                                           double y,
                                           double z,
                                           int azimuth_bins = 10,
                                           int elevation_bins = 6,
                                           double range_base_m = 0.0) noexcept;

    std::uint64_t priorFallbackHits() const noexcept { return prior_fallback_hits_; }
    std::uint64_t priorCapHits() const noexcept { return prior_cap_hits_; }

    /**
     * @brief Converts hShareModel's G_pose (columns [world_pos(3), imu_local_rot(3)]) and
     *        empirical point-to-plane residual statistics into a weight-invariant 6x6 Fisher
     *        information matrix in world-anchored relative coordinates [dp_rel_W, dtheta_rel_W].
     */
    static Matrix6 computeEmpiricalBayesFisherWorld(
        const Matrix6& G_pose_world_pos_imu_rot,
        const Eigen::Matrix3d& R_wi,
        int matched_points,
        int occupied_patches,
        double weighted_residual_sq_sum,
        double weight_sq_sum,
        double min_point_rms_m = 0.015);

    /**
     * @brief Rank-deficient-safe Joseph-form Kalman/information update on the top-left 6x6
     *        pose block [dp_rel_W, dtheta_rel_W]. For any direction u with H u = 0, direct
     *        measurement Fisher information vanishes (u^T H^T R^{-1} H u = 0); however, if
     *        prior cross-correlations P^-_{u, perp} are non-zero, the Kalman update can still
     *        indirectly modify the posterior variance along u.
     */
    void updateLidarFisher(const Matrix6& I_lidar_world);

    /**
     * @brief Prepends an unaccepted/merged keyframe interval covariance across a dropped
     *        intermediate keyframe candidate using exact SE(3) right-Adjoint transport.
     */
    void prependDroppedInterval(const Matrix6& older_cov_lidar,
                                const Eigen::Isometry3d& older_start_pose_lidar,
                                const Eigen::Isometry3d& older_end_pose_lidar);

    /**
     * @brief M1.5 (v0.7.0): Associatively prepends a dropped interval preserving shared
     *        velocity and IMU bias cross-correlations (zero bias double-counting).
     */
    void prependDroppedIntervalCorrelated(const CorrelatedOdomSummary& older_summary);

    /**
     * @brief Maps the propagated relative error covariance to GTSAM right-local LiDAR Pose3
     *        tangent coordinates [rotation_LiDAR, translation_LiDAR] at current_pose_lidar.
     */
    bool terminalLidarRightCovariance(const Eigen::Matrix3d& R_wi_end,
                                      const Eigen::Isometry3d& imu_T_lidar,
                                      const Eigen::Isometry3d& current_pose_lidar,
                                      Matrix6& out_cov_lidar) const;

    /**
     * @brief M1.5 (v0.7.0): Exports the strictly PSD associative CorrelatedOdomSummary
     *        in LiDAR right-local tangent coordinates [rot_L, trans_L] + [dv_W, dbg, dba].
     */
    bool terminalCorrelatedSummary(const Eigen::Matrix3d& R_wi_end,
                                   const Eigen::Isometry3d& imu_T_lidar,
                                   const Eigen::Isometry3d& current_pose_lidar,
                                   CorrelatedOdomSummary& out_summary) const;

private:
    bool initialized_ = false;
    bool use_stochastic_cloning_ = false;
    double anchor_stamp_ = 0.0;
    double accumulated_dt_ = 0.0;
    std::uint64_t imu_steps_ = 0;
    std::uint64_t lidar_updates_ = 0;
    Eigen::Isometry3d effective_start_pose_lidar_ = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d anchor_pose_lidar_ = Eigen::Isometry3d::Identity();
    Eigen::Matrix3d anchor_R_wi_ = Eigen::Matrix3d::Identity();
    Matrix9 anchor_P_vb_ = Matrix9::Zero();
    bool has_prefix_cov_ = false;
    Matrix6 prefix_cov_lidar_ = Matrix6::Zero();
    CorrelatedOdomSummary prefix_summary_;
    Matrix15 sigma_15_ = Matrix15::Zero();
    Matrix21 sigma_21_ = Matrix21::Zero();
    // M1.5 strictly PSD segment-internal recursion: d(x_k - x_a) = M_vb_15_ * z_a + eps_int
    Matrix15x9 M_vb_15_ = Matrix15x9::Zero();
    Matrix15 Q_int_15_ = Matrix15::Zero();
    std::uint64_t prior_fallback_hits_ = 0;
    std::uint64_t prior_cap_hits_ = 0;
};

} // namespace pgo

#endif // FAST_LIO_RELATIVE_ODOM_PROPAGATOR_HPP
