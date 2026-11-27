#ifndef FAST_LIO_PGO_MEASUREMENTS_HPP
#define FAST_LIO_PGO_MEASUREMENTS_HPP

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/src/Core/Matrix.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace pgo
{
using Matrix6 = Eigen::Matrix<double, 6, 6>;

struct CovarianceConfig
{
    bool enabled = false;
    double rotation_sigma = 0.01;
    double translation_sigma = 0.05;
    double lambda_floor = 0.04;
    double max_inflation = 25.0; // Variance multiplier, not standard deviation.

    bool valid() const
    {
        return std::isfinite(rotation_sigma) && rotation_sigma > 0.0 &&
               std::isfinite(translation_sigma) && translation_sigma > 0.0 &&
               std::isfinite(lambda_floor) && lambda_floor > 0.0 &&
               std::isfinite(max_inflation) && max_inflation >= 1.0;
    }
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
};

inline bool isRotation(const Eigen::Matrix3d& rotation)
{
    return rotation.allFinite() &&
           (rotation.transpose() * rotation).isApprox(Eigen::Matrix3d::Identity(), 1e-6) &&
           std::abs(rotation.determinant() - 1.0) < 1e-6;
}

inline Matrix6 baselineCovariance(const CovarianceConfig& config)
{
    const CovarianceConfig safe = config.valid() ? config : CovarianceConfig();
    Matrix6 result = Matrix6::Zero();
    result.diagonal().head<3>().setConstant(safe.rotation_sigma * safe.rotation_sigma);
    result.diagonal().tail<3>().setConstant(safe.translation_sigma * safe.translation_sigma);
    return result;
}

// Conservative, bounded envelope of directional noise adjustments. This is
// deliberately not an integrated or statistically independent odometry covariance.
struct IntervalCovariance
{
    std::uint64_t samples = 0;
    std::uint64_t invalid_samples = 0;
    std::uint64_t last_frame_id = 0;
    double start_stamp = 0.0;
    double end_stamp = 0.0;
    // [translation_world, rotation_world], both expressed at the IMU origin.
    Matrix6 extra_world = Matrix6::Zero();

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
        if(usable)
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
};

inline Eigen::Matrix3d skew(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d result;
    result << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
    return result;
}

// Right-local Pose3 tangent at the CURRENT endpoint, in [rotation, translation]
// order. dp_L = R_IL^T (dp_I - [t_IL]x dtheta_I).
inline Matrix6 imuToLidarJacobian(const Eigen::Isometry3d& imu_T_lidar)
{
    Matrix6 result = Matrix6::Zero();
    const Eigen::Matrix3d R_li = imu_T_lidar.linear().transpose();
    result.topRightCorner<3, 3>() = R_li;
    result.bottomLeftCorner<3, 3>() = R_li;
    result.bottomRightCorner<3, 3>() = -R_li * skew(imu_T_lidar.translation());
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
       !interval.extra_world.allFinite() || !isRotation(world_R_imu) ||
       !isRotation(imu_T_lidar.linear()) || !imu_T_lidar.translation().allFinite())
    {
        if(diagnostic_status && !config.enabled) *diagnostic_status = "baseline_disabled";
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
    double acc_norm_mean = 0.0;
    double acc_norm_std = 0.0;
    double gyr_norm_max = 0.0;
};
}

#endif