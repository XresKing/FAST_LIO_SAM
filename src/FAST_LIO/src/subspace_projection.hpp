#ifndef FAST_LIO_SUBSPACE_PROJECTION_HPP
#define FAST_LIO_SUBSPACE_PROJECTION_HPP

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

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
} // namespace degen

#endif // FAST_LIO_SUBSPACE_PROJECTION_HPP
