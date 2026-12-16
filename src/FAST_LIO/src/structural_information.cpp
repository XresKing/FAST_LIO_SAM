#include "structural_information.hpp"
#include "structural_priors.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace pgo
{

double SchurGainResult::varianceReductionRatio(const Eigen::VectorXd& u) const
{
    if(!valid || u.size() != H_xx_0.rows() || u.norm() < 1e-12)
        return 1.0;
    const double base = u.dot(H_xx_0 * u);
    const double gain = u.dot(delta_S * u);
    if(base <= 1e-15)
    {
        return (gain > 1e-15) ? std::numeric_limits<double>::infinity() : 1.0;
    }
    return 1.0 + std::max(0.0, gain) / base;
}

Matrix6 lidarRightToImuJacobian(const Eigen::Isometry3d& imu_T_lidar)
{
    Matrix6 result = Matrix6::Zero();
    const Eigen::Matrix3d R_il = imu_T_lidar.linear();
    result.topLeftCorner<3, 3>() = skew(imu_T_lidar.translation()) * R_il;
    result.topRightCorner<3, 3>() = R_il;
    result.bottomLeftCorner<3, 3>() = R_il;
    return result;
}

Matrix6 transformInfoImuToLidarRight(const Matrix6& info_imu, const Eigen::Isometry3d& imu_T_lidar)
{
    if(!info_imu.allFinite() || !isRotation(imu_T_lidar.linear()) ||
       !imu_T_lidar.translation().allFinite())
    {
        return Matrix6::Zero();
    }
    const Matrix6 J_il = lidarRightToImuJacobian(imu_T_lidar);
    Matrix6 out = J_il.transpose() * info_imu * J_il;
    return 0.5 * (out + out.transpose());
}

Matrix6 computePointPlaneStructuralHessian(
    const std::vector<Eigen::Vector3d>& points_lidar,
    const std::vector<Eigen::Vector3d>& normals_lidar,
    const std::vector<double>& sigmas)
{
    Matrix6 H = Matrix6::Zero();
    const std::size_t n = std::min(points_lidar.size(), normals_lidar.size());
    for(std::size_t i = 0; i < n; ++i)
    {
        const double nr = normals_lidar[i].norm();
        if(!points_lidar[i].allFinite() || !normals_lidar[i].allFinite() || nr < 1e-9)
            continue;
        const Eigen::Vector3d ni = normals_lidar[i] / nr;
        const Eigen::Vector3d& pi = points_lidar[i];
        const double sigma = (i < sigmas.size() && std::isfinite(sigmas[i]) && sigmas[i] > 1e-9)
            ? sigmas[i]
            : 1.0;
        const double w = 1.0 / (sigma * sigma);

        Eigen::Matrix<double, 6, 1> J;
        J.head<3>() = pi.cross(ni);
        J.tail<3>() = ni;
        H.noalias() += w * (J * J.transpose());
    }
    return 0.5 * (H + H.transpose());
}

Matrix6 computePlaneObservationHessian(
    const gtsam::OrientedPlane3& plane_lidar,
    const Eigen::Matrix3d& cov_tangent)
{
    Eigen::Matrix3d sym_cov = 0.5 * (cov_tangent + cov_tangent.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(sym_cov);
    if(eig.info() != Eigen::Success || !sym_cov.allFinite())
        return Matrix6::Zero();

    Eigen::Matrix3d info_p = Eigen::Matrix3d::Zero();
    for(int i = 0; i < 3; ++i)
    {
        if(eig.eigenvalues()(i) > 1e-12)
        {
            const Eigen::Vector3d v = eig.eigenvectors().col(i);
            info_p.noalias() += (1.0 / eig.eigenvalues()(i)) * (v * v.transpose());
        }
    }

    gtsam::Matrix36 Hr = gtsam::Matrix36::Zero();
    (void)plane_lidar.transform(gtsam::Pose3(), boost::none, Hr);
    gtsam::Matrix33 err_H_pred = gtsam::Matrix33::Identity();
    (void)plane_lidar.errorVector(plane_lidar, err_H_pred, boost::none);
    const Eigen::Matrix<double, 3, 6> F = err_H_pred * Hr;
    Matrix6 H = F.transpose() * info_p * F;
    return 0.5 * (H + H.transpose());
}

Matrix6 computeCylinderSectionHessian(
    const Eigen::Vector3d& center_perp_lidar,
    const Eigen::Vector3d& axis_lidar,
    const double pos_sigma_m,
    const double dir_sigma_rad)
{
    const Eigen::Vector3d u = axis_lidar.norm() > 1e-9
        ? axis_lidar.normalized()
        : Eigen::Vector3d::UnitX();
    const Eigen::Matrix<double, 3, 2> B = buildPerpBasis(u);
    const double s_pos = std::max(1e-6, pos_sigma_m);
    const double s_dir = std::max(1e-6, dir_sigma_rad);
    const auto noise = gtsam::noiseModel::Diagonal::Sigmas(
        gtsam::Vector4(s_pos, s_pos, s_dir, s_dir));

    CylinderSectionFactor factor(
        gtsam::Symbol('x', 0),
        gtsam::Symbol('x', 1),
        center_perp_lidar,
        center_perp_lidar,
        u,
        B,
        noise);
    gtsam::Matrix H1, H2;
    (void)factor.evaluateError(gtsam::Pose3(), gtsam::Pose3(), H1, H2);

    Eigen::Vector4d inv_var(
        1.0 / (s_pos * s_pos),
        1.0 / (s_pos * s_pos),
        1.0 / (s_dir * s_dir),
        1.0 / (s_dir * s_dir));
    Matrix6 H = H2.transpose() * inv_var.asDiagonal() * H2;
    return 0.5 * (H + H.transpose());
}

Matrix6 computeGravityAttitudeHessian(
    const Eigen::Vector3d& gravity_dir_lidar,
    const double sigma_rad)
{
    Matrix6 H = Matrix6::Zero();
    if(!gravity_dir_lidar.allFinite() || gravity_dir_lidar.norm() < 1e-9 ||
       !std::isfinite(sigma_rad) || sigma_rad <= 1e-9)
    {
        return H;
    }
    const Eigen::Vector3d g = gravity_dir_lidar.normalized();
    const double w = 1.0 / (sigma_rad * sigma_rad);
    H.topLeftCorner<3, 3>() = w * (Eigen::Matrix3d::Identity() - g * g.transpose());
    return 0.5 * (H + H.transpose());
}

ObservabilityReport analyzeObservability(
    const Matrix6& H_struct,
    const double length_scale_m,
    const double null_tol)
{
    ObservabilityReport rep;
    const Matrix6 H_sym = 0.5 * (H_struct + H_struct.transpose());
    if(!H_sym.allFinite())
        return rep;

    const double L0 = std::max(1e-3, length_scale_m);
    Matrix6 inv_D = Matrix6::Identity();
    inv_D(0, 0) = 1.0 / L0;
    inv_D(1, 1) = 1.0 / L0;
    inv_D(2, 2) = 1.0 / L0;

    const Matrix6 H_norm = 0.5 * (inv_D * H_sym * inv_D + (inv_D * H_sym * inv_D).transpose());
    Eigen::SelfAdjointEigenSolver<Matrix6> eig(H_norm);
    if(eig.info() != Eigen::Success)
        return rep;

    rep.normalized_eigenvalues = eig.eigenvalues().cwiseMax(0.0);
    const double max_ev = rep.normalized_eigenvalues.maxCoeff();
    const double cutoff = std::max(null_tol, max_ev * 1e-8);

    std::vector<int> null_cols;
    for(int k = 0; k < 6; ++k)
    {
        Eigen::Matrix<double, 6, 1> v_phys = inv_D * eig.eigenvectors().col(k);
        const double vn = v_phys.norm();
        if(vn > 1e-12)
            v_phys /= vn;
        rep.normalized_eigenvectors.col(k) = v_phys;
        if(rep.normalized_eigenvalues(k) <= cutoff)
        {
            null_cols.push_back(k);
        }
    }

    rep.nullspace_dim = static_cast<int>(null_cols.size());
    rep.rank = 6 - rep.nullspace_dim;
    if(rep.nullspace_dim > 0)
    {
        Eigen::MatrixXd raw_null(6, rep.nullspace_dim);
        for(int j = 0; j < rep.nullspace_dim; ++j)
            raw_null.col(j) = inv_D * eig.eigenvectors().col(null_cols[j]);
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(raw_null, Eigen::ComputeThinU);
        rep.nullspace_basis = svd.matrixU().leftCols(rep.nullspace_dim);
    }
    if(rep.rank == 6 && rep.normalized_eigenvalues(0) > 1e-15)
    {
        rep.condition_number = max_ev / rep.normalized_eigenvalues(0);
    }

    // Subspace pure translation & pure rotation blocks
    const Eigen::Matrix3d H_vv = H_sym.bottomRightCorner<3, 3>();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_v(H_vv);
    if(eig_v.info() == Eigen::Success)
    {
        const double cut_v = std::max(null_tol, eig_v.eigenvalues().maxCoeff() * 1e-8);
        std::vector<Eigen::Vector3d> v_null;
        for(int k = 0; k < 3; ++k)
            if(eig_v.eigenvalues()(k) <= cut_v)
                v_null.push_back(eig_v.eigenvectors().col(k));
        rep.pure_trans_nullspace_dim = static_cast<int>(v_null.size());
        rep.pure_trans_nullspace.resize(3, rep.pure_trans_nullspace_dim);
        for(int j = 0; j < rep.pure_trans_nullspace_dim; ++j)
            rep.pure_trans_nullspace.col(j) = v_null[static_cast<std::size_t>(j)];
    }

    const Eigen::Matrix3d H_ww = H_sym.topLeftCorner<3, 3>();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_w(H_ww);
    if(eig_w.info() == Eigen::Success)
    {
        const double cut_w = std::max(null_tol * L0 * L0, eig_w.eigenvalues().maxCoeff() * 1e-8);
        std::vector<Eigen::Vector3d> w_null;
        for(int k = 0; k < 3; ++k)
            if(eig_w.eigenvalues()(k) <= cut_w)
                w_null.push_back(eig_w.eigenvectors().col(k));
        rep.pure_rot_nullspace_dim = static_cast<int>(w_null.size());
        rep.pure_rot_nullspace.resize(3, rep.pure_rot_nullspace_dim);
        for(int j = 0; j < rep.pure_rot_nullspace_dim; ++j)
            rep.pure_rot_nullspace.col(j) = w_null[static_cast<std::size_t>(j)];
    }
    return rep;
}

void TrajectoryObservabilityAccumulator::reset()
{
    steps_ = 0;
    has_prev_rot_ = false;
    prev_R_.setIdentity();
    cumulative_bend_rad_ = 0.0;
    H_struct_accum_.setZero();
    H_total_accum_.setZero();
}

void TrajectoryObservabilityAccumulator::addStep(
    const Eigen::Isometry3d& T_0k,
    const Matrix6& H_struct_local,
    const Matrix6& H_gravity_local)
{
    if(!T_0k.matrix().allFinite() || !H_struct_local.allFinite() || !H_gravity_local.allFinite())
        return;

    const Eigen::Matrix3d R_0k = T_0k.linear();
    if(has_prev_rot_)
    {
        const Eigen::AngleAxisd dR(prev_R_.transpose() * R_0k);
        cumulative_bend_rad_ += std::abs(dR.angle());
    }
    prev_R_ = R_0k;
    has_prev_rot_ = true;

    const gtsam::Pose3 pose_0k(gtsam::Rot3(R_0k), gtsam::Point3(T_0k.translation()));
    const Matrix6 Ad_k0 = pose_0k.inverse().AdjointMap();
    const Matrix6 Hs_0 = Ad_k0.transpose() * H_struct_local * Ad_k0;
    const Matrix6 Hg_0 = Ad_k0.transpose() * H_gravity_local * Ad_k0;

    H_struct_accum_ += 0.5 * (Hs_0 + Hs_0.transpose());
    H_total_accum_ += 0.5 * ((Hs_0 + Hg_0) + (Hs_0 + Hg_0).transpose());
    H_struct_accum_ = 0.5 * (H_struct_accum_ + H_struct_accum_.transpose());
    H_total_accum_ = 0.5 * (H_total_accum_ + H_total_accum_.transpose());
    ++steps_;
}

ObservabilityReport TrajectoryObservabilityAccumulator::analyzeStructuralOnly() const
{
    return analyzeObservability(H_struct_accum_, length_scale_m_, null_tol_);
}

ObservabilityReport TrajectoryObservabilityAccumulator::analyzeWithGravity() const
{
    return analyzeObservability(H_total_accum_, length_scale_m_, null_tol_);
}

SchurGainResult computeSchurStructuralGain(
    const Eigen::MatrixXd& H_xx_0,
    const Eigen::MatrixXd& A,
    const Eigen::MatrixXd& B,
    const Eigen::MatrixXd& C,
    const double pinv_tol)
{
    SchurGainResult res;
    const Eigen::Index nx = H_xx_0.rows();
    const Eigen::Index np = C.rows();
    if(nx <= 0 || np <= 0 || H_xx_0.cols() != nx || A.rows() != nx || A.cols() != nx ||
       B.rows() != nx || B.cols() != np || C.cols() != np)
    {
        return res;
    }

    const Eigen::MatrixXd H0_sym = 0.5 * (H_xx_0 + H_xx_0.transpose());
    const Eigen::MatrixXd A_sym = 0.5 * (A + A.transpose());
    const Eigen::MatrixXd C_sym = 0.5 * (C + C.transpose());

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig_c(C_sym);
    if(eig_c.info() != Eigen::Success)
        return res;

    const double cutoff_c = std::max(pinv_tol, eig_c.eigenvalues().maxCoeff() * 1e-12);
    Eigen::VectorXd inv_evals_c = Eigen::VectorXd::Zero(np);
    for(Eigen::Index i = 0; i < np; ++i)
    {
        if(eig_c.eigenvalues()(i) > cutoff_c)
            inv_evals_c(i) = 1.0 / eig_c.eigenvalues()(i);
    }
    const Eigen::MatrixXd C_pinv = eig_c.eigenvectors() * inv_evals_c.asDiagonal() * eig_c.eigenvectors().transpose();

    Eigen::MatrixXd delta_S = A_sym - B * C_pinv * B.transpose();
    delta_S = 0.5 * (delta_S + delta_S.transpose());

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig_ds(delta_S);
    if(eig_ds.info() != Eigen::Success)
        return res;
    res.min_delta_s_eigenvalue = eig_ds.eigenvalues().minCoeff();

    Eigen::MatrixXd S = H0_sym + delta_S;
    S = 0.5 * (S + S.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig_s(S);
    if(eig_s.info() != Eigen::Success)
        return res;
    const double cutoff_s = std::max(pinv_tol, eig_s.eigenvalues().maxCoeff() * 1e-10);
    int ker = 0;
    for(Eigen::Index i = 0; i < nx; ++i)
        if(eig_s.eigenvalues()(i) <= cutoff_s)
            ++ker;

    res.valid = true;
    res.kernel_dim = ker;
    res.H_xx_0 = H0_sym;
    res.delta_S = delta_S;
    res.S = S;
    return res;
}

Eigen::Matrix<double, 6, 1> computeAugmentedStructuralMu(
    const GeometrySnapshot& geometry,
    const Matrix6& delta_S_lidar)
{
    Eigen::Matrix<double, 6, 1> mu_out = Eigen::Matrix<double, 6, 1>::Zero();
    if(!geometry.valid || !geometry.information_imu.allFinite() ||
       !geometry.A_prior_imu.allFinite() || !delta_S_lidar.allFinite())
    {
        return mu_out;
    }

    const Matrix6 H_motion_L = transformInfoImuToLidarRight(geometry.information_imu, geometry.imu_T_lidar);
    const Matrix6 A_prior_L = transformInfoImuToLidarRight(geometry.A_prior_imu, geometry.imu_T_lidar);
    const Matrix6 delta_sym = 0.5 * (delta_S_lidar + delta_S_lidar.transpose());
    const Matrix6 S_L = 0.5 * ((H_motion_L + delta_sym) + (H_motion_L + delta_sym).transpose());

    Eigen::GeneralizedSelfAdjointEigenSolver<Matrix6> ges(S_L, A_prior_L);
    if(ges.info() == Eigen::Success && ges.eigenvalues().allFinite())
    {
        mu_out = ges.eigenvalues().cwiseMax(0.0);
        std::sort(mu_out.data(), mu_out.data() + 6);
    }
    return mu_out;
}

} // namespace pgo
