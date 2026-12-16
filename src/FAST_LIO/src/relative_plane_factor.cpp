#include "relative_plane_factor.hpp"
#include "structural_priors.hpp"

#include <gtsam/linear/LossFunctions.h>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace pgo
{
namespace
{

Eigen::Matrix3d safeSpdInverse3(const Eigen::Matrix3d& cov)
{
    Eigen::Matrix3d sym = 0.5 * (cov + cov.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(sym);
    if(eig.info() != Eigen::Success || !sym.allFinite())
        return Eigen::Matrix3d::Identity() * 100.0;
    Eigen::Vector3d inv_vals = Eigen::Vector3d::Zero();
    for(int i = 0; i < 3; ++i)
    {
        const double v = std::max(1e-10, eig.eigenvalues()(i));
        inv_vals(i) = 1.0 / v;
    }
    Eigen::Matrix3d inv = eig.eigenvectors() * inv_vals.asDiagonal() * eig.eigenvectors().transpose();
    return 0.5 * (inv + inv.transpose());
}

} // namespace

gtsam::SharedNoiseModel RelativePlaneFactor::makeUnitNoise(const double dcs_c)
{
    const gtsam::SharedNoiseModel unit = gtsam::noiseModel::Unit::Create(3);
    if(std::isfinite(dcs_c) && dcs_c > 0.0)
    {
        return gtsam::noiseModel::Robust::Create(
            gtsam::noiseModel::mEstimator::DCS::Create(dcs_c),
            unit);
    }
    return unit;
}

RelativePlaneFactor::RelativePlaneFactor(
    const gtsam::Key pose_a_key,
    const gtsam::Key pose_b_key,
    const gtsam::OrientedPlane3& plane_a,
    const Eigen::Matrix3d& cov_a_tangent,
    const gtsam::OrientedPlane3& plane_b,
    const Eigen::Matrix3d& cov_b_tangent,
    const double dcs_c)
    : Base(makeUnitNoise(dcs_c), pose_a_key, pose_b_key),
      plane_a_(plane_a),
      plane_b_(plane_b),
      cov_a_(0.5 * (cov_a_tangent + cov_a_tangent.transpose())),
      cov_b_(0.5 * (cov_b_tangent + cov_b_tangent.transpose())),
      dcs_c_(dcs_c)
{
}

gtsam::Vector RelativePlaneFactor::evaluateError(
    const gtsam::Pose3& w_T_a,
    const gtsam::Pose3& w_T_b,
    boost::optional<gtsam::Matrix&> H1,
    boost::optional<gtsam::Matrix&> H2) const
{
    gtsam::Matrix66 aTb_H_a, aTb_H_b;
    const bool need_pose_jac = static_cast<bool>(H1) || static_cast<bool>(H2);
    const gtsam::Pose3 a_T_b = w_T_a.between(
        w_T_b,
        need_pose_jac ? &aTb_H_a : nullptr,
        need_pose_jac ? &aTb_H_b : nullptr);

    gtsam::Matrix33 pred_H_pa;
    gtsam::Matrix36 pred_H_aTb;
    const gtsam::OrientedPlane3 pred_b = plane_a_.transform(
        a_T_b,
        &pred_H_pa,
        need_pose_jac ? &pred_H_aTb : nullptr);

    // Degenerate orthogonal normals guard
    if(pred_b.normal().unitVector().dot(plane_b_.normal().unitVector()) < 0.1)
    {
        if(H1) *H1 = gtsam::Matrix::Zero(3, 6);
        if(H2) *H2 = gtsam::Matrix::Zero(3, 6);
        return gtsam::Vector3(5.0, 5.0, 5.0);
    }

    gtsam::Matrix33 err_H_pred;
    const gtsam::Vector3 err = pred_b.errorVector(plane_b_, err_H_pred);

    gtsam::Matrix33 err_H_meas_a = gtsam::Matrix33::Identity();
    (void)plane_a_.errorVector(plane_a_, boost::none, err_H_meas_a);
    const Eigen::Matrix3d J_pa = err_H_pred * pred_H_pa * err_H_meas_a.inverse();
    Eigen::Matrix3d Sigma_obs = J_pa * cov_a_ * J_pa.transpose() + cov_b_;
    Sigma_obs = 0.5 * (Sigma_obs + Sigma_obs.transpose());
    Sigma_obs.diagonal().array() += 1e-10;

    Eigen::LLT<Eigen::Matrix3d> llt(Sigma_obs);
    Eigen::Matrix3d L_inv = Eigen::Matrix3d::Identity() * 10.0;
    if(llt.info() == Eigen::Success)
    {
        L_inv = llt.matrixL().solve(Eigen::Matrix3d::Identity());
    }
    else
    {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(Sigma_obs);
        if(eig.info() == Eigen::Success)
        {
            Eigen::Vector3d inv_sqrt;
            for(int i = 0; i < 3; ++i)
                inv_sqrt(i) = 1.0 / std::sqrt(std::max(1e-10, eig.eigenvalues()(i)));
            L_inv = inv_sqrt.asDiagonal() * eig.eigenvectors().transpose();
        }
    }

    if(H1 || H2)
    {
        const Eigen::Matrix<double, 3, 6> J_rel = L_inv * (err_H_pred * pred_H_aTb);
        if(H1) *H1 = J_rel * aTb_H_a;
        if(H2) *H2 = J_rel * aTb_H_b;
    }
    return L_inv * err;
}

gtsam::NonlinearFactor::shared_ptr RelativePlaneFactor::clone() const
{
    return boost::static_pointer_cast<gtsam::NonlinearFactor>(
        gtsam::NonlinearFactor::shared_ptr(new RelativePlaneFactor(*this)));
}

bool RelativePlaneFactor::equals(const gtsam::NonlinearFactor& other, const double tol) const
{
    const auto* rhs = dynamic_cast<const RelativePlaneFactor*>(&other);
    return rhs && Base::equals(other, tol) &&
           plane_a_.equals(rhs->plane_a_, tol) &&
           plane_b_.equals(rhs->plane_b_, tol) &&
           cov_a_.isApprox(rhs->cov_a_, tol) &&
           cov_b_.isApprox(rhs->cov_b_, tol) &&
           std::abs(dcs_c_ - rhs->dcs_c_) <= tol;
}

SmartPlaneTrackFactor::SmartPlaneTrackFactor(
    const gtsam::KeyVector& pose_keys,
    const std::vector<SmartPlaneObs>& observations)
    : Base(pose_keys), obs_(observations)
{
}

gtsam::OrientedPlane3 SmartPlaneTrackFactor::solveBestWorldPlane(const gtsam::Values& c) const
{
    const std::size_t M = std::min(keys_.size(), obs_.size());
    if(M == 0)
        return gtsam::OrientedPlane3();

    std::size_t first_idx = M;
    for(std::size_t j = 0; j < M; ++j)
    {
        if(c.exists(keys_[j]))
        {
            first_idx = j;
            break;
        }
    }
    if(first_idx >= M)
        return obs_.front().measured_plane;

    const gtsam::Pose3 w_T_0 = c.at<gtsam::Pose3>(keys_[first_idx]);
    Eigen::Isometry3d w_T_0_iso = Eigen::Isometry3d::Identity();
    w_T_0_iso.matrix() = w_T_0.matrix();
    gtsam::OrientedPlane3 p_w = localPlaneToWorld(
        w_T_0_iso,
        obs_[first_idx].measured_plane.normal().unitVector(),
        obs_[first_idx].measured_plane.distance());

    // Precompute inverse covariances
    std::vector<Eigen::Matrix3d> info_mats(M);
    for(std::size_t j = 0; j < M; ++j)
        info_mats[j] = safeSpdInverse3(obs_[j].cov_tangent);

    for(int iter = 0; iter < 4; ++iter)
    {
        Eigen::Matrix3d H_pp = Eigen::Matrix3d::Zero();
        Eigen::Vector3d g_p = Eigen::Vector3d::Zero();
        for(std::size_t j = 0; j < M; ++j)
        {
            if(!c.exists(keys_[j]))
                continue;
            const gtsam::Pose3 w_T_j = c.at<gtsam::Pose3>(keys_[j]);
            gtsam::Matrix33 pred_H_pw;
            const gtsam::OrientedPlane3 pred_j = p_w.transform(w_T_j, pred_H_pw, boost::none);
            if(pred_j.normal().unitVector().dot(obs_[j].measured_plane.normal().unitVector()) < 0.2)
                continue;
            gtsam::Matrix33 err_H_pred;
            const gtsam::Vector3 e_j = pred_j.errorVector(obs_[j].measured_plane, err_H_pred);
            double w = 1.0;
            if(std::isfinite(obs_[j].robust_dcs_c) && obs_[j].robust_dcs_c > 0.0)
            {
                const double r2 = e_j.dot(info_mats[j] * e_j);
                const gtsam::noiseModel::mEstimator::DCS dcs(obs_[j].robust_dcs_c);
                w = std::clamp(dcs.weight(std::sqrt(std::max(0.0, r2))), 1e-4, 1.0);
            }
            const Eigen::Matrix3d E_j = err_H_pred * pred_H_pw;
            const Eigen::Matrix3d Omega_j = w * info_mats[j];
            H_pp.noalias() += E_j.transpose() * Omega_j * E_j;
            g_p.noalias() += E_j.transpose() * Omega_j * e_j;
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(0.5 * (H_pp + H_pp.transpose()));
        if(eig.info() != Eigen::Success || eig.eigenvalues().maxCoeff() <= 1e-10)
            break;
        Eigen::Vector3d inv_vals = Eigen::Vector3d::Zero();
        const double cut = std::max(1e-10, eig.eigenvalues().maxCoeff() * 1e-10);
        for(int k = 0; k < 3; ++k)
            if(eig.eigenvalues()(k) > cut)
                inv_vals(k) = 1.0 / eig.eigenvalues()(k);
        const Eigen::Vector3d dp = -(eig.eigenvectors() * inv_vals.asDiagonal() *
                                     eig.eigenvectors().transpose()) * g_p;
        if(!dp.allFinite() || dp.norm() < 1e-9)
            break;
        p_w = p_w.retract(dp);
    }
    return p_w;
}

double SmartPlaneTrackFactor::error(const gtsam::Values& c) const
{
    const std::size_t M = std::min(keys_.size(), obs_.size());
    if(M < 2)
        return 0.0;
    for(std::size_t j = 0; j < M; ++j)
    {
        if(!c.exists(keys_[j]))
            return 0.0;
    }

    const gtsam::OrientedPlane3 p_w = solveBestWorldPlane(c);
    double total = 0.0;
    for(std::size_t j = 0; j < M; ++j)
    {
        const gtsam::Pose3 w_T_j = c.at<gtsam::Pose3>(keys_[j]);
        const gtsam::OrientedPlane3 pred_j = p_w.transform(w_T_j);
        if(pred_j.normal().unitVector().dot(obs_[j].measured_plane.normal().unitVector()) < 0.2)
        {
            total += 25.0;
            continue;
        }
        const gtsam::Vector3 e_j = pred_j.errorVector(obs_[j].measured_plane);
        const Eigen::Matrix3d Omega_j = safeSpdInverse3(obs_[j].cov_tangent);
        const double r = std::sqrt(std::max(0.0, e_j.dot(Omega_j * e_j)));
        if(std::isfinite(obs_[j].robust_dcs_c) && obs_[j].robust_dcs_c > 0.0)
        {
            const gtsam::noiseModel::mEstimator::DCS dcs(obs_[j].robust_dcs_c);
            total += dcs.loss(r);
        }
        else
        {
            total += 0.5 * r * r;
        }
    }
    return total;
}

bool SmartPlaneTrackFactor::computeSchurSystem(
    const gtsam::Values& c,
    std::vector<gtsam::Matrix>& Gs_upper,
    std::vector<gtsam::Vector>& gs,
    double& f_const,
    Eigen::MatrixXd* dense_delta_S) const
{
    const std::size_t M = std::min(keys_.size(), obs_.size());
    Gs_upper.clear();
    gs.clear();
    f_const = 0.0;
    if(dense_delta_S)
        dense_delta_S->resize(0, 0);

    if(M < 2)
        return false;
    for(std::size_t j = 0; j < M; ++j)
    {
        if(!c.exists(keys_[j]))
            return false;
    }

    const gtsam::OrientedPlane3 p_w = solveBestWorldPlane(c);

    std::vector<Eigen::Matrix<double, 3, 6>> F(M, Eigen::Matrix<double, 3, 6>::Zero());
    std::vector<Eigen::Matrix3d> Omega(M, Eigen::Matrix3d::Zero());
    std::vector<Eigen::Matrix<double, 6, 6>> A_diag(M, Eigen::Matrix<double, 6, 6>::Zero());
    std::vector<Eigen::Matrix<double, 6, 3>> B_cols(M, Eigen::Matrix<double, 6, 3>::Zero());
    std::vector<Eigen::Matrix<double, 6, 1>> g_x(M, Eigen::Matrix<double, 6, 1>::Zero());
    Eigen::Matrix3d C = Eigen::Matrix3d::Zero();
    Eigen::Vector3d g_p = Eigen::Vector3d::Zero();
    double f0 = 0.0;

    for(std::size_t j = 0; j < M; ++j)
    {
        const gtsam::Pose3 w_T_j = c.at<gtsam::Pose3>(keys_[j]);
        gtsam::Matrix33 pred_H_pw;
        gtsam::Matrix36 pred_H_wj;
        const gtsam::OrientedPlane3 pred_j = p_w.transform(w_T_j, pred_H_pw, pred_H_wj);
        if(pred_j.normal().unitVector().dot(obs_[j].measured_plane.normal().unitVector()) < 0.2)
            continue;

        gtsam::Matrix33 err_H_pred;
        const gtsam::Vector3 e_j = pred_j.errorVector(obs_[j].measured_plane, err_H_pred);
        const Eigen::Matrix3d info_j = safeSpdInverse3(obs_[j].cov_tangent);
        double w = 1.0;
        if(std::isfinite(obs_[j].robust_dcs_c) && obs_[j].robust_dcs_c > 0.0)
        {
            const double r2 = e_j.dot(info_j * e_j);
            const gtsam::noiseModel::mEstimator::DCS dcs(obs_[j].robust_dcs_c);
            w = std::clamp(dcs.weight(std::sqrt(std::max(0.0, r2))), 1e-4, 1.0);
        }

        const Eigen::Matrix3d E_j = err_H_pred * pred_H_pw;
        const Eigen::Matrix<double, 3, 6> F_j = err_H_pred * pred_H_wj;
        const Eigen::Matrix3d Om_j = w * info_j;

        F[j] = F_j;
        Omega[j] = Om_j;
        A_diag[j] = F_j.transpose() * Om_j * F_j;
        B_cols[j] = F_j.transpose() * Om_j * E_j;
        g_x[j] = -(F_j.transpose() * Om_j * e_j);
        C.noalias() += E_j.transpose() * Om_j * E_j;
        g_p.noalias() -= E_j.transpose() * Om_j * e_j;
        f0 += e_j.dot(Om_j * e_j);
    }

    C = 0.5 * (C + C.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_c(C);
    Eigen::Matrix3d C_pinv = Eigen::Matrix3d::Zero();
    if(eig_c.info() == Eigen::Success && eig_c.eigenvalues().maxCoeff() > 1e-12)
    {
        const double cut = std::max(1e-12, eig_c.eigenvalues().maxCoeff() * 1e-12);
        Eigen::Vector3d inv_c = Eigen::Vector3d::Zero();
        for(int k = 0; k < 3; ++k)
            if(eig_c.eigenvalues()(k) > cut)
                inv_c(k) = 1.0 / eig_c.eigenvalues()(k);
        C_pinv = eig_c.eigenvectors() * inv_c.asDiagonal() * eig_c.eigenvectors().transpose();
    }

    Gs_upper.reserve(M * (M + 1) / 2);
    gs.reserve(M);
    if(dense_delta_S)
        dense_delta_S->setZero(static_cast<Eigen::Index>(6 * M), static_cast<Eigen::Index>(6 * M));

    for(std::size_t a = 0; a < M; ++a)
    {
        gs.emplace_back(g_x[a] - B_cols[a] * (C_pinv * g_p));
        for(std::size_t b = a; b < M; ++b)
        {
            Eigen::Matrix<double, 6, 6> G_ab = -B_cols[a] * C_pinv * B_cols[b].transpose();
            if(a == b)
            {
                G_ab += A_diag[a];
                G_ab = 0.5 * (G_ab + G_ab.transpose());
            }
            Gs_upper.emplace_back(G_ab);
            if(dense_delta_S)
            {
                dense_delta_S->block<6, 6>(static_cast<Eigen::Index>(6 * a),
                                           static_cast<Eigen::Index>(6 * b)) = G_ab;
                if(a != b)
                {
                    dense_delta_S->block<6, 6>(static_cast<Eigen::Index>(6 * b),
                                               static_cast<Eigen::Index>(6 * a)) = G_ab.transpose();
                }
            }
        }
    }
    f_const = std::max(0.0, f0 - g_p.dot(C_pinv * g_p));
    return true;
}

double SmartPlaneTrackFactor::schurInformationTrace(const gtsam::Values& c) const
{
    std::vector<gtsam::Matrix> Gs;
    std::vector<gtsam::Vector> gs;
    double f = 0.0;
    if(!computeSchurSystem(c, Gs, gs, f))
        return 0.0;
    const std::size_t M = gs.size();
    double tr = 0.0;
    std::size_t idx = 0;
    for(std::size_t a = 0; a < M; ++a)
    {
        tr += Gs[idx].trace();
        idx += (M - a);
    }
    return std::max(0.0, tr);
}

boost::shared_ptr<gtsam::GaussianFactor> SmartPlaneTrackFactor::linearize(const gtsam::Values& c) const
{
    std::vector<gtsam::Matrix> Gs;
    std::vector<gtsam::Vector> gs;
    double f = 0.0;
    if(!computeSchurSystem(c, Gs, gs, f))
    {
        const std::size_t M = keys_.size();
        std::vector<gtsam::Matrix> zero_Gs(M * (M + 1) / 2, gtsam::Matrix66::Zero());
        std::vector<gtsam::Vector> zero_gs(M, gtsam::Vector6::Zero());
        return boost::make_shared<gtsam::HessianFactor>(keys_, zero_Gs, zero_gs, 0.0);
    }
    return boost::make_shared<gtsam::HessianFactor>(keys_, Gs, gs, f);
}

gtsam::NonlinearFactor::shared_ptr SmartPlaneTrackFactor::clone() const
{
    return boost::static_pointer_cast<gtsam::NonlinearFactor>(
        gtsam::NonlinearFactor::shared_ptr(new SmartPlaneTrackFactor(*this)));
}

bool SmartPlaneTrackFactor::equals(const gtsam::NonlinearFactor& f, const double tol) const
{
    const auto* rhs = dynamic_cast<const SmartPlaneTrackFactor*>(&f);
    if(!rhs || !Base::equals(f, tol) || obs_.size() != rhs->obs_.size())
        return false;
    for(std::size_t i = 0; i < obs_.size(); ++i)
    {
        if(!obs_[i].measured_plane.equals(rhs->obs_[i].measured_plane, tol) ||
           !obs_[i].cov_tangent.isApprox(rhs->obs_[i].cov_tangent, tol) ||
           std::abs(obs_[i].robust_dcs_c - rhs->obs_[i].robust_dcs_c) > tol)
        {
            return false;
        }
    }
    return true;
}

void SmartPlaneTrackFactor::print(
    const std::string& s,
    const gtsam::KeyFormatter& keyFormatter) const
{
    std::cout << s << "SmartPlaneTrackFactor(poses=" << keys_.size() << "):";
    for(const auto k : keys_)
        std::cout << " " << keyFormatter(k);
    std::cout << std::endl;
}

} // namespace pgo
