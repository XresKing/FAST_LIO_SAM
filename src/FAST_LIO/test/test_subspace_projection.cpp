#include <gtest/gtest.h>
#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include "use-ikfom.hpp"
#include "subspace_projection.hpp"

namespace
{
using EKF = esekfom::esekf<state_ikfom, 12, input_ikfom>;

struct PlanarFixture
{
    static constexpr int kPoints = 5;
    inline static bool use_projection = false;
    inline static Eigen::Vector3d normal{0.0, 0.0, 1.0};
    inline static double plane_offset = 0.25;

    static void hModel(state_ikfom& s, esekfom::dyn_share_datastruct<double>& data)
    {
        data.valid = true;
        data.h_x = Eigen::MatrixXd::Zero(kPoints, 12);
        data.h.resize(kPoints);
        const Eigen::Matrix3d R_wi = s.rot.toRotationMatrix();
        const Eigen::Vector3d C = R_wi.transpose() * normal;
        Eigen::Matrix<double, kPoints, 6> H_pose = Eigen::Matrix<double, kPoints, 6>::Zero();
        for(int i = 0; i < kPoints; ++i)
        {
            const Eigen::Vector3d p_body(static_cast<double>(i - 2), 0.5 * (i % 2), 0.0);
            const Eigen::Vector3d p_imu = s.offset_R_L_I * p_body + s.offset_T_L_I;
            const Eigen::Vector3d p_world = R_wi * p_imu + s.pos;
            const double pd2 = normal.dot(p_world) + plane_offset;
            const Eigen::Vector3d A = p_imu.cross(C);
            H_pose.block<1, 3>(i, 0) = normal.transpose();
            H_pose.block<1, 3>(i, 3) = A.transpose();
            data.h(i) = -pd2;
        }
        if(use_projection)
        {
            Eigen::Matrix<double, 6, 6> T = Eigen::Matrix<double, 6, 6>::Zero();
            T.topLeftCorner<3, 3>() = R_wi;
            T.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity() / 2.0;
            const Eigen::Matrix<double, 6, 6> A_geom = (H_pose * T).transpose() * (H_pose * T) / kPoints;
            const Eigen::Matrix3d A_tt = A_geom.topLeftCorner<3, 3>();
            const Eigen::Matrix3d A_rr = A_geom.bottomRightCorner<3, 3>();
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> st(A_tt);
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> sr(A_rr);
            const Eigen::Matrix<double, 6, 6> P_u = degen::buildPoseSoftProjector(
                st.eigenvalues(), st.eigenvectors(), sr.eigenvalues(), sr.eigenvectors(), R_wi, 0.05, 1e-3, 1e-3);
            data.h_x.leftCols<6>() = H_pose * P_u;
        }
        else
        {
            data.h_x.leftCols<6>() = H_pose;
        }
    }
};
} // namespace

TEST(SubspaceProjectionTest, SoftWeightDeadbandAndMonotonicity)
{
    const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d ev(1e-4, 0.05, 0.5);
    const Eigen::Matrix3d P = degen::buildSoftProjector3(ev, I, 0.05, 1e-3);
    EXPECT_DOUBLE_EQ(P(0, 0), 0.0);
    EXPECT_NEAR(P(1, 1), 0.5, 1e-12);
    EXPECT_NEAR(P(2, 2), 0.5 / 0.55, 1e-12);
}

TEST(SubspaceProjectionTest, SparsePlanarUpdatePreservesNullspaceAndSpd)
{
    EKF ekf;
    double limit[23];
    std::fill(limit, limit + 23, 0.001);
    ekf.init_dyn_share(get_f, df_dx, df_dw, PlanarFixture::hModel, 4, limit);
    state_ikfom init_x;
    ekf.change_x(init_x);
    EKF::cov P_prior = EKF::cov::Identity() * 0.04;
    P_prior(0, 1) = P_prior(1, 0) = 0.01;
    P_prior(0, 12) = P_prior(12, 0) = 0.02; // Cross-covariance with velocity X
    ekf.change_P(P_prior);

    PlanarFixture::use_projection = true;
    double solve_time = 0.0;
    ekf.update_iterated_dyn_share_modified(0.001, solve_time);

    const state_ikfom post_x = ekf.get_x();
    const EKF::cov post_P = ekf.get_P();
    // Observable Z position moves toward -plane_offset, while unobservable X/Y stay at 0
    EXPECT_NEAR(post_x.pos(0), 0.0, 1e-12);
    EXPECT_NEAR(post_x.pos(1), 0.0, 1e-12);
    EXPECT_LT(post_x.pos(2), -0.1);
    EXPECT_NEAR(post_x.vel(0), 0.0, 1e-12);
    // Unobservable X/Y prior covariance is preserved
    EXPECT_NEAR(post_P(0, 0), P_prior(0, 0), 1e-10);
    EXPECT_NEAR(post_P(1, 1), P_prior(1, 1), 1e-10);
    EXPECT_LT(post_P(2, 2), P_prior(2, 2));
    // Posterior covariance remains symmetric positive definite
    const EKF::cov sym = 0.5 * (post_P + post_P.transpose());
    EXPECT_TRUE(post_P.isApprox(sym, 1e-10));
    Eigen::LLT<EKF::cov> llt(sym);
    EXPECT_EQ(llt.info(), Eigen::Success);
}

TEST(SubspaceProjectionTest, MuNullspaceDecouplingBlocksDegenerateBiasAndVelWhilePreservingSpd)
{
    state_ikfom x_prior;
    x_prior.pos = vect3(Eigen::Vector3d(1.0, 2.0, 3.0));
    x_prior.vel = vect3(Eigen::Vector3d(0.5, 0.0, 0.0));
    x_prior.ba = vect3(Eigen::Vector3d(0.02, -0.01, 0.03));
    x_prior.bg = vect3(Eigen::Vector3d(0.001, 0.002, -0.001));
    x_prior.grav = S2(Eigen::Vector3d(0.0, 0.0, -9.809));

    EKF::cov P_prior = EKF::cov::Identity() * 0.05;
    P_prior(0, 12) = P_prior(12, 0) = 0.03; // pos_x <-> vel_x
    P_prior(0, 18) = P_prior(18, 0) = 0.02; // pos_x <-> ba_x
    P_prior(0, 21) = P_prior(21, 0) = 0.01; // pos_x <-> grav

    state_ikfom x_post = x_prior;
    x_post.pos = vect3(Eigen::Vector3d(2.5, 2.0, 3.4));      // spurious X jump + observed Z correction
    x_post.vel = vect3(Eigen::Vector3d(2.8, 0.0, -0.2));     // spurious X vel + observed Z vel
    x_post.ba = vect3(Eigen::Vector3d(0.95, -0.01, 0.12));   // spurious ba_x contamination + observed ba_z
    x_post.bg = vect3(Eigen::Vector3d(0.001, 0.002, 0.05));  // spurious bg_z (yaw degenerate)
    x_post.grav = S2(Eigen::Vector3d(0.8, 0.0, -9.776)); // tilted along X

    EKF::cov P_post = EKF::cov::Identity() * 0.01;
    // Mode 0: pure X translation (mu=0.01 << pose/vel/bias);
    // Mode 1: pure Z rotation (mu=0.05 < pose/bias);
    // Modes 2..5: well observed (mu >= 1.5).
    Eigen::Matrix<double, 6, 1> mu;
    mu << 0.01, 0.05, 1.5, 2.0, 2.5, 3.0;
    Eigen::Matrix<double, 6, 6> V_mu = Eigen::Matrix<double, 6, 6>::Zero();
    V_mu(0, 0) = 1.0; // X translation
    V_mu(5, 1) = 1.0; // Z rotation
    V_mu(1, 2) = 1.0; // Y translation
    V_mu(2, 3) = 1.0; // Z translation
    V_mu(3, 4) = 1.0; // X rotation
    V_mu(4, 5) = 1.0; // Y rotation

    degen::MuDecoupleParams params;
    params.mu_pose_thresh = 0.30;
    params.mu_vel_thresh = 0.35;
    params.mu_bias_thresh = 0.75;
    params.decouple_gravity = true;
    params.mix_prior_cov = true;

    const auto rep = degen::applyMuNullspaceDecoupling(
        x_prior, P_prior, mu, V_mu, 5.0, params, x_post, P_post);
    EXPECT_TRUE(rep.applied);
    EXPECT_TRUE(rep.pose_blocked);
    EXPECT_TRUE(rep.vel_blocked);
    EXPECT_TRUE(rep.bias_blocked);
    EXPECT_TRUE(rep.grav_blocked);

    // X translation innovation strongly suppressed; observed Z updates cleanly.
    EXPECT_NEAR(x_post.pos(0), 1.0 + (0.01 / 0.30) * 1.5, 1e-4);
    EXPECT_NEAR(x_post.pos(2), 3.4, 1e-9);
    EXPECT_NEAR(x_post.vel(0), 0.5 + (0.01 / 0.35) * 2.3, 1e-4);
    EXPECT_NEAR(x_post.vel(2), -0.2, 1e-9);
    EXPECT_NEAR(x_post.ba(0), 0.02 + (0.01 / 0.75) * 0.93, 1e-4);
    EXPECT_NEAR(x_post.ba(2), 0.12, 1e-9);
    EXPECT_NEAR(x_post.bg(2), -0.001 + (0.05 / 0.75) * 0.051, 1e-4);
    EXPECT_LT(std::abs(x_post.grav[0]), 0.05);

    // Covariance remains symmetric positive definite and cross-covs are suppressed.
    const EKF::cov sym = 0.5 * (P_post + P_post.transpose());
    EXPECT_TRUE(P_post.isApprox(sym, 1e-10));
    Eigen::LLT<EKF::cov> llt(sym);
    EXPECT_EQ(llt.info(), Eigen::Success);
    EXPECT_GT(P_post(18, 18), 0.045); // prior ba_x covariance preserved
    EXPECT_NEAR(P_post(0, 0), 0.01, 1e-12); // pose covariance stays bounded
    EXPECT_NEAR(P_post(0, 18), 0.0, 1e-3); // degenerate cross-cov suppressed
}

TEST(SubspaceProjectionTest, MuNullspaceDecouplingIsNoOpAboveThreshold)
{
    state_ikfom x_prior;
    state_ikfom x_post;
    x_post.pos = vect3(Eigen::Vector3d(0.4, -0.2, 0.1));
    x_post.ba = vect3(Eigen::Vector3d(0.1, -0.05, 0.02));
    EKF::cov P_prior = EKF::cov::Identity() * 0.05;
    EKF::cov P_post = EKF::cov::Identity() * 0.01;
    Eigen::Matrix<double, 6, 1> mu = Eigen::Matrix<double, 6, 1>::Constant(1.2);
    Eigen::Matrix<double, 6, 6> V_mu = Eigen::Matrix<double, 6, 6>::Identity();

    degen::MuDecoupleParams params;
    const auto rep = degen::applyMuNullspaceDecoupling(
        x_prior, P_prior, mu, V_mu, 5.0, params, x_post, P_post);
    EXPECT_FALSE(rep.applied);
    EXPECT_NEAR(x_post.pos(0), 0.4, 1e-12);
    EXPECT_NEAR(x_post.ba(0), 0.1, 1e-12);
    EXPECT_NEAR(P_post(0, 0), 0.01, 1e-12);
}

TEST(SubspaceProjectionTest, MuPoseProjectorIsNoOpWhenWellConstrained)
{
    Eigen::Matrix<double, 6, 6> G_pose = Eigen::Matrix<double, 6, 6>::Identity() * 20.0;
    Eigen::Matrix<double, 6, 6> P_prior = Eigen::Matrix<double, 6, 6>::Identity() * 0.05;
    Eigen::Matrix<double, 6, 6> P_mu = Eigen::Matrix<double, 6, 6>::Zero();
    double min_mu = 0.0;
    const bool applied = degen::buildMuPoseProjector(
        G_pose, Eigen::Matrix3d::Identity(), P_prior, 0.001, 0.30, 0.02, P_mu, &min_mu);
    EXPECT_FALSE(applied);
    EXPECT_GT(min_mu, 100.0);
    EXPECT_TRUE(P_mu.isIdentity(1e-12));
}

TEST(SubspaceProjectionTest, MuPoseProjectorGatesDegenerateSubspaceInsideEskf)
{
    EKF ekf;
    double limit[23];
    std::fill(limit, limit + 23, 0.001);
    ekf.init_dyn_share(get_f, df_dx, df_dw, PlanarFixture::hModel, 4, limit);
    state_ikfom init_x;
    ekf.change_x(init_x);
    EKF::cov P_prior = EKF::cov::Identity() * 0.04;
    P_prior(0, 12) = P_prior(12, 0) = 0.02; // pos_x <-> vel_x cross-cov
    P_prior(0, 18) = P_prior(18, 0) = 0.01; // pos_x <-> ba_x cross-cov
    ekf.change_P(P_prior);

    // Raw planar G_pose has constraint along Z only (X/Y zero)
    Eigen::Matrix<double, 6, 6> G_pose = Eigen::Matrix<double, 6, 6>::Zero();
    G_pose(2, 2) = 50.0;
    G_pose(3, 3) = 50.0;
    G_pose(4, 4) = 50.0;
    Eigen::Matrix<double, 6, 6> P_mu = Eigen::Matrix<double, 6, 6>::Identity();
    double min_mu = 1.0;
    EXPECT_TRUE(degen::buildMuPoseProjector(
        G_pose, Eigen::Matrix3d::Identity(), P_prior.topLeftCorner<6, 6>(), 0.001, 0.30, 0.0, P_mu, &min_mu));
    EXPECT_NEAR(min_mu, 0.0, 1e-12);
    EXPECT_NEAR(P_mu(0, 0), 0.0, 1e-9);
    EXPECT_NEAR(P_mu(1, 1), 0.0, 1e-9);
    EXPECT_NEAR(P_mu(2, 2), 1.0, 1e-9);

    PlanarFixture::use_projection = true;
    double solve_time = 0.0;
    ekf.update_iterated_dyn_share_modified(0.001, solve_time);
    const state_ikfom post_x = ekf.get_x();
    const EKF::cov post_P = ekf.get_P();
    EXPECT_NEAR(post_x.pos(0), 0.0, 1e-12);
    EXPECT_NEAR(post_x.vel(0), 0.0, 1e-12);
    EXPECT_NEAR(post_x.ba(0), 0.0, 1e-12);
    EXPECT_LT(post_x.pos(2), -0.1);
    const EKF::cov sym = 0.5 * (post_P + post_P.transpose());
    EXPECT_TRUE(post_P.isApprox(sym, 1e-10));
    Eigen::LLT<EKF::cov> llt(sym);
    EXPECT_EQ(llt.info(), Eigen::Success);
}

TEST(SubspaceProjectionTest, PreUpdateBiasPriorTighteningReducesDegenerateBaLeakageAndPreservesSpd)
{
    EKF ekf_unprotected;
    EKF ekf_protected;
    double limit[23];
    std::fill(limit, limit + 23, 0.001);
    ekf_unprotected.init_dyn_share(get_f, df_dx, df_dw, PlanarFixture::hModel, 4, limit);
    ekf_protected.init_dyn_share(get_f, df_dx, df_dw, PlanarFixture::hModel, 4, limit);

    state_ikfom init_x;
    EKF::cov P_prior = EKF::cov::Identity() * 0.04;
    // Cross-covariance from Z position into ba_x and ba_z
    P_prior(2, 18) = P_prior(18, 2) = 0.015;
    P_prior(2, 20) = P_prior(20, 2) = 0.015;

    ekf_unprotected.change_x(init_x);
    ekf_unprotected.change_P(P_prior);
    ekf_protected.change_x(init_x);
    ekf_protected.change_P(P_prior);

    // X/Y translation degenerate (mu=0.01), Z translation strong (mu=3.0)
    Eigen::Matrix<double, 6, 1> mu;
    mu << 0.01, 0.02, 3.0, 3.0, 3.0, 3.0;
    Eigen::Matrix<double, 6, 6> V_mu = Eigen::Matrix<double, 6, 6>::Identity();

    EKF::cov P_tight = P_prior;
    EXPECT_TRUE(degen::tightenBiasPriorByMu(mu, V_mu, 5.0, 0.25, 0.10, P_tight));
    ekf_protected.change_P(P_tight);

    PlanarFixture::use_projection = false;
    double solve_time = 0.0;
    ekf_unprotected.update_iterated_dyn_share_modified(0.001, solve_time);
    ekf_protected.update_iterated_dyn_share_modified(0.001, solve_time);

    // Degenerate ba_x change strongly attenuated; well-observed ba_z still updates; Z pose intact
    EXPECT_LT(std::abs(ekf_protected.get_x().ba(0)), 0.15 * std::abs(ekf_unprotected.get_x().ba(0)) + 1e-9);
    EXPECT_NEAR(ekf_protected.get_x().pos(2), ekf_unprotected.get_x().pos(2), 0.05);
    const EKF::cov post_P = ekf_protected.get_P();
    const EKF::cov sym = 0.5 * (post_P + post_P.transpose());
    EXPECT_TRUE(post_P.isApprox(sym, 1e-10));
    Eigen::LLT<EKF::cov> llt(sym);
    EXPECT_EQ(llt.info(), Eigen::Success);
}

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
