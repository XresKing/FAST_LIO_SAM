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

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
