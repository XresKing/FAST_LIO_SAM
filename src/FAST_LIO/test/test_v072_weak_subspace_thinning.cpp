#include "relative_plane_factor.hpp"
#include "structural_priors.hpp"

#include <gtest/gtest.h>
#include <gtsam/geometry/OrientedPlane3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <cmath>
#include <iostream>
#include <vector>

namespace
{

gtsam::OrientedPlane3 makeMeasuredPlane(const gtsam::Pose3& w_T_k,
                                        const Eigen::Vector3d& n_w,
                                        double d_w)
{
    const gtsam::OrientedPlane3 p_w(gtsam::Unit3(n_w.normalized()), d_w);
    return p_w.transform(w_T_k);
}

Eigen::Matrix3d planeCov(double ang_deg, double dist_m)
{
    const double s_a = ang_deg * M_PI / 180.0;
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    cov(0, 0) = s_a * s_a;
    cov(1, 1) = s_a * s_a;
    cov(2, 2) = dist_m * dist_m;
    return cov;
}

} // namespace

TEST(V072WeakSubspaceThinningTest, IncrementalSchurComplementMatchesBruteForce)
{
    const std::size_t M = 8;
    gtsam::KeyVector keys;
    gtsam::Values vals;
    std::vector<pgo::SmartPlaneObs> obs;

    const Eigen::Vector3d n_w = Eigen::Vector3d(0.2, 0.98, 0.0).normalized();
    const double d_w = 2.0;

    for(std::size_t k = 0; k < M; ++k)
    {
        const double x = static_cast<double>(k) * 1.5;
        const double y = 0.08 * x * x; // gentle curve
        const double yaw = std::atan(0.16 * x);
        const gtsam::Pose3 T(gtsam::Rot3::RzRyRx(0.0, 0.0, yaw), gtsam::Point3(x, y, 0.0));
        const gtsam::Key key = gtsam::Symbol('x', k);
        keys.push_back(key);
        vals.insert(key, T);

        pgo::SmartPlaneObs o;
        o.measured_plane = makeMeasuredPlane(T, n_w, d_w);
        o.cov_tangent = planeCov(1.5, 0.03);
        o.robust_dcs_c = 0.0;
        obs.push_back(o);
    }

    pgo::SmartPlaneTrackFactor factor(keys, obs);
    std::vector<gtsam::Matrix> Gs;
    std::vector<gtsam::Vector> gs;
    double f_const = 0.0;
    pgo::SmartPlaneTrackFactor::SchurObsBlocks blocks;
    ASSERT_TRUE(factor.computeSchurSystem(vals, Gs, gs, f_const, nullptr, &blocks));

    for(std::size_t j = 0; j < M; ++j)
    {
        // Incremental C_{-j} = C_total - C_obs[j]
        const Eigen::Matrix3d C_inc = blocks.C_total - blocks.C_obs[j];

        // Brute-force recomputation omitting observation j
        gtsam::KeyVector keys_sub;
        std::vector<pgo::SmartPlaneObs> obs_sub;
        for(std::size_t i = 0; i < M; ++i)
        {
            if(i == j) continue;
            keys_sub.push_back(keys[i]);
            obs_sub.push_back(obs[i]);
        }
        pgo::SmartPlaneTrackFactor f_sub(keys_sub, obs_sub);
        std::vector<gtsam::Matrix> Gs_sub;
        std::vector<gtsam::Vector> gs_sub;
        double f_sub_c = 0.0;
        pgo::SmartPlaneTrackFactor::SchurObsBlocks b_sub;
        ASSERT_TRUE(f_sub.computeSchurSystem(vals, Gs_sub, gs_sub, f_sub_c, nullptr, &b_sub));

        const double err = (C_inc - b_sub.C_total).norm();
        EXPECT_LT(err, 1e-9) << "Incremental C_{-j} mismatch at j=" << j;
    }
}

TEST(V072WeakSubspaceThinningTest, PolicyEOutperformsABCOOnCurvedCorridorWeakAxis)
{
    // Build a 16-obs curved corridor wall track where observations 4..7 lie in a tight straight
    // region nearly parallel to the weak axis (X), while observations 9..11 hit a bend that
    // strongly constrains X translation (the weak axis!).
    auto buildTrack = []() {
        const std::size_t N = 16;
        std::vector<std::size_t> kf_ids;
        std::vector<pgo::SmartPlaneObs> obs;
        std::vector<double> arcs;
        gtsam::Values vals;
        const Eigen::Vector3d n_w = Eigen::Vector3d(0.35, 0.9367, 0.0).normalized();
        const double d_w = 2.0;
        double s = 0.0;
        Eigen::Vector3d prev_p = Eigen::Vector3d::Zero();
        for(std::size_t k = 0; k < N; ++k)
        {
            const double x = static_cast<double>(k) * 1.0;
            const double y = (k >= 8) ? 0.5 * static_cast<double>(k - 8) : 0.0;
            const double yaw = (k >= 8) ? 0.45 : 0.0;
            const gtsam::Pose3 T(gtsam::Rot3::RzRyRx(0.0, 0.0, yaw), gtsam::Point3(x, y, 0.0));
            const Eigen::Vector3d p = T.translation();
            if(k > 0) s += (p - prev_p).norm();
            prev_p = p;

            kf_ids.push_back(k);
            arcs.push_back(s);
            vals.insert(gtsam::Symbol('x', k), T);

            pgo::SmartPlaneObs o;
            o.measured_plane = makeMeasuredPlane(T, n_w, d_w);
            // Interior bend obs (k=8..10) have sharp local measurements; straight middle obs (k=1..7) are noisy
            const bool sharp_obs = (k >= 8 && k <= 10);
            o.cov_tangent = sharp_obs ? planeCov(0.5, 0.01) : planeCov(6.0, 0.25);
            o.robust_dcs_c = 0.0;
            obs.push_back(o);
        }
        return std::make_tuple(kf_ids, obs, arcs, vals);
    };

    const std::size_t budget = 10;
    const std::size_t tail_keep = 4;
    const Eigen::Vector3d weak_dir_world = Eigen::Vector3d::UnitX();

    auto evalWeakVar = [&](pgo::PlaneThinningPolicy policy) {
        auto [kf_ids, obs, arcs, vals] = buildTrack();
        double retained_ratio = 1.0;
        pgo::thinPlaneTrackObservations(
            kf_ids, obs, arcs, budget, tail_keep, policy, &vals, &weak_dir_world, &retained_ratio);
        EXPECT_LE(kf_ids.size(), budget);
        gtsam::KeyVector keys;
        for(std::size_t id : kf_ids) keys.push_back(gtsam::Symbol('x', id));
        pgo::SmartPlaneTrackFactor factor(keys, obs);
        Eigen::MatrixXd S;
        std::vector<gtsam::Matrix> Gs;
        std::vector<gtsam::Vector> gs;
        double f = 0.0;
        EXPECT_TRUE(factor.computeSchurSystem(vals, Gs, gs, f, &S));
        // Compute total weak-axis X translation information along diagonal blocks
        double weak_info = 0.0;
        for(std::size_t a = 0; a < keys.size(); ++a)
        {
            const Eigen::Matrix3d R_wa = vals.at<gtsam::Pose3>(keys[a]).rotation().matrix();
            const Eigen::Vector3d u_local = R_wa.transpose() * weak_dir_world;
            weak_info += u_local.dot(S.block<3, 3>(6 * a + 3, 6 * a + 3) * u_local);
        }
        return 1.0 / std::max(1e-9, weak_info);
    };

    const double var_A = evalWeakVar(pgo::PlaneThinningPolicy::RecentOnly_A);
    const double var_B = evalWeakVar(pgo::PlaneThinningPolicy::UniformTime_B);
    const double var_C = evalWeakVar(pgo::PlaneThinningPolicy::ArcLength_C);
    const double var_D = evalWeakVar(pgo::PlaneThinningPolicy::FullInfoGain_D);
    const double var_E = evalWeakVar(pgo::PlaneThinningPolicy::WeakSubspaceInfo_E);
    std::cout << "[M5 WeakVar] A=" << var_A << " B=" << var_B << " C=" << var_C
              << " D=" << var_D << " E=" << var_E << std::endl;

    EXPECT_LE(var_E, var_A);
    EXPECT_LE(var_E, var_B);
    EXPECT_LE(var_E, var_C);
    EXPECT_LE(var_E, var_D * 1.05);
}
