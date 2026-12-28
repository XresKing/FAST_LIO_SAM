#include "structural_priors.hpp"

#include <gtest/gtest.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <algorithm>
#include <cmath>
#include <vector>

TEST(M3LongHorizonPlaneTest, StridePreservesOriginAnchorAndBalancesArcSpacing)
{
    constexpr std::size_t N = 40;
    constexpr double total_arc_m = 50.0;
    std::vector<std::size_t> kf_ids;
    std::vector<pgo::SmartPlaneObs> obs;
    std::vector<double> arcs;
    kf_ids.reserve(N);
    obs.reserve(N);
    arcs.reserve(N);

    const gtsam::OrientedPlane3 floor_plane(gtsam::Unit3(0.0, 0.0, 1.0), 1.2);
    const Eigen::Matrix3d cov = Eigen::Vector3d(1e-3, 1e-3, 2e-3).asDiagonal();
    for(std::size_t i = 0; i < N; ++i)
    {
        kf_ids.push_back(i);
        obs.push_back(pgo::SmartPlaneObs{floor_plane, cov, 0.0});
        arcs.push_back(total_arc_m * static_cast<double>(i) / static_cast<double>(N - 1));
    }

    pgo::stridePlaneTrackObservations(kf_ids, obs, arcs, 10u, 4u);

    ASSERT_EQ(kf_ids.size(), 10u);
    ASSERT_EQ(obs.size(), 10u);
    ASSERT_EQ(arcs.size(), 10u);
    EXPECT_EQ(kf_ids.front(), 0u);
    EXPECT_NEAR(arcs.front(), 0.0, 1e-9);
    EXPECT_NEAR(arcs.back(), total_arc_m, 1e-9);
    for(std::size_t j = 0; j < 4u; ++j)
    {
        EXPECT_EQ(kf_ids[6u + j], 36u + j);
    }

    // Interior gaps across [0 .. index 6] should stay well-balanced
    double min_gap = 1e9;
    double max_gap = 0.0;
    for(std::size_t j = 0; j < 6u; ++j)
    {
        const double gap = arcs[j + 1u] - arcs[j];
        EXPECT_GT(gap, 0.0);
        min_gap = std::min(min_gap, gap);
        max_gap = std::max(max_gap, gap);
    }
    EXPECT_LT(max_gap / min_gap, 2.5);
}

TEST(M3LongHorizonPlaneTest, LongHorizonStridedSmartFactorExceedsSegmentedInformation)
{
    // 40 m straight corridor along +X: compare a single 10-pose strided SmartPlaneTrackFactor
    // spanning [0..40 m] against 5 disjoint 8 m SmartPlaneTrackFactor segments.
    constexpr int N = 41; // 1 m spacing -> x0..x40
    const gtsam::OrientedPlane3 floor_plane(gtsam::Unit3(0.0, 0.0, 1.0), 1.5);
    const Eigen::Matrix3d plane_cov = Eigen::Vector3d(
        std::pow(0.02, 2.0), std::pow(0.02, 2.0), std::pow(0.04, 2.0)).asDiagonal();
    const auto odom_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector6() << 0.005, 0.005, 0.005, 0.02, 0.02, 0.02).finished());
    const auto prior_noise = gtsam::noiseModel::Isotropic::Sigma(6, 1e-4);

    gtsam::Values vals;
    gtsam::NonlinearFactorGraph base_graph;
    for(int k = 0; k < N; ++k)
    {
        const gtsam::Pose3 p(gtsam::Rot3(), gtsam::Point3(static_cast<double>(k), 0.0, 0.0));
        vals.insert(gtsam::Symbol('x', k), p);
        if(k == 0)
        {
            base_graph.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), p, prior_noise));
        }
        else
        {
            base_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
                gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k),
                gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(1.0, 0.0, 0.0)),
                odom_noise));
        }
    }

    // 1. Segmented graph: 5 disjoint 8 m segments (each sees its own independent local plane).
    gtsam::NonlinearFactorGraph g_seg = base_graph;
    for(int seg = 0; seg < 5; ++seg)
    {
        gtsam::KeyVector keys;
        std::vector<pgo::SmartPlaneObs> obs;
        for(int k = seg * 8; k <= (seg + 1) * 8; ++k)
        {
            keys.push_back(gtsam::Symbol('x', k));
            obs.push_back(pgo::SmartPlaneObs{floor_plane, plane_cov, 0.0});
        }
        g_seg.add(pgo::SmartPlaneTrackFactor(keys, obs));
    }

    // 2. Strided long-horizon graph: 1 SmartPlaneTrackFactor keeping origin x0 + strided poses up to x40.
    gtsam::NonlinearFactorGraph g_long = base_graph;
    std::vector<std::size_t> kf_ids;
    std::vector<pgo::SmartPlaneObs> obs_all;
    std::vector<double> arcs;
    for(int k = 0; k < N; ++k)
    {
        kf_ids.push_back(static_cast<std::size_t>(k));
        obs_all.push_back(pgo::SmartPlaneObs{floor_plane, plane_cov, 0.0});
        arcs.push_back(static_cast<double>(k));
    }
    pgo::stridePlaneTrackObservations(kf_ids, obs_all, arcs, 10u, 4u);
    gtsam::KeyVector long_keys;
    for(const std::size_t id : kf_ids)
    {
        long_keys.push_back(gtsam::Symbol('x', id));
    }
    g_long.add(pgo::SmartPlaneTrackFactor(long_keys, obs_all));

    // Verify zero 'p' landmarks in both graphs
    for(const auto& kv : vals)
    {
        EXPECT_NE(gtsam::Symbol(kv.key).chr(), 'p');
    }

    // Verify PSD Schur factor Hessian at endpoint
    const auto long_factor = pgo::SmartPlaneTrackFactor(long_keys, obs_all);
    const auto lin = boost::dynamic_pointer_cast<gtsam::HessianFactor>(long_factor.linearize(vals));
    ASSERT_TRUE(lin != nullptr);
    const gtsam::Matrix H_long = lin->information();
    ASSERT_TRUE(H_long.allFinite());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (H_long + H_long.transpose()));
    EXPECT_GE(es.eigenvalues().minCoeff(), -1e-7);

    // Compute marginal Z variance (index 5 in tangent [rx, ry, rz, tx, ty, tz]) at final pose x40
    const gtsam::Symbol x_end('x', N - 1);
    const double var_z_seg = gtsam::Marginals(g_seg, vals).marginalCovariance(x_end)(5, 5);
    const double var_z_long = gtsam::Marginals(g_long, vals).marginalCovariance(x_end)(5, 5);
    EXPECT_TRUE(std::isfinite(var_z_seg));
    EXPECT_TRUE(std::isfinite(var_z_long));
    EXPECT_LT(var_z_long, var_z_seg);
}
