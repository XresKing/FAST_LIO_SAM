#include "spatial_corr_info.hpp"

#include <gtest/gtest.h>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

TEST(V071SpatialCorrInfoTest, SinglePlaneWoodburySaturatesAtInverseTauSquared)
{
    pgo::SpatialCorrInfoConfig cfg;
    cfg.mode = pgo::SpatialInfoModelMode::C3_WoodburySharedPlane;
    cfg.tau_d_m = 0.02;         // 1 / tau^2 = 2500.0
    cfg.sigma_n_rad = 1e-4;     // isolate offset saturation limit
    cfg.sigma_range_m = 0.015;
    cfg.sigma_ang_rad = 0.0;
    cfg.min_point_rms_m = 0.015;

    const double expected_limit = 1.0 / (cfg.tau_d_m * cfg.tau_d_m);
    const Eigen::Matrix3d R_wi = Eigen::Matrix3d::Identity();

    for(int m : {10, 100, 10000})
    {
        std::vector<pgo::SpatialPointMatch> pts;
        pts.reserve(static_cast<std::size_t>(m));
        for(int i = 0; i < m; ++i)
        {
            pgo::SpatialPointMatch sp;
            sp.p_world = Eigen::Vector3d(5.0, 0.0, 1.0); // colocated on same plane patch
            sp.n_world = Eigen::Vector3d(1.0, 0.0, 0.0);
            sp.r_world = sp.p_world;
            sp.residual_m = cfg.sigma_range_m;
            pts.push_back(sp);
        }
        pgo::SpatialCorrInfoEstimator est;
        const auto res = est.evaluate(pts, cfg, 1, R_wi);
        const double sigma2 = cfg.sigma_range_m * cfg.sigma_range_m;
        const double analytic = static_cast<double>(m) /
                                (sigma2 + static_cast<double>(m) * cfg.tau_d_m * cfg.tau_d_m);
        EXPECT_NEAR(res.I_world(0, 0), analytic, 1e-6 * analytic);
        EXPECT_LE(res.I_world(0, 0), expected_limit + 1e-6);
        if(m == 10000)
        {
            const double rel = std::abs(res.I_world(0, 0) - expected_limit) / expected_limit;
            EXPECT_LT(rel, 1e-4);
        }
    }
}

TEST(V071SpatialCorrInfoTest, StreamingWoodburyMatchesDenseInverseToMachinePrecision)
{
    const int m = 80;
    std::mt19937 rng(42u);
    std::uniform_real_distribution<double> U(-0.4, 0.4);
    std::uniform_real_distribution<double> Ur(3.0, 12.0);

    pgo::SpatialCorrInfoConfig cfg;
    cfg.mode = pgo::SpatialInfoModelMode::C3_WoodburySharedPlane;
    cfg.tau_d_m = 0.025;
    cfg.sigma_n_rad = 0.03;
    cfg.sigma_range_m = 0.02;
    cfg.sigma_ang_rad = 0.002;
    cfg.min_point_rms_m = 0.02;
    cfg.patch_azimuth_bins = 4;  // all m points in octant (x>0,y>0,z>0) map to 1 facet
    cfg.patch_elevation_bins = 2;

    std::vector<pgo::SpatialPointMatch> pts;
    pts.reserve(m);
    const Eigen::Vector3d n0 = Eigen::Vector3d(0.0, 0.0, 1.0);
    Eigen::Vector3d c = Eigen::Vector3d::Zero();
    double w_sum = 0.0;
    std::vector<double> vars(m, 0.0);
    for(int i = 0; i < m; ++i)
    {
        pgo::SpatialPointMatch sp;
        sp.p_world = Eigen::Vector3d(5.0 + U(rng), 5.0 + U(rng), 2.0);
        sp.n_world = n0;
        sp.r_world = Eigen::Vector3d(sp.p_world.x(), sp.p_world.y(), Ur(rng));
        sp.residual_m = 0.01;
        pts.push_back(sp);

        const double rho = std::max(0.1, sp.r_world.norm());
        const double cos_inc = std::max(cfg.min_cos_incidence, std::abs(n0.dot(sp.r_world) / rho));
        const double var_i = std::max(
            cfg.min_point_rms_m * cfg.min_point_rms_m,
            cfg.sigma_range_m * cfg.sigma_range_m +
                (rho * rho * cfg.sigma_ang_rad * cfg.sigma_ang_rad) / (cos_inc * cos_inc));
        vars[i] = var_i;
        const double w = 1.0 / var_i;
        c += w * sp.p_world;
        w_sum += w;
    }
    c /= w_sum;

    Eigen::Vector3d u, v;
    pgo::SpatialCorrInfoEstimator::buildPlaneTangentBasis(n0, u, v);
    Eigen::MatrixXd H(m, 6);
    Eigen::MatrixXd B(m, 3);
    Eigen::MatrixXd D = Eigen::MatrixXd::Zero(m, m);
    for(int i = 0; i < m; ++i)
    {
        H.block<1, 3>(i, 0) = pts[i].n_world.transpose();
        H.block<1, 3>(i, 3) = pts[i].r_world.cross(pts[i].n_world).transpose();
        const Eigen::Vector3d dp = pts[i].p_world - c;
        B(i, 0) = u.dot(dp);
        B(i, 1) = v.dot(dp);
        B(i, 2) = 1.0;
        D(i, i) = vars[i];
    }
    Eigen::Matrix3d Sigma_pi = Eigen::Matrix3d::Zero();
    Sigma_pi(0, 0) = cfg.sigma_n_rad * cfg.sigma_n_rad;
    Sigma_pi(1, 1) = cfg.sigma_n_rad * cfg.sigma_n_rad;
    Sigma_pi(2, 2) = cfg.tau_d_m * cfg.tau_d_m;

    const Eigen::MatrixXd R_dense = D + B * Sigma_pi * B.transpose();
    const pgo::Matrix6 I_dense = H.transpose() * R_dense.ldlt().solve(H);

    pgo::SpatialCorrInfoEstimator est;
    const auto res = est.evaluate(pts, cfg, 1, Eigen::Matrix3d::Identity());
    const double rel_err = (res.I_world - I_dense).norm() / std::max(1.0, I_dense.norm());
    std::cout << "[M4 WoodburyParity] rel_err=" << rel_err << std::endl;
    EXPECT_LT(rel_err, 1e-10);
}

TEST(V071SpatialCorrInfoTest, EqualSolidAngleBinningIsUniformAndC4SaturatesAcrossFrames)
{
    const int az_bins = 10;
    const int el_bins = 6;
    const int n_samples = 100000;
    std::vector<int> counts(az_bins * el_bins, 0);

    std::mt19937 rng(12345u);
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    for(int i = 0; i < n_samples; ++i)
    {
        const double z = 2.0 * U01(rng) - 1.0;
        const double phi = 2.0 * M_PI * U01(rng) - M_PI;
        const double rxy = std::sqrt(std::max(0.0, 1.0 - z * z));
        const int bit = pgo::equalSolidAnglePatchBitIndex(
            rxy * std::cos(phi), rxy * std::sin(phi), z, az_bins, el_bins);
        ASSERT_GE(bit, 0);
        ASSERT_LT(bit, az_bins * el_bins);
        counts[bit]++;
    }
    const double mean = static_cast<double>(n_samples) / counts.size();
    double var = 0.0;
    for(int c : counts)
    {
        const double d = static_cast<double>(c) - mean;
        var += d * d;
    }
    const double cv = std::sqrt(var / counts.size()) / mean;
    std::cout << "[M4 EqualSolidAngle] CV=" << cv << " (binomial expected ~" << (1.0 / std::sqrt(mean)) << ")" << std::endl;
    // Across 100k samples into 60 equal-solid-angle bins (mean=1667, std=40.8), expected CV is ~2.45% from Poisson noise;
    // compare elevation-band uniformity across the 6 bands (mean=16667, Poisson CV ~0.77% < 1.0%).
    std::vector<int> el_counts(el_bins, 0);
    for(int el = 0; el < el_bins; ++el)
        for(int az = 0; az < az_bins; ++az)
            el_counts[el] += counts[el * az_bins + az];
    const double el_mean = static_cast<double>(n_samples) / el_bins;
    double el_var = 0.0;
    for(int c : el_counts)
    {
        const double d = static_cast<double>(c) - el_mean;
        el_var += d * d;
    }
    const double el_cv = std::sqrt(el_var / el_bins) / el_mean;
    std::cout << "[M4 EqualSolidAngle] elevation-band CV=" << el_cv << std::endl;
    EXPECT_LT(el_cv, 0.015);
    EXPECT_LT(cv, 0.04);

    // C4 cross-frame revisit saturation: information must monotonically decrease on repeated visits.
    pgo::SpatialCorrInfoConfig cfg;
    cfg.mode = pgo::SpatialInfoModelMode::C4_WoodburyPlusCrossFrame;
    cfg.map_reuse_gain = 0.5;
    std::vector<pgo::SpatialPointMatch> pts(20);
    for(auto& sp : pts)
    {
        sp.p_world = Eigen::Vector3d(4.0, 0.0, 1.0);
        sp.n_world = Eigen::Vector3d(1.0, 0.0, 0.0);
        sp.r_world = sp.p_world;
        sp.residual_m = 0.015;
    }
    pgo::SpatialCorrInfoEstimator est;
    const auto r1 = est.evaluate(pts, cfg, 1, Eigen::Matrix3d::Identity());
    const auto r2 = est.evaluate(pts, cfg, 2, Eigen::Matrix3d::Identity());
    const auto r3 = est.evaluate(pts, cfg, 3, Eigen::Matrix3d::Identity());
    EXPECT_GT(r1.I_world(0, 0), r2.I_world(0, 0));
    EXPECT_GT(r2.I_world(0, 0), r3.I_world(0, 0));
    EXPECT_GT(r3.mean_revisit_scale, r2.mean_revisit_scale);
    est.reset();
    EXPECT_EQ(est.trackedPlaneCount(), 0u);
}

TEST(V071SpatialCorrInfoTest, ThousandPointRuntimeUnderHalfMillisecond)
{
    pgo::SpatialCorrInfoConfig cfg;
    cfg.mode = pgo::SpatialInfoModelMode::C4_WoodburyPlusCrossFrame;
    std::mt19937 rng(7u);
    std::uniform_real_distribution<double> U(-20.0, 20.0);
    std::vector<pgo::SpatialPointMatch> pts(1000);
    for(auto& sp : pts)
    {
        sp.p_world = Eigen::Vector3d(U(rng), U(rng), U(rng) * 0.25);
        sp.n_world = Eigen::Vector3d(U(rng), U(rng), U(rng)).normalized();
        sp.r_world = sp.p_world;
        sp.residual_m = 0.02;
    }
    pgo::SpatialCorrInfoEstimator est;
    // Warmup + average over 20 frames
    double total_ms = 0.0;
    for(std::uint64_t f = 1; f <= 20; ++f)
    {
        const auto res = est.evaluate(pts, cfg, f, Eigen::Matrix3d::Identity());
        if(f > 5)
            total_ms += res.compute_ms;
    }
    const double avg_ms = total_ms / 15.0;
    std::cout << "[M4 Runtime] 1000-pt C4 avg=" << avg_ms << " ms" << std::endl;
    EXPECT_LT(avg_ms, 0.5);
}

TEST(V071SpatialCorrInfoTest, PointDensityInvarianceSixPlaneCorridor)
{
    auto buildCorridor = [](int per_plane, std::uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> U(-1.5, 1.5);
        std::vector<pgo::SpatialPointMatch> pts;
        pts.reserve(static_cast<std::size_t>(6 * per_plane));
        struct PlaneSpec { Eigen::Vector3d c; Eigen::Vector3d n; Eigen::Vector3d t1; Eigen::Vector3d t2; };
        const std::vector<PlaneSpec> planes = {
            {{0.0,  2.0, 0.0}, {0.0, -1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}},
            {{0.0, -2.0, 0.0}, {0.0,  1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}},
            {{0.0,  0.0, 2.0}, {0.0,  0.0,-1.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
            {{0.0,  0.0,-2.0}, {0.0,  0.0, 1.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
            {{4.0,  2.0, 0.0}, {0.0, -1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}},
            {{4.0, -2.0, 0.0}, {0.0,  1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}},
        };
        for(const auto& pl : planes)
        {
            for(int i = 0; i < per_plane; ++i)
            {
                pgo::SpatialPointMatch sp;
                sp.p_world = pl.c + U(rng) * pl.t1 + 0.5 * U(rng) * pl.t2;
                sp.n_world = pl.n;
                sp.r_world = sp.p_world;
                sp.residual_m = 0.015;
                pts.push_back(sp);
            }
        }
        return pts;
    };

    const auto pts_100 = buildCorridor(17, 101u);  // ~102 pts
    const auto pts_1000 = buildCorridor(167, 202u); // ~1002 pts
    const Eigen::Matrix3d R_wi = Eigen::Matrix3d::Identity();

    pgo::SpatialCorrInfoConfig cfg_c0;
    cfg_c0.mode = pgo::SpatialInfoModelMode::C0_Independent;
    pgo::SpatialCorrInfoConfig cfg_c3;
    cfg_c3.mode = pgo::SpatialInfoModelMode::C3_WoodburySharedPlane;

    pgo::SpatialCorrInfoEstimator est;
    const double tr_c0_100 = est.evaluate(pts_100, cfg_c0, 1, R_wi).I_world.trace();
    const double tr_c0_1000 = est.evaluate(pts_1000, cfg_c0, 1, R_wi).I_world.trace();
    const double tr_c3_100 = est.evaluate(pts_100, cfg_c3, 1, R_wi).I_world.trace();
    const double tr_c3_1000 = est.evaluate(pts_1000, cfg_c3, 1, R_wi).I_world.trace();

    const double c0_drift = std::abs(tr_c0_1000 - tr_c0_100) / std::max(1e-9, tr_c0_100);
    const double c3_drift = std::abs(tr_c3_1000 - tr_c3_100) / std::max(1e-9, tr_c3_100);
    const double reduction = 1.0 - c3_drift / std::max(1e-9, c0_drift);
    std::cout << "[M4 DensityInvariance] C0_drift=" << c0_drift
              << " C3_drift=" << c3_drift
              << " reduction=" << (reduction * 100.0) << "%" << std::endl;
    // Note: normal-tilt term in 60 macro-facets converges as pts/facet grow from ~2 -> ~20,
    // while offset term saturates immediately. Assert >90% drift reduction vs C0!
    EXPECT_GT(c0_drift, 5.0);
    EXPECT_LT(c3_drift, 0.60);
    EXPECT_GT(reduction, 0.90);
}
