#include "spatial_corr_info.hpp"
#include "pgo_measurements.hpp"
#include "relative_odom_propagator.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>

namespace pgo
{

SpatialInfoModelMode parseSpatialInfoModelMode(const std::string& name)
{
    if(name == "c0_independent" || name == "C0" || name == "c0")
        return SpatialInfoModelMode::C0_Independent;
    if(name == "c1_fixed_angle" || name == "C1" || name == "c1")
        return SpatialInfoModelMode::C1_FixedAnglePatch;
    if(name == "c2_equal_solid_angle" || name == "C2" || name == "c2")
        return SpatialInfoModelMode::C2_EqualSolidAnglePatch;
    if(name == "c3_woodbury" || name == "C3" || name == "c3")
        return SpatialInfoModelMode::C3_WoodburySharedPlane;
    return SpatialInfoModelMode::C4_WoodburyPlusCrossFrame;
}

const char* spatialInfoModelModeName(SpatialInfoModelMode mode) noexcept
{
    switch(mode)
    {
        case SpatialInfoModelMode::C0_Independent: return "c0_independent";
        case SpatialInfoModelMode::C1_FixedAnglePatch: return "c1_fixed_angle";
        case SpatialInfoModelMode::C2_EqualSolidAnglePatch: return "c2_equal_solid_angle";
        case SpatialInfoModelMode::C3_WoodburySharedPlane: return "c3_woodbury";
        case SpatialInfoModelMode::C4_WoodburyPlusCrossFrame: return "c4_woodbury_cross";
    }
    return "c4_woodbury_cross";
}

EqualSolidAnglePatchIndex equalSolidAnglePatchIndex(double x,
                                                    double y,
                                                    double z,
                                                    int azimuth_bins,
                                                    int elevation_bins,
                                                    double range_base_m) noexcept
{
    const int az_n = std::clamp(azimuth_bins, 4, 180);
    const int el_n = std::clamp(elevation_bins, 2, 90);

    const double rho = std::sqrt(x * x + y * y + z * z);
    const double phi = std::atan2(y, x); // [-pi, pi]
    const double az_norm = (phi + M_PI) / (2.0 * M_PI);
    const int az_idx = std::clamp(static_cast<int>(std::floor(az_norm * az_n)), 0, az_n - 1);

    // Equal-solid-angle elevation binning: u_el = (sin(el) + 1) / 2 is uniform on S^2.
    const double sin_el = (rho > 1e-6) ? std::clamp(z / rho, -1.0, 1.0) : 0.0;
    const double u_el = 0.5 * (sin_el + 1.0);
    const int el_idx = std::clamp(static_cast<int>(std::floor(u_el * el_n)), 0, el_n - 1);

    int r_idx = 0;
    if(range_base_m > 0.0)
    {
        const double r0 = std::max(0.25, range_base_m);
        if(rho > r0)
        {
            r_idx = std::clamp(static_cast<int>(std::floor(std::log2(rho / r0))) + 1, 0, 15);
        }
    }
    return EqualSolidAnglePatchIndex{az_idx, el_idx, r_idx};
}

int equalSolidAnglePatchBitIndex(double x,
                                 double y,
                                 double z,
                                 int azimuth_bins,
                                 int elevation_bins) noexcept
{
    const int az_n = std::clamp(azimuth_bins, 4, 180);
    const int el_n = std::clamp(elevation_bins, 2, 90);
    const EqualSolidAnglePatchIndex idx = equalSolidAnglePatchIndex(x, y, z, az_n, el_n, 0.0);
    return idx.el * az_n + idx.az;
}

std::uint32_t equalSolidAnglePatchKey(double x,
                                      double y,
                                      double z,
                                      int azimuth_bins,
                                      int elevation_bins,
                                      double range_base_m) noexcept
{
    const EqualSolidAnglePatchIndex idx =
        equalSolidAnglePatchIndex(x, y, z, azimuth_bins, elevation_bins, range_base_m);
    const std::uint32_t r = static_cast<std::uint32_t>(std::clamp(idx.r, 0, 255));
    const std::uint32_t el = static_cast<std::uint32_t>(std::clamp(idx.el, 0, 255));
    const std::uint32_t az = static_cast<std::uint32_t>(std::clamp(idx.az, 0, 255));
    return (r << 16) | (el << 8) | az;
}

void SpatialCorrInfoEstimator::reset() noexcept
{
    revisit_map_.clear();
}

void SpatialCorrInfoEstimator::buildPlaneTangentBasis(const Eigen::Vector3d& n_unit,
                                                      Eigen::Vector3d& u_out,
                                                      Eigen::Vector3d& v_out) noexcept
{
    const Eigen::Vector3d seed =
        (std::abs(n_unit.x()) < 0.85) ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
    u_out = n_unit.cross(seed);
    const double u_norm = u_out.norm();
    if(u_norm > 1e-12)
        u_out /= u_norm;
    else
        u_out = Eigen::Vector3d::UnitY();
    v_out = n_unit.cross(u_out);
    const double v_norm = v_out.norm();
    if(v_norm > 1e-12)
        v_out /= v_norm;
}

std::uint64_t SpatialCorrInfoEstimator::quantizePhysicalPlaneKey(
    const Eigen::Vector3d& p_world,
    const Eigen::Vector3d& n_world,
    const SpatialCorrInfoConfig& cfg) noexcept
{
    const int az_n = std::clamp(cfg.normal_az_bins, 6, 36);
    const int el_n = std::clamp(cfg.normal_el_bins, 4, 18);
    const EqualSolidAnglePatchIndex n_idx =
        equalSolidAnglePatchIndex(n_world.x(), n_world.y(), n_world.z(), az_n, el_n, 0.0);
    const std::uint64_t n_code = static_cast<std::uint64_t>(n_idx.el * az_n + n_idx.az) & 0x3FFu;

    const double d_bin_m = std::max(0.05, cfg.plane_offset_bin_m);
    const double d_val = n_world.dot(p_world);
    const std::int64_t d_q = std::clamp<std::int64_t>(
        static_cast<std::int64_t>(std::floor(d_val / d_bin_m)) + 2048, 0, 4095);

    const double cell_m = std::max(0.25, cfg.macro_cell_m);
    const std::int64_t cx = std::clamp<std::int64_t>(
        static_cast<std::int64_t>(std::floor(p_world.x() / cell_m)) + 4096, 0, 8191);
    const std::int64_t cy = std::clamp<std::int64_t>(
        static_cast<std::int64_t>(std::floor(p_world.y() / cell_m)) + 4096, 0, 8191);
    const std::int64_t cz = std::clamp<std::int64_t>(
        static_cast<std::int64_t>(std::floor(p_world.z() / cell_m)) + 4096, 0, 8191);

    return (n_code << 51) |
           (static_cast<std::uint64_t>(d_q) << 39) |
           (static_cast<std::uint64_t>(cx) << 26) |
           (static_cast<std::uint64_t>(cy) << 13) |
           static_cast<std::uint64_t>(cz);
}

void SpatialCorrInfoEstimator::pruneRevisitMapIfNeeded(std::uint64_t frame_id,
                                                       const SpatialCorrInfoConfig& cfg)
{
    const std::size_t cap = std::max<std::size_t>(64, cfg.max_tracked_planes);
    if(revisit_map_.size() <= cap)
        return;
    const double decay = std::max(1.0, cfg.revisit_decay_frames);
    for(auto it = revisit_map_.begin(); it != revisit_map_.end();)
    {
        const double df = (frame_id >= it->second.last_frame_id)
            ? static_cast<double>(frame_id - it->second.last_frame_id)
            : 0.0;
        const double eff_visits = it->second.visits * std::exp(-df / decay);
        if(eff_visits < 0.05 || df > 5.0 * decay)
            it = revisit_map_.erase(it);
        else
            ++it;
    }
    if(revisit_map_.size() > cap)
    {
        revisit_map_.clear();
    }
}

double SpatialCorrInfoEstimator::updateAndGetRevisitScale(std::uint64_t key,
                                                          std::uint64_t frame_id,
                                                          const SpatialCorrInfoConfig& cfg)
{
    if(cfg.map_reuse_gain <= 0.0)
        return 1.0;
    const double decay = std::max(1.0, cfg.revisit_decay_frames);
    auto it = revisit_map_.find(key);
    if(it == revisit_map_.end())
    {
        revisit_map_.emplace(key, PlaneVisitEntry{frame_id, 1.0});
        return 1.0;
    }
    const double df = (frame_id >= it->second.last_frame_id)
        ? static_cast<double>(frame_id - it->second.last_frame_id)
        : 0.0;
    const double decayed = it->second.visits * std::exp(-df / decay);
    const double scale = 1.0 + cfg.map_reuse_gain * std::log1p(std::max(0.0, decayed));
    it->second.last_frame_id = frame_id;
    it->second.visits = decayed + 1.0;
    return std::min(scale, 100.0);
}

SpatialCorrInfoResult SpatialCorrInfoEstimator::evaluate(
    const std::vector<SpatialPointMatch>& matches,
    const SpatialCorrInfoConfig& cfg,
    std::uint64_t frame_id,
    const Eigen::Matrix3d& R_wi,
    const Matrix6* G_pose_world_pos_imu_rot,
    double weighted_res_sq_sum,
    double weight_sq_sum)
{
    const auto t0 = std::chrono::steady_clock::now();
    SpatialCorrInfoResult out;
    if(matches.empty() || !isRotation(R_wi))
    {
        return out;
    }

    const double min_var = std::max(1e-6, cfg.min_point_rms_m * cfg.min_point_rms_m);
    const double sr2 = std::max(0.0, cfg.sigma_range_m * cfg.sigma_range_m);
    const double sa2 = std::max(0.0, cfg.sigma_ang_rad * cfg.sigma_ang_rad);
    const double min_cos = std::clamp(cfg.min_cos_incidence, 0.05, 1.0);

    // Count occupied spherical patches for C1 / C2 compatibility and diagnostics.
    // Fast O(m) 64-bit bitmask when range-invariant and az*el <= 64 (zero sort/alloc!).
    const bool use_esa = (cfg.mode != SpatialInfoModelMode::C1_FixedAnglePatch);
    const bool use_bitmask = (cfg.patch_range_base_m <= 0.0) &&
                             (cfg.patch_azimuth_bins * cfg.patch_elevation_bins <= 64);
    std::uint64_t patch_mask = 0ULL;
    if(!use_bitmask)
    {
        patch_key_scratch_.clear();
        patch_key_scratch_.reserve(matches.size());
    }
    int valid_m = 0;
    double res_sq_acc = 0.0;
    double w2_acc = 0.0;
    for(const auto& pt : matches)
    {
        if(!pt.p_world.allFinite() || !pt.n_world.allFinite() || !pt.r_world.allFinite())
            continue;
        const double n_norm = pt.n_world.norm();
        if(n_norm < 1e-6)
            continue;
        ++valid_m;
        const double w = (std::isfinite(pt.weight) && pt.weight > 0.0) ? pt.weight : 1.0;
        if(std::isfinite(pt.residual_m))
            res_sq_acc += w * w * pt.residual_m * pt.residual_m;
        w2_acc += w * w;
        const Eigen::Vector3d r_body = R_wi.transpose() * pt.r_world;
        if(use_bitmask)
        {
            const int bit = use_esa
                ? equalSolidAnglePatchBitIndex(r_body.x(), r_body.y(), r_body.z(),
                                               cfg.patch_azimuth_bins, cfg.patch_elevation_bins)
                : RelativeOdomPropagator::sphericalPatchBitIndex(
                      r_body.x(), r_body.y(), r_body.z(),
                      cfg.patch_azimuth_bins, cfg.patch_elevation_bins);
            if(bit >= 0 && bit < 64)
                patch_mask |= (1ULL << static_cast<std::uint32_t>(bit));
        }
        else
        {
            patch_key_scratch_.push_back(
                use_esa
                    ? equalSolidAnglePatchKey(r_body.x(), r_body.y(), r_body.z(),
                                              cfg.patch_azimuth_bins, cfg.patch_elevation_bins,
                                              cfg.patch_range_base_m)
                    : RelativeOdomPropagator::sphericalPatchKey(
                          r_body.x(), r_body.y(), r_body.z(),
                          cfg.patch_azimuth_bins, cfg.patch_elevation_bins,
                          cfg.patch_range_base_m));
        }
    }
    out.matched_points = valid_m;
    if(valid_m == 0)
        return out;

    if(use_bitmask)
    {
        out.occupied_patches = __builtin_popcountll(patch_mask);
    }
    else
    {
        std::sort(patch_key_scratch_.begin(), patch_key_scratch_.end());
        out.occupied_patches = static_cast<int>(
            std::unique(patch_key_scratch_.begin(), patch_key_scratch_.end()) -
            patch_key_scratch_.begin());
    }

    const double use_w2 = (weight_sq_sum > 1e-12) ? weight_sq_sum : std::max(1e-12, w2_acc);
    const double use_res_sq = (weighted_res_sq_sum > 0.0) ? weighted_res_sq_sum : res_sq_acc;
    const double empirical_mse = std::max(min_var, use_res_sq / use_w2);

    // Modes C1 & C2: global Empirical-Bayes macro-patch scaling (fixed-angle vs equal-solid-angle).
    if(cfg.mode == SpatialInfoModelMode::C1_FixedAnglePatch ||
       cfg.mode == SpatialInfoModelMode::C2_EqualSolidAnglePatch)
    {
        if(G_pose_world_pos_imu_rot)
        {
            out.I_world = RelativeOdomPropagator::computeEmpiricalBayesFisherWorld(
                *G_pose_world_pos_imu_rot, R_wi, valid_m, out.occupied_patches,
                use_res_sq, use_w2, cfg.min_point_rms_m);
        }
        else
        {
            Matrix6 G_world = Matrix6::Zero();
            for(const auto& pt : matches)
            {
                if(!pt.p_world.allFinite() || !pt.n_world.allFinite() || !pt.r_world.allFinite())
                    continue;
                const double n_norm = pt.n_world.norm();
                if(n_norm < 1e-6)
                    continue;
                const Eigen::Vector3d n = pt.n_world / n_norm;
                Eigen::Matrix<double, 6, 1> h;
                h.head<3>() = n;
                h.tail<3>() = pt.r_world.cross(n);
                const double w = (std::isfinite(pt.weight) && pt.weight > 0.0) ? pt.weight : 1.0;
                G_world.noalias() += (w * w) * (h * h.transpose());
            }
            const double spatial_corr_factor =
                std::max(1.0, static_cast<double>(valid_m) /
                                  static_cast<double>(std::max(1, out.occupied_patches)));
            const double sigma_eff_sq = spatial_corr_factor * empirical_mse;
            out.I_world = (static_cast<double>(valid_m) / use_w2) * G_world /
                          std::max(1e-9, sigma_eff_sq);
            out.I_world = (0.5 * (out.I_world + out.I_world.transpose())).eval();
        }
        const auto t1 = std::chrono::steady_clock::now();
        out.compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return out;
    }

    // Mode C0: strictly independent per-point range/incidence variance (no correlation discounting).
    if(cfg.mode == SpatialInfoModelMode::C0_Independent)
    {
        Matrix6 I_ind = Matrix6::Zero();
        for(const auto& pt : matches)
        {
            if(!pt.p_world.allFinite() || !pt.n_world.allFinite() || !pt.r_world.allFinite())
                continue;
            const double n_norm = pt.n_world.norm();
            if(n_norm < 1e-6)
                continue;
            const Eigen::Vector3d n = pt.n_world / n_norm;
            const double rho = std::max(0.1, pt.r_world.norm());
            const double cos_inc = std::max(min_cos, std::abs(n.dot(pt.r_world) / rho));
            const double var_i = std::max(
                empirical_mse, sr2 + (rho * rho * sa2) / (cos_inc * cos_inc));
            Eigen::Matrix<double, 6, 1> h;
            h.head<3>() = n;
            h.tail<3>() = pt.r_world.cross(n);
            I_ind.noalias() += (1.0 / std::max(1e-9, var_i)) * (h * h.transpose());
        }
        out.I_world = (0.5 * (I_ind + I_ind.transpose())).eval();
        const auto t1 = std::chrono::steady_clock::now();
        out.compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return out;
    }

    // Modes C3 & C4 (Option B): O(m) zero-sort, zero-hash per-equal-solid-angle-macro-facet
    // 3x3 Woodbury marginalization. Naturally bounded to <= 60 facets matching physical DOF.
    const int az_n = std::clamp(cfg.patch_azimuth_bins, 4, 180);
    const int el_n = std::clamp(cfg.patch_elevation_bins, 2, 90);
    const int n_facets = az_n * el_n;
    const bool use_fixed_facets = (n_facets <= 64 && cfg.patch_range_base_m <= 0.0);

    struct FacetAccum
    {
        int count = 0;
        double w_sum = 0.0;
        Eigen::Vector3d c_acc = Eigen::Vector3d::Zero();
        Eigen::Vector3d n_acc = Eigen::Vector3d::Zero();
        Eigen::Vector3d c_j = Eigen::Vector3d::Zero();
        Eigen::Vector3d n_j = Eigen::Vector3d::UnitZ();
        Eigen::Vector3d u_j = Eigen::Vector3d::UnitX();
        Eigen::Vector3d v_j = Eigen::Vector3d::UnitY();
        Matrix6 S_HH = Matrix6::Zero();
        Eigen::Matrix<double, 6, 3> S_HB = Eigen::Matrix<double, 6, 3>::Zero();
        Eigen::Matrix3d S_BB = Eigen::Matrix3d::Zero();
        // Fast rank-1 cache when count == 1
        Eigen::Matrix<double, 6, 1> h_single = Eigen::Matrix<double, 6, 1>::Zero();
        double var_single = 1.0;
    };

    const bool use_cross_frame = (cfg.mode == SpatialInfoModelMode::C4_WoodburyPlusCrossFrame);
    if(use_cross_frame)
    {
        pruneRevisitMapIfNeeded(frame_id, cfg);
    }

    // Empirical-Bayes floor consistent with C1/C2 so per-facet offset variance never undercuts
    // observed scan residual variance while preserving exact analytical saturation when res <= tau_d.
    const double base_tau_d2 = std::max(std::max(1e-8, cfg.tau_d_m * cfg.tau_d_m), empirical_mse);
    const double base_sig_n2 = std::max(1e-8, cfg.sigma_n_rad * cfg.sigma_n_rad);

    Matrix6 I_total = Matrix6::Zero();
    int plane_count = 0;
    double scale_sum = 0.0;

    if(use_fixed_facets)
    {
        std::array<FacetAccum, 64> facets;
        sorted_scratch_.clear();
        sorted_scratch_.reserve(static_cast<std::size_t>(valid_m));

        // Pass 1: O(m) bucket assignment into <=64 equal-solid-angle macro-facets
        for(const auto& pt : matches)
        {
            if(!pt.p_world.allFinite() || !pt.n_world.allFinite() || !pt.r_world.allFinite())
                continue;
            const double n_norm = pt.n_world.norm();
            if(n_norm < 1e-6)
                continue;
            const Eigen::Vector3d n = pt.n_world / n_norm;
            const double rho = std::max(0.1, pt.r_world.norm());
            const double cos_inc = std::max(min_cos, std::abs(n.dot(pt.r_world) / rho));
            const double var_i = std::max(
                empirical_mse, sr2 + (rho * rho * sa2) / (cos_inc * cos_inc));
            const Eigen::Vector3d r_body = R_wi.transpose() * pt.r_world;
            const int bit = std::clamp(
                equalSolidAnglePatchBitIndex(r_body.x(), r_body.y(), r_body.z(), az_n, el_n),
                0, n_facets - 1);
            const double w = 1.0 / std::max(1e-9, var_i);

            FacetAccum& fa = facets[static_cast<std::size_t>(bit)];
            ++fa.count;
            fa.w_sum += w;
            fa.c_acc.noalias() += w * pt.p_world;
            fa.n_acc.noalias() += w * n;
            if(fa.count == 1)
            {
                fa.h_single.head<3>() = n;
                fa.h_single.tail<3>() = pt.r_world.cross(n);
                fa.var_single = std::max(1e-9, var_i);
            }

            SortablePoint sp;
            sp.key = static_cast<std::uint64_t>(bit);
            sp.p_w = pt.p_world;
            sp.n_w = n;
            sp.r_w = pt.r_world;
            sp.var_i = std::max(1e-9, var_i);
            sorted_scratch_.push_back(sp);
        }

        // Finalize centroid & tangent basis once per occupied facet (<= 60 facets)
        for(int f = 0; f < n_facets; ++f)
        {
            FacetAccum& fa = facets[static_cast<std::size_t>(f)];
            if(fa.count >= 2 && fa.w_sum > 1e-12 && fa.n_acc.norm() > 1e-6)
            {
                fa.c_j = fa.c_acc / fa.w_sum;
                fa.n_j = fa.n_acc.normalized();
                buildPlaneTangentBasis(fa.n_j, fa.u_j, fa.v_j);
            }
        }

        // Pass 2: O(m) streaming accumulation of S_HH, S_HB, S_BB across facets (no sort!)
        for(const auto& sp : sorted_scratch_)
        {
            FacetAccum& fa = facets[static_cast<std::size_t>(sp.key)];
            if(fa.count < 2 || fa.w_sum <= 1e-12 || fa.n_acc.norm() <= 1e-6)
                continue;
            const double w = 1.0 / sp.var_i;
            Eigen::Matrix<double, 6, 1> h;
            h.head<3>() = sp.n_w;
            h.tail<3>() = sp.r_w.cross(sp.n_w);
            const Eigen::Vector3d dp = sp.p_w - fa.c_j;
            const Eigen::Vector3d b(fa.u_j.dot(dp), fa.v_j.dot(dp), 1.0);
            fa.S_HH.noalias() += w * (h * h.transpose());
            fa.S_HB.noalias() += w * (h * b.transpose());
            fa.S_BB.noalias() += w * (b * b.transpose());
        }

        // Final 3x3 Woodbury marginalization per occupied facet (<= 60 solves, <= 60 hash lookups)
        for(int f = 0; f < n_facets; ++f)
        {
            const FacetAccum& fa = facets[static_cast<std::size_t>(f)];
            if(fa.count == 0)
                continue;
            if(fa.count == 1)
            {
                const double revisit_scale = use_cross_frame
                    ? updateAndGetRevisitScale(
                          quantizePhysicalPlaneKey(fa.c_acc / std::max(1e-12, fa.w_sum),
                                                   fa.h_single.head<3>(), cfg),
                          frame_id, cfg)
                    : 1.0;
                scale_sum += revisit_scale;
                ++plane_count;
                const double w_eff = 1.0 / (fa.var_single + base_tau_d2 * revisit_scale);
                I_total.noalias() += w_eff * (fa.h_single * fa.h_single.transpose());
                continue;
            }
            if(fa.w_sum <= 1e-12 || fa.n_acc.norm() <= 1e-6)
                continue;

            const double revisit_scale = use_cross_frame
                ? updateAndGetRevisitScale(quantizePhysicalPlaneKey(fa.c_j, fa.n_j, cfg), frame_id, cfg)
                : 1.0;
            scale_sum += revisit_scale;
            ++plane_count;

            Eigen::Matrix3d M = 0.5 * (fa.S_BB + fa.S_BB.transpose());
            M(0, 0) += 1.0 / (base_sig_n2 * revisit_scale);
            M(1, 1) += 1.0 / (base_sig_n2 * revisit_scale);
            M(2, 2) += 1.0 / (base_tau_d2 * revisit_scale);
            Eigen::LDLT<Eigen::Matrix3d> ldlt(M);
            if(ldlt.info() == Eigen::Success)
            {
                const Eigen::Matrix<double, 3, 6> X = ldlt.solve(fa.S_HB.transpose());
                if(X.allFinite())
                {
                    Matrix6 I_j = fa.S_HH - fa.S_HB * X;
                    I_j = (0.5 * (I_j + I_j.transpose())).eval();
                    if(I_j.allFinite())
                    {
                        I_total.noalias() += I_j;
                    }
                }
            }
        }
    }
    else
    {
        // General fallback when n_facets > 64 or range-octave splitting is enabled.
        sorted_scratch_.clear();
        sorted_scratch_.reserve(static_cast<std::size_t>(valid_m));
        for(const auto& pt : matches)
        {
            if(!pt.p_world.allFinite() || !pt.n_world.allFinite() || !pt.r_world.allFinite())
                continue;
            const double n_norm = pt.n_world.norm();
            if(n_norm < 1e-6)
                continue;
            const Eigen::Vector3d n = pt.n_world / n_norm;
            const double rho = std::max(0.1, pt.r_world.norm());
            const double cos_inc = std::max(min_cos, std::abs(n.dot(pt.r_world) / rho));
            const double var_i = std::max(
                empirical_mse, sr2 + (rho * rho * sa2) / (cos_inc * cos_inc));
            const Eigen::Vector3d r_body = R_wi.transpose() * pt.r_world;
            SortablePoint sp;
            sp.key = equalSolidAnglePatchKey(
                r_body.x(), r_body.y(), r_body.z(), az_n, el_n, cfg.patch_range_base_m);
            sp.p_w = pt.p_world;
            sp.n_w = n;
            sp.r_w = pt.r_world;
            sp.var_i = std::max(1e-9, var_i);
            sorted_scratch_.push_back(sp);
        }
        std::sort(sorted_scratch_.begin(), sorted_scratch_.end(),
                  [](const SortablePoint& a, const SortablePoint& b) { return a.key < b.key; });
        const std::size_t n_pts = sorted_scratch_.size();
        std::size_t begin = 0;
        while(begin < n_pts)
        {
            const std::uint64_t key = sorted_scratch_[begin].key;
            std::size_t end = begin + 1;
            while(end < n_pts && sorted_scratch_[end].key == key)
                ++end;
            if(end - begin == 1u)
            {
                const SortablePoint& sp = sorted_scratch_[begin];
                const double revisit_scale = use_cross_frame
                    ? updateAndGetRevisitScale(quantizePhysicalPlaneKey(sp.p_w, sp.n_w, cfg), frame_id, cfg)
                    : 1.0;
                scale_sum += revisit_scale;
                ++plane_count;
                Eigen::Matrix<double, 6, 1> h;
                h.head<3>() = sp.n_w;
                h.tail<3>() = sp.r_w.cross(sp.n_w);
                I_total.noalias() += (1.0 / (sp.var_i + base_tau_d2 * revisit_scale)) * (h * h.transpose());
                begin = end;
                continue;
            }
            Eigen::Vector3d c_j = Eigen::Vector3d::Zero();
            Eigen::Vector3d n_acc = Eigen::Vector3d::Zero();
            double w_sum = 0.0;
            for(std::size_t i = begin; i < end; ++i)
            {
                const double w = 1.0 / sorted_scratch_[i].var_i;
                c_j.noalias() += w * sorted_scratch_[i].p_w;
                n_acc.noalias() += w * sorted_scratch_[i].n_w;
                w_sum += w;
            }
            if(w_sum > 1e-12 && n_acc.norm() > 1e-6)
            {
                c_j /= w_sum;
                const Eigen::Vector3d n_j = n_acc.normalized();
                Eigen::Vector3d u_j, v_j;
                buildPlaneTangentBasis(n_j, u_j, v_j);
                Matrix6 S_HH = Matrix6::Zero();
                Eigen::Matrix<double, 6, 3> S_HB = Eigen::Matrix<double, 6, 3>::Zero();
                Eigen::Matrix3d S_BB = Eigen::Matrix3d::Zero();
                for(std::size_t i = begin; i < end; ++i)
                {
                    const SortablePoint& sp = sorted_scratch_[i];
                    const double w = 1.0 / sp.var_i;
                    Eigen::Matrix<double, 6, 1> h;
                    h.head<3>() = sp.n_w;
                    h.tail<3>() = sp.r_w.cross(sp.n_w);
                    const Eigen::Vector3d dp = sp.p_w - c_j;
                    const Eigen::Vector3d b(u_j.dot(dp), v_j.dot(dp), 1.0);
                    S_HH.noalias() += w * (h * h.transpose());
                    S_HB.noalias() += w * (h * b.transpose());
                    S_BB.noalias() += w * (b * b.transpose());
                }
                const double revisit_scale = use_cross_frame
                    ? updateAndGetRevisitScale(quantizePhysicalPlaneKey(c_j, n_j, cfg), frame_id, cfg)
                    : 1.0;
                scale_sum += revisit_scale;
                ++plane_count;
                Eigen::Matrix3d M = 0.5 * (S_BB + S_BB.transpose());
                M(0, 0) += 1.0 / (base_sig_n2 * revisit_scale);
                M(1, 1) += 1.0 / (base_sig_n2 * revisit_scale);
                M(2, 2) += 1.0 / (base_tau_d2 * revisit_scale);
                Eigen::LDLT<Eigen::Matrix3d> ldlt(M);
                if(ldlt.info() == Eigen::Success)
                {
                    const Eigen::Matrix<double, 3, 6> X = ldlt.solve(S_HB.transpose());
                    if(X.allFinite())
                    {
                        Matrix6 I_j = S_HH - S_HB * X;
                        I_j = (0.5 * (I_j + I_j.transpose())).eval();
                        if(I_j.allFinite())
                            I_total.noalias() += I_j;
                    }
                }
            }
            begin = end;
        }
    }

    I_total = (0.5 * (I_total + I_total.transpose())).eval();
    // Guard against tiny negative roundoff eigenvalues while preserving exact PSD matrix.
    Eigen::SelfAdjointEigenSolver<Matrix6> es(I_total);
    if(es.info() == Eigen::Success && es.eigenvalues().allFinite())
    {
        if(es.eigenvalues().minCoeff() < 0.0)
        {
            I_total = es.eigenvectors() * es.eigenvalues().cwiseMax(0.0).asDiagonal() *
                      es.eigenvectors().transpose();
            I_total = (0.5 * (I_total + I_total.transpose())).eval();
        }
    }
    out.I_world = I_total.allFinite() ? I_total : Matrix6::Zero();
    out.physical_planes = plane_count;
    out.mean_revisit_scale = (plane_count > 0) ? (scale_sum / plane_count) : 1.0;

    const auto t1 = std::chrono::steady_clock::now();
    out.compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

} // namespace pgo
