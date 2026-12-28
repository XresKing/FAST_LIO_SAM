#ifndef FAST_LIO_SPATIAL_CORR_INFO_HPP
#define FAST_LIO_SPATIAL_CORR_INFO_HPP

#include <Eigen/Dense>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace pgo
{

using Matrix6 = Eigen::Matrix<double, 6, 6>;

enum class SpatialInfoModelMode
{
    C0_Independent,
    C1_FixedAnglePatch,
    C2_EqualSolidAnglePatch,
    C3_WoodburySharedPlane,
    C4_WoodburyPlusCrossFrame
};

SpatialInfoModelMode parseSpatialInfoModelMode(const std::string& name);
const char* spatialInfoModelModeName(SpatialInfoModelMode mode) noexcept;

struct SpatialCorrInfoConfig
{
    // Automatic default selection after v0.7.1 C0-C4 ablation: C2 matches/beats C1 everywhere
    // with zero latency overhead and equal-solid-angle uniformity; C3/C4 remain ablatable.
    SpatialInfoModelMode mode = SpatialInfoModelMode::C2_EqualSolidAnglePatch;

    // Physical plane patch covariance priors (shared nuisance parameters per patch)
    double tau_d_m = 0.025;          // Shared plane offset std (m)
    double sigma_n_rad = 0.025;      // Shared plane normal tilt std (rad)
    double sigma_range_m = 0.015;    // Independent range noise std (m)
    double sigma_ang_rad = 0.002;    // Angular beam/incidence noise coefficient (rad)
    double min_point_rms_m = 0.015;  // Floor on per-point noise std (m)
    double min_cos_incidence = 0.15; // Clamp on |n . view_dir| to avoid blow-up at grazing angles

    // Physical plane quantization (world frame)
    double plane_offset_bin_m = 0.75;
    double macro_cell_m = 6.0;
    int normal_az_bins = 12;
    int normal_el_bins = 6;

    // C4 cross-frame map-reuse inflation
    double map_reuse_gain = 0.5;
    double revisit_decay_frames = 50.0;
    std::size_t max_tracked_planes = 4096;

    // C1/C2 spherical-frustum patch binning
    int patch_azimuth_bins = 10;
    int patch_elevation_bins = 6;
    double patch_range_base_m = 0.0;
};

struct SpatialPointMatch
{
    Eigen::Vector3d p_world = Eigen::Vector3d::Zero();
    Eigen::Vector3d n_world = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d r_world = Eigen::Vector3d::Zero(); // p_world - t_wi
    double residual_m = 0.0;
    double weight = 1.0;
};

struct SpatialCorrInfoResult
{
    Matrix6 I_world = Matrix6::Zero(); // In world [dp_W, dtheta_W] tangent coordinates
    int matched_points = 0;
    int occupied_patches = 0;
    int physical_planes = 0;
    double mean_revisit_scale = 1.0;
    double compute_ms = 0.0;
};

struct EqualSolidAnglePatchIndex
{
    int az = 0;
    int el = 0;
    int r = 0;
};

EqualSolidAnglePatchIndex equalSolidAnglePatchIndex(double x,
                                                    double y,
                                                    double z,
                                                    int azimuth_bins = 10,
                                                    int elevation_bins = 6,
                                                    double range_base_m = 0.0) noexcept;

int equalSolidAnglePatchBitIndex(double x,
                                 double y,
                                 double z,
                                 int azimuth_bins = 10,
                                 int elevation_bins = 6) noexcept;

std::uint32_t equalSolidAnglePatchKey(double x,
                                      double y,
                                      double z,
                                      int azimuth_bins = 10,
                                      int elevation_bins = 6,
                                      double range_base_m = 0.0) noexcept;

/**
 * @brief M4 (v0.7.1): O(m) streaming spatially correlated directional measurement
 *        information estimator using 3x3 Woodbury marginalization of shared per-patch
 *        plane parameters (offset + 2D normal tangent) and optional cross-frame revisit decay.
 *        Read-only side branch wrt frontend IESKF.
 */
class SpatialCorrInfoEstimator
{
public:
    SpatialCorrInfoEstimator() = default;

    void reset() noexcept;

    /**
     * @brief Quantizes a world-frame point+normal onto a deterministic 60-bit physical plane key.
     */
    static std::uint64_t quantizePhysicalPlaneKey(const Eigen::Vector3d& p_world,
                                                  const Eigen::Vector3d& n_world,
                                                  const SpatialCorrInfoConfig& cfg) noexcept;

    /**
     * @brief Computes a deterministic orthonormal tangent basis (u, v) orthogonal to unit normal n.
     */
    static void buildPlaneTangentBasis(const Eigen::Vector3d& n_unit,
                                       Eigen::Vector3d& u_out,
                                       Eigen::Vector3d& v_out) noexcept;

    /**
     * @brief Evaluates spatially correlated 6x6 Fisher information in world [dp_W, dtheta_W].
     *        For C1_FixedAnglePatch, falls back to caller-supplied Empirical-Bayes matrix if
     *        needed or computes identical scaling directly from G_pose_world_pos_imu_rot.
     */
    SpatialCorrInfoResult evaluate(const std::vector<SpatialPointMatch>& matches,
                                   const SpatialCorrInfoConfig& cfg,
                                   std::uint64_t frame_id,
                                   const Eigen::Matrix3d& R_wi,
                                   const Matrix6* G_pose_world_pos_imu_rot = nullptr,
                                   double weighted_res_sq_sum = 0.0,
                                   double weight_sq_sum = 0.0);

    std::size_t trackedPlaneCount() const noexcept { return revisit_map_.size(); }

private:
    struct PlaneVisitEntry
    {
        std::uint64_t last_frame_id = 0;
        double visits = 0.0;
    };

    struct SortablePoint
    {
        std::uint64_t key = 0;
        Eigen::Vector3d p_w = Eigen::Vector3d::Zero();
        Eigen::Vector3d n_w = Eigen::Vector3d::UnitZ();
        Eigen::Vector3d r_w = Eigen::Vector3d::Zero();
        double var_i = 1e-4;
    };

    double updateAndGetRevisitScale(std::uint64_t key,
                                    std::uint64_t frame_id,
                                    const SpatialCorrInfoConfig& cfg);

    void pruneRevisitMapIfNeeded(std::uint64_t frame_id, const SpatialCorrInfoConfig& cfg);

    std::unordered_map<std::uint64_t, PlaneVisitEntry> revisit_map_;
    std::vector<SortablePoint> sorted_scratch_;
    std::vector<std::uint32_t> patch_key_scratch_;
};

} // namespace pgo

#endif // FAST_LIO_SPATIAL_CORR_INFO_HPP
