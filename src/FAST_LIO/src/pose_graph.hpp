/***
 * This file is an extension of FAST-LIO2.
 * Developer: XresKing Howard <XresKing1109935337@outlook.com>

 * This file implements loop detection and pose graph optimization.
 * As non-invasively modifying pgo seemed impossible, I will do serveal 
 * changes to originanl code of FAST-LIO2(mainly in laserMapping.cpp and its
 * includes), each change begin with the same annotate and also end with
 * the same.
 ****/
 /****
 * [PGO MODIFICATION BEGIN: graph]
 ****/
 /*
  🟦🟦🟦🟦🟦🟦🟦
  🟦🟦🟫🟫🟫🟦🟦
  🟦🟦⬛️🟫⬛️🟦🟦
  🟦🟦🟫🟫🟫🟦🟦
  🟦🟫🟨🟨🟨🟫🟦
  🟦🟫🟨24🟨🟫🟦
  🟦🏀🟨🟨🟨🟫🟦
  🟦🟦🟫🟦🟫🟦🟦
  🟦🟦🟫🟦🟫🟦🟦
  🟦🟦🟦🟦🟦🟦🟦
  */
  /****
 * [PGO MODIFICATION END: graph]
 ****/
#include <Eigen/Geometry>
#include <Eigen/src/Core/Matrix.h>
#include <gtsam/linear/NoiseModel.h>
#include <pcl/point_types.h>
#ifndef POSE_GRAPH_H_
#define POSE_GRAPH_H_
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <common_lib.h>
#include "pgo_measurements.hpp"

#include <condition_variable>
#include<atomic>
#include <cstddef>
#include <limits>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>
#include <fstream>

#include <gtsam/inference/Symbol.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/navigation/AttitudeFactor.h>

struct KeyFrameData {
    std::size_t id = 0;
    double stamp = 0.0;

    Eigen::Isometry3d odom_pose_lidar = Eigen::Isometry3d::Identity();
    pcl::PointCloud<pcl::PointXYZINormal>::Ptr cloud_lidar;

    bool degen_valid = false;
    std::uint64_t frontend_frame_id = 0;
    pgo::GeometrySnapshot geometry;
    pgo::IntervalCovariance interval;
    pgo::GravityObservation gravity;
    Eigen::Isometry3d imu_T_lidar = Eigen::Isometry3d::Identity();

    Eigen::Vector3d lambda_t = Eigen::Vector3d::Ones();
    Eigen::Vector3d lambda_r = Eigen::Vector3d::Ones();

    Eigen::Matrix3d V_t_lidar = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d V_r_lidar = Eigen::Matrix3d::Identity();
    Eigen::Vector3d e_z_lidar = Eigen::Vector3d::UnitZ();

    Eigen::Vector3d acc_filtered_lidar = Eigen::Vector3d(0.0, 0.0, 9.81);
    bool acc_steady = false;

    void reset(void)
    {
        id    = 0;
        stamp = 0.0;
        odom_pose_lidar = Eigen::Isometry3d::Identity();
        cloud_lidar.reset();

        degen_valid = false;
        frontend_frame_id = 0;
        geometry = pgo::GeometrySnapshot();
        interval = pgo::IntervalCovariance();
        gravity = pgo::GravityObservation();
        imu_T_lidar.setIdentity();
        lambda_t.setOnes();
        lambda_r.setOnes();
        V_t_lidar.setIdentity();
        V_r_lidar.setIdentity();
        e_z_lidar = Eigen::Vector3d::UnitZ();
        acc_filtered_lidar = Eigen::Vector3d(0.0, 0.0, 9.81);
        acc_steady = false;
    }
};

struct PgoConfig {
    bool enabled                 = false;
    // Empty disables diagnostics. Mapper supplies a unique run directory.
    std::string diagnostics_directory;

    double keyframe_distance     = 1.0;
    double keyframe_angle_deg    = 10.0;
    double keyframe_max_interval = 2.0;
    double keyframe_voxel_leaf   = 0.4;
    
    bool enable_loop_factors     = false;
    int loop_min_index_gap       = 50;
    int loop_candidate_num       = 5;
    int loop_submap_half_width   = 10;
    double loop_min_time_gap     = 30.0;
    double loop_search_radius    = 15.0;

    int icp_max_iterations       = 50;
    int icp_min_inliers          = 150;
    double icp_min_inlier_ratio  = 0.2;
    double icp_max_correspondence= 1.5;
    double icp_fitness_threshold = 0.25;
    double gicp_voxel_leaf       = 0.3;

    bool publish_global_map      = true;
    double global_map_voxel_lear = 0.1;
    bool enable_gravity_factors = false;
    double gravity_factor_sigma_deg = 3.0;
    pgo::CovarianceConfig odom_covariance;
    double gravity_max_imu_age = 0.05;
    double gravity_max_acc_norm_error = 0.35;
    double gravity_max_acc_std = 0.25;
    double gravity_max_gyr_norm = 0.15;
};

struct LoopConstraint {
    std::size_t source_id = 0;
    std::size_t target_id = 0;
    Eigen::Isometry3d relative_pose = Eigen::Isometry3d::Identity();
    double fitness_score = std::numeric_limits<double>::infinity();
    int inlier_count = 0;
    double inlier_ratio = 0.0;
    bool converged = false;
    bool verified = false;
    std::string rejection_reason = "not_attempted";
    Eigen::Isometry3d initial_relative_pose = Eigen::Isometry3d::Identity();
    std::size_t source_points = 0;
    std::size_t target_points = 0;
    double registration_ms = 0.0;
};

struct PgoSnapshot {
    std::size_t version = 0;
    Eigen::Isometry3d map_to_odom = Eigen::Isometry3d::Identity();
    std::vector<KeyFrameData> keyframes;
    std::vector<Eigen::Isometry3d> optimized_poses;
    std::vector<LoopConstraint> loop_constraints;
};

class PgoBackend 
{
public:
    explicit PgoBackend(const PgoConfig& config);
    ~PgoBackend();

    void start();
    void stop();
    bool enqueueKeyframe(KeyFrameData keyframe);

    bool getMapToOdom(Eigen::Isometry3d& map_to_odom) const;
    bool getSnapShot(PgoSnapshot& snapshot) const;
    std::vector<Eigen::Isometry3d> getOptimizedPoses() const;
    std::vector<KeyFrameData> getKeyframesSnapshot() const;
    std::vector<LoopConstraint> getLoopConstraints() const;
    bool isKeyframe() const;
    void setKeyframe(bool flg);
    std::size_t getGraphVersion() const {return graph_version_.load(std::memory_order_acquire);};

private:
    void workerLoop();
    void processKeyframe(const KeyFrameData& keyframe);
    void addOdomFactor(const KeyFrameData& previous, const KeyFrameData& current);
    void addOdomFactor(const gtsam::SharedNoiseModel &odom_noise, const KeyFrameData& previous, const KeyFrameData& current);
    std::vector<std::size_t> detectLoopCandidates(const KeyFrameData& current) const;
    pcl::PointCloud<pcl::PointXYZINormal>::Ptr buildCandidatesSubmap(std::size_t candidate_index) const;
    bool verifyLoopByRegistration(const KeyFrameData& current, std::size_t candidate_index, LoopConstraint& constraint) const;
    // gtsam::noiseModel::Diagonal::shared_ptr calculateDynamicNoiseModel(const LoopConstraint& constraint) const;
    void updateIsam();
    void updateMapToOdomCorrection();
    void initializeDiagnostics();
    void writeOptimizationDiagnostics(std::size_t candidate_count);
    void writeLoopDiagnostic(const KeyFrameData& current, const LoopConstraint& loop,
                             bool selected);
    void writeFactorDiagnostic(const char* type, std::size_t from, std::size_t to,
                               const Eigen::Isometry3d& measurement,
                               const pgo::Matrix6& covariance, const char* noise_status = "configured");
    void writeResidualDiagnostics(const gtsam::NonlinearFactorGraph& factors,
                                  const gtsam::Values& values, const char* phase,
                                  std::size_t offset = 0);

private:
    PgoConfig config_;
    std::thread worker_thread_;
    std::atomic<bool> running_{false};
    std::atomic<std::size_t> next_keyframe_id_{0};

    std::queue<KeyFrameData> keyframe_queue_;
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;

    mutable std::mutex graph_mutex_;
    std::vector<KeyFrameData> keyframes_;
    std::vector<LoopConstraint> loop_constraints_;
    Eigen::Isometry3d map_to_odom_ = Eigen::Isometry3d::Identity();
    
    std::atomic<std::size_t> graph_version_{0};
    bool is_keyframe_ = false;

    gtsam::ISAM2 isam_;
    gtsam::NonlinearFactorGraph graph_;
    gtsam::Values initial_estimates_;
    gtsam::Values optimized_estimates_;
    bool gravity_reference_initialized_ = false;
    gtsam::Unit3 gravity_reference_map_ = gtsam::Unit3(0.0, 0.0, 1.0);
    std::ofstream keyframe_log_, pose_history_log_, batch_log_, factor_log_;
    std::ofstream loop_log_, gravity_log_, residual_log_;
};


#endif // POSE_GRAPH_H_
