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
#include <Eigen/src/Geometry/Transform.h>
#include <gtsam/linear/NoiseModel.h>
#include <pcl/impl/point_types.hpp>
#ifndef POSE_GRAPH_H_
#define POSE_GRAPH_H_
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <common_lib.h>

#include <condition_variable>
#include<atomic>
#include <cstddef>
#include <limits>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#include <gtsam/inference/Symbol.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

struct KeyFrameData {
    std::size_t id  = 0;
    double stamp    = 0.0;
    Eigen::Isometry3d odom_pose_lidar   = Eigen::Isometry3d::Identity();
    pcl::PointCloud<pcl::PointXYZINormal>::Ptr cloud_lidar;

    void reset(void)
    {
        id    = 0;
        stamp = 0.0;
        odom_pose_lidar = Eigen::Isometry3d::Identity();
        cloud_lidar.reset();
    }
};

struct PgoConfig {
    bool enabled                 = false;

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
};

struct LoopConstraint {
    std::size_t source_id = 0;
    std::size_t target_id = 0;
    Eigen::Isometry3d relative_pose = Eigen::Isometry3d::Identity();
    double fitness_score = std::numeric_limits<double>::infinity();
    int inlier_count = 0;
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
    void enqueueKeyframe(KeyFrameData keyframe);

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
    void addOdomFactor(const vector<double> sigma, const KeyFrameData& previous, const KeyFrameData& current);
    std::vector<std::size_t> detectLoopCandidates(const KeyFrameData& current) const;
    pcl::PointCloud<pcl::PointXYZINormal>::Ptr buildCandidatesSubmap(std::size_t candidate_index) const;
    bool verifyLoopByRegistration(const KeyFrameData& current, std::size_t candidate_index, LoopConstraint& constraint) const;
    // gtsam::noiseModel::Diagonal::shared_ptr calculateDynamicNoiseModel(const LoopConstraint& constraint) const;
    void updateIsam();
    void updateMapToOdomCorrection();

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
};


#endif // POSE_GRAPH_H_
