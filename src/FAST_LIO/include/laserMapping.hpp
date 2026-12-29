#ifndef LASER_MAPPING_HPP_
#define LASER_MAPPING_HPP_

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <omp.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <ros/console.h>
#include <ros/publisher.h>
#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/PointCloud2.h>
#include <std_msgs/Float32MultiArray.h>
#include <std_msgs/Float64MultiArray.h>
#include <tf/transform_broadcaster.h>
#include <tf/transform_datatypes.h>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>

#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>

#include <livox_ros_driver2/CustomMsg.h>

#include "common_lib.h"
#include "c1_keyframe.hpp"
#include "c2_map_gate.hpp"
#include "degenerate_aware_module.hpp"
#include "dynamic_keyframe.hpp"
#include "inertial_takeover.hpp"
#include "integrity_monitor.hpp"
#include "pgo_measurements.hpp"
#include "pose_graph.hpp"
#include "preprocess.h"
#include "relative_odom_propagator.hpp"
#include "spatial_corr_info.hpp"
#include "use-ikfom.hpp"
#include "frontend_map_backend.hpp"
#include "voxel_plane_map.hpp"

#define INIT_TIME (0.1)
#define LASER_POINT_COV (0.001)
#define MAXN (720000)
#define PUBFRAME_PERIOD (20)

class ImuProcess;

/**
 * @brief LaserMapper 类封装了 FAST-LIO2 的核心前端里程计、局部地图构建、
 *        退化感知诊断与位姿先验加权更新，以及位姿图优化（PGO）后端的数据喂送与全局发布接口。
 */
class LaserMapper
{
public:
    /**
   * @brief 构造函数，初始化基础参数、动态模型及全局单例指针
   * @param nh ROS 节点句柄引用
   */
    explicit LaserMapper(ros::NodeHandle& nh);
    LaserMapper(const LaserMapper&) = delete;
    LaserMapper& operator=(const LaserMapper&) = delete;

    /**
   * @brief 析构函数，负责安全终止 PGO 后端线程、释放全局资源与文件句柄
   */
    ~LaserMapper();

    /**
   * @brief 初始化 ROS 订阅者与发布者（LiDAR、IMU 回调及各类调试/状态话题）
   * @param nh ROS 节点句柄引用
   */
    void initializeSubscribersAndPublishers(ros::NodeHandle& nh);

    /**
   * @brief 初始化算法运行所需的各子组件（滤波器、外参、IKFoM 滤波器、PGO
   * 后端实例等）
   */
    void initializeComponents();

    /**
   * @brief 初始化调试输出文件与日志落盘流
   */
    void initializeFiles();

    /**
   * @brief 从 ROS 参数服务器载入系统运行配置
   * @param nh ROS 节点句柄引用
   */
    void readParameters(ros::NodeHandle& nh);

    /**
   * @brief 主循环处理函数，处理数据同步、状态估计、局部地图维护及关键帧提交流程
   */
    void run();

    /**
   * @brief 触发安全退出流程，通知条件变量并终止事件循环
   */
    void requestExit();

    /**
   * @brief 静态信号处理回调，用于捕获 SIGINT
   * 等系统信号并触发当前单例实例安全退出
   * @param sig 捕获到的信号编号
   */
    static void sigHandle(int sig);

    // =========================================================================
    // 外部查询与模块解耦接口（对齐 FAST-LIVO2 与 PGO 扩展规范）
    // =========================================================================

    /**
   * @brief 获取当前帧 LiDAR 传感器在世界坐标系（camera_init / odom）下的
   * Isometry3d 位姿 计算方式: T_odom_lidar = T_odom_body * T_body_lidar
   * @return 当前 LiDAR 的 Isometry3d 位姿变换
   */
    Eigen::Isometry3d getCurrentOdomLidarPose() const;
    Eigen::Vector3d getCurrentLidarVelOdom() const;

    /**
   * @brief 获取当前帧 LiDAR 传感器在世界坐标系下的旋转矩阵与平移向量
   * @param[out] rot 当前 LiDAR 旋转矩阵
   * @param[out] pos 当前 LiDAR 平移向量
   */
    void getCurrentOdomLidarPose(Eigen::Matrix3d& rot,
                                 Eigen::Vector3d& pos) const;

    /**
   * @brief 获取当前 ESEKFOM 最优状态估计结构体
   * @return state_ikfom 当前估计状态
   */
    state_ikfom getCurrentState() const;

    /**
   * @brief
   * 评估当前帧是否满足关键帧选择门限（平移/旋转/时间），并在满足时深拷贝点云并提交给
   * PGO 后端
   * @param stamp 当前帧时间戳
   */
    void submitKeyframeIfNeeded(double stamp, bool ieskf_committed = true);

    /**
   * @brief 查询 PGO 后端的最新优化结果（若有更新），发布 map -> odom
   * TF、优化全局轨迹及全局地图点云
   * @param stamp 当前时间戳
   */
    void publishPgoResults(const ros::Time& stamp);
    void updateIntegrityAndLog(double stamp, bool ieskf_committed, bool cloud_empty);
    void writeIntegritySummary();

private:
    // =========================================================================
    // 传感器数据回调与同步
    // =========================================================================

    /**
   * @brief 标准 PointCloud2 格式点云 ROS 回调函数
   * @param msg 接收到的 PointCloud2 点云消息常量指针
   */
    void standardPclCallback(const sensor_msgs::PointCloud2::ConstPtr& msg);

    /**
   * @brief Livox CustomMsg 格式点云 ROS 回调函数
   * @param msg 接收到的 Livox CustomMsg 点云消息常量指针
   */
    void livoxPclCallback(const livox_ros_driver2::CustomMsg::ConstPtr& msg);

    /**
   * @brief IMU 测量数据 ROS 回调函数
   * @param msg_in 接收到的 IMU 测量消息常量指针
   */
    void imuCallback(const sensor_msgs::Imu::ConstPtr& msg_in);

    /**
   * @brief 同步并打包当前 LiDAR 扫描周期内对应的点云帧和全部 IMU 测量包
   * @param[out] meas 封装好的测量包引用
   * @return bool 若成功匹配出一帧完整的 LiDAR + IMU 数据包返回 true，否则返回
   * false
   */
    bool syncPackages(MeasureGroup& meas);

     /**
    * @brief 在每帧 IESKF 求解完成后调用，追踪两个关键帧区间内最严重的退化状态
    */
    void updateIntervalWorstMetrics(void);

    // =========================================================================
    // 坐标变换辅助函数
    // =========================================================================

    /**
   * @brief 利用当前状态估计值将 LiDAR
   * 坐标系下的单点变换到世界坐标系（camera_init）
   * @param pi 输入 LiDAR 坐标系下的点
   * @param po 输出 世界坐标系下的点
   */
    void pointBodyToWorld(PointType const* const pi, PointType* const po);

    /**
   * @brief 利用当前状态估计值将 LiDAR 坐标系下的三维向量点变换到世界坐标系
   * @param pi 输入 LiDAR 坐标系下的三维向量
   * @param po 输出 世界坐标系下的三维向量
   */
    template <typename T>
    void pointBodyToWorld(const Eigen::Matrix<T, 3, 1>& pi,
                          Eigen::Matrix<T, 3, 1>& po)
    {
        V3D p_body(pi[0], pi[1], pi[2]);
        V3D p_global(state_point_.rot * (state_point_.offset_R_L_I * p_body +
                                         state_point_.offset_T_L_I) +
                     state_point_.pos);

        po[0] = p_global(0);
        po[1] = p_global(1);
        po[2] = p_global(2);
    }

    /**
   * @brief 利用特定状态估计值 s 将点从 LiDAR 坐标系变换到世界坐标系
   * @param pi 输入 LiDAR 坐标系点
   * @param po 输出 世界坐标系点
   * @param s 状态估计结构体
   */
    void pointBodyToWorldIkfom(PointType const* const pi, PointType* const po,
                               state_ikfom& s);

    /**
   * @brief 将点从 LiDAR 坐标系变换到世界坐标系（包含强度信息）
   * @param pi 输入 LiDAR 坐标系点
   * @param po 输出 世界坐标系点
   */
    void RGBpointBodyToWorld(PointType const* const pi, PointType* const po);

    /**
   * @brief 将点从 LiDAR 坐标系利用标定外参变换到 IMU（body）坐标系
   * @param pi 输入 LiDAR 坐标系点
   * @param po 输出 IMU 坐标系点
   */
    void RGBpointBodyLidarToIMU(PointType const* const pi, PointType* const po);

    // =========================================================================
    // 局部地图与 IKD-Tree 增量更新维护
    // =========================================================================

    /**
   * @brief 根据当前传感器视场与运动范围动态裁剪移出视场的局部地图点
   */
    void laserMapFovSegment(const V3D& pos_LiD);

    /**
   * @brief 将新特征点根据局部地图分辨率筛选后增量插入前端局部地图
   */
    int mapIncremental();
    void logMapWrite(const char* stage, int points, int matched, bool crop_allowed,
                     int bootstrap_points, int incremental_ops);

    // =========================================================================
    // 观测模型与状态更新适配
    // =========================================================================

    /**
   * @brief IKFoM
   * 观测残差与雅可比计算核心模型（计算点面距离残差、雅可比及退化特征分析）
   * @param s 当前状态
   * @param ekfom_data 观测数据结构体（残差向量与雅可比矩阵）
   */
    void hShareModel(state_ikfom& s, esekfom::dyn_share_datastruct<double>& ekfom_data);
    void finalizeGeometryAnalysis();

    /**
   * @brief 静态观测模型转发包装函数，适配 IKFoM 模板函数指针接口
   * @param s 当前状态
   * @param ekfom_data 观测数据结构体
   */
    static void hShareModelWrapper(state_ikfom& s, esekfom::dyn_share_datastruct<double>& ekfom_data);

    // =========================================================================
    // 话题发布与可视化
    // =========================================================================

    /**
   * @brief 发布已配准到世界坐标系下的全分辨率或下采样点云
   * @param pub 对应的 ROS Publisher
   */
    void publishFrameWorld(const ros::Publisher& pub);

    /**
   * @brief 发布已转换到 IMU body 坐标系下的点云
   * @param pub 对应的 ROS Publisher
   */
    void publishFrameBody(const ros::Publisher& pub);

    /**
   * @brief 发布参与 EKF 匹配收敛的有效特征点云
   * @param pub 对应的 ROS Publisher
   */
    void publishEffectWorld(const ros::Publisher& pub);

    /**
   * @brief 发布局部地图特征点云
   * @param pub 对应的 ROS Publisher
   */
    void publishMap(const ros::Publisher& pub);

    /**
   * @brief 发布前端当前位姿里程计并广播 camera_init -> body 的 TF 变换
   * @param pub 对应的 ROS Publisher
   */
    void publishOdometry(const ros::Publisher& pub);
    void publishHealthStatus(const ros::Time& stamp);

    /**
   * @brief 发布前端运行累积轨迹 Path
   * @param pub 对应的 ROS Publisher
   */
    void publishPath(const ros::Publisher& pub);

    /**
   * @brief 发布退化感知特征值、条件数以及退化方向的可视化 Arrow Marker
   * @param stamp 当前时间戳
   * @param state 当前估计状态
   */
    void publishDegeneracyInfo(const ros::Time& stamp, const state_ikfom& state);

    /**
   * @brief 格式化填充 PoseStamped 消息
   * @param out 待填充的目标位姿消息引用
   */
    template <typename T>
    void setPoseStamp(T& out)
    {
        out.pose.position.x = state_point_.pos(0);
        out.pose.position.y = state_point_.pos(1);
        out.pose.position.z = state_point_.pos(2);
        out.pose.orientation.x = geoQuat_.x;
        out.pose.orientation.y = geoQuat_.y;
        out.pose.orientation.z = geoQuat_.z;
        out.pose.orientation.w = geoQuat_.w;
    }

    /**
   * @brief 输出当前 LIO 状态到日志文本
   * @param fp 文件句柄指针
   */
    void dumpLioStateToLog(FILE* fp);
    void ensureTimingCapacity(std::size_t index);
    void saveOutputs();

    // IKFoM takes a plain function pointer, so callbacks need one active mapper
    // to dispatch to.
    static LaserMapper* instance_;
    static volatile std::sig_atomic_t pending_signal_;

    // ROS 基础设施
    ros::NodeHandle nh_;
    ros::Subscriber sub_pcl_;
    ros::Subscriber sub_imu_;
    ros::Publisher pubLaserCloudFull_;
    ros::Publisher pubLaserCloudFull_body_;
    ros::Publisher pubLaserCloudEffect_;
    ros::Publisher pubLaserCloudMap_;
    ros::Publisher pubOdomAftMapped_;
    ros::Publisher pubPath_;
    ros::Publisher pub_degeneracy_marker_;
    ros::Publisher pub_eigen_values_;
    ros::Publisher pub_health_status_;

    // PGO 全局发布器与 TF 广播器
    ros::Publisher pubPgoOdom_;
    ros::Publisher pubPgoPath_;
    ros::Publisher pubPgoMap_;
    ros::Publisher pubLoopMarkers_;
    ros::Publisher pubIntegrityStatus_;
    tf::TransformBroadcaster tf_broadcaster_;
    nav_msgs::Path pgo_path_;
    std::size_t last_pgo_published_version_ = 0;
    double last_pgo_publish_stamp_ = -1e9;
    double pgo_publish_interval_ = 1.0;

    // 线程同步与控制标志
    std::mutex mtx_buffer_;
    std::condition_variable sig_buffer_;
    std::atomic<bool> flg_exit_{false};
    bool flg_first_scan_ = true;
    bool flg_EKF_inited_ = false;
    bool lidar_pushed_ = false;
    bool outputs_saved_ = false;
    int scan_wait_num_ = 0;
    int path_publish_count_ = 0;

    bool traj_initialized_ = false;
    V3D traj_last_pos_ = V3D::Zero();
    double traj_arc_len_ = 0.0;
    double traj_z_pred_ = 0.0;
    double traj_z_grav_ = 0.0;
    double traj_pitch_hold_rad_ = 0.0;
    std::deque<std::pair<double, double>> traj_window_;

    // 数据缓存队列
    std::deque<double> time_buffer_;
    std::deque<PointCloudXYZI::Ptr> lidar_buffer_;
    std::deque<sensor_msgs::Imu::ConstPtr> imu_buffer_;

    // 基础配置与参数
    std::string root_dir_;
    std::string diagnostics_directory_;
    std::string map_file_path_;
    std::string lid_topic_;
    std::string imu_topic_;
    int lidar_type_ = AVIA;
    bool runtime_pos_log_ = false;
    bool pcd_save_en_ = false;
    bool pgo_pcd_save_en_ = false;
    std::string pgo_pcd_save_path_;
    bool time_sync_en_ = false;
    bool geode_negative_point_time_en_ = false;
    bool extrinsic_est_en_ = true;
    bool path_en_ = true;
    bool scan_pub_en_ = false;
    bool dense_pub_en_ = false;
    bool scan_body_pub_en_ = false;
    int pcd_save_interval_ = -1;
    int pcd_index_ = 0;

    float det_range_ = 300.0f;
    const float mov_threshold_ = 1.5f;
    double time_diff_lidar_to_imu_ = 0.0;
    double timediff_lidar_wrt_imu_ = 0.0;
    bool timediff_set_flg_ = false;

    double res_mean_last_ = 0.05;
    double total_residual_ = 0.0;
    double last_timestamp_lidar_ = 0.0;
    double last_timestamp_imu_ = -1.0;
    double gyr_cov_ = 0.1;
    double acc_cov_ = 0.1;
    double b_gyr_cov_ = 0.0001;
    double b_acc_cov_ = 0.0001;
    double filter_size_corner_min_ = 0.5;
    double filter_size_surf_min_ = 0.5;
    double filter_size_map_min_ = 0.5;
    double fov_deg_ = 180.0;
    double cube_len_ = 200.0;
    double half_fov_cos_ = 0.0;
    double fov_deg_actual_ = 0.0;
    double total_distance_ = 0.0;
    double lidar_end_time_ = 0.0;
    double first_lidar_time_ = 0.0;
    double lidar_mean_scantime_ = 0.0;
    int scan_num_ = 0;

    int effct_feat_num_ = 0;
    int time_log_counter_ = 0;
    int scan_count_ = 0;
    int publish_count_ = 0;
    int iterCount_ = 0;
    int feats_down_size_ = 0;
    int num_max_iterations_ = 4;
    int laserCloudValidNum_ = 0;

    std::vector<double> extrinT_{0.0, 0.0, 0.0};
    std::vector<double> extrinR_{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};

    // 前端地图后端抽象（ikd-Tree / 概率体素平面图）
    std::string map_backend_name_ = "ikdtree";
    fast_lio::VoxelMapConfig voxel_map_cfg_;
    std::unique_ptr<fast_lio::FrontendMapBackend> map_backend_;
    std::vector<double> point_match_weight_;
    std::vector<double> corr_match_weight_;
    bool match_is_weighted_ = false;

    // 点云缓存与降采样滤波器
    PointCloudXYZI::Ptr featsFromMap_;
    PointCloudXYZI::Ptr feats_undistort_;
    PointCloudXYZI::Ptr feats_down_body_;
    PointCloudXYZI::Ptr feats_down_world_;
    PointCloudXYZI::Ptr normvec_;
    PointCloudXYZI::Ptr laserCloudOri_;
    PointCloudXYZI::Ptr corr_normvect_;
    PointCloudXYZI::Ptr featsArray_;
    PointCloudXYZI::Ptr pcl_wait_save_;

    pcl::VoxelGrid<PointType> downSizeFilterSurf_;
    pcl::VoxelGrid<PointType> downSizeFilterMap_;
    // M3: pure-IMU 0.5s starvation fallback (optional fine 0.15m re-matching disabled by default)
    bool starvation_retry_en_ = false;
    bool starvation_fine_retry_en_ = false;
    int starvation_min_matches_ = 25;
    double starvation_retry_leaf_m_ = 0.15;
    int starvation_accept_min_matches_ = 15;
    pcl::VoxelGrid<PointType> downSizeFilterStarvation_;
    PointCloudXYZI::Ptr feats_down_retry_body_;
    int starvation_retry_count_ = 0;
    int starvation_retry_recovered_ = 0;

    // 几何标定与外参状态
    V3D euler_cur_{0.0, 0.0, 0.0};
    V3D position_last_{0.0, 0.0, 0.0};
    V3D Lidar_T_wrt_IMU_{0.0, 0.0, 0.0};
    M3D Lidar_R_wrt_IMU_{Eigen::Matrix3d::Identity()};

    // 预处理与 IMU 处理模块
    std::shared_ptr<Preprocess> p_pre_;
    std::shared_ptr<ImuProcess> p_imu_;

    // EKF 滤波器核心状态
    MeasureGroup Measures_;
    esekfom::esekf<state_ikfom, 12, input_ikfom> kf_;
    state_ikfom state_point_;
    vect3 pos_lid_;

    nav_msgs::Path path_;
    nav_msgs::Odometry odomAftMapped_;
    geometry_msgs::Quaternion geoQuat_;
    geometry_msgs::PoseStamped msg_body_pose_;

    // 算法性能调试监控变量
    double kdtree_incremental_time_ = 0.0;
    double kdtree_search_time_ = 0.0;
    double kdtree_delete_time_ = 0.0;
    double match_time_ = 0.0;
    double solve_time_ = 0.0;
    double solve_const_H_time_ = 0.0;
    int kdtree_size_st_ = 0;
    int kdtree_size_end_ = 0;
    int add_point_size_ = 0;
    int kdtree_delete_counter_ = 0;
    std::vector<double> T1_, s_plot_, s_plot2_, s_plot3_, s_plot4_, s_plot5_;
    std::vector<double> s_plot6_, s_plot7_, s_plot8_, s_plot9_, s_plot10_,
        s_plot11_;
    std::vector<float> res_last_;
    // Byte-sized flags avoid vector<bool>'s shared-bit writes across OpenMP
    // iterations.
    std::vector<std::uint8_t> point_selected_surf_;

    // 退化感知诊断组件 (Degeneracy-Aware Module)
    degen::Params degeneracy_params_;
    degen::GeometryMetrics geometry_metrics_;
    pgo::GeometrySnapshot geometry_snapshot_;
    pgo::IntervalCovariance interval_covariance_;
    pgo::IntervalCovariance in_flight_interval_covariance_;
    pgo::RelativeOdomPropagator rel_odom_propagator_;
    pgo::SpatialCorrInfoEstimator spatial_corr_estimator_;
    std::vector<pgo::SpatialPointMatch> spatial_matches_scratch_;
    std::vector<std::uint32_t> patch_key_scratch_;
    std::uint64_t input_lidar_scans_ = 0;
    std::uint64_t processed_scans_ = 0;
    std::uint64_t skipped_empty_imu_scans_ = 0;
    std::uint64_t skipped_sparse_scans_ = 0;
    std::uint64_t frontend_frame_id_ = 0;
    Eigen::Matrix<double, 6, 6> P_pose_honest_ = Eigen::Matrix<double, 6, 6>::Identity();
    Eigen::Matrix<double, 6, 6> P_pose_post_ = Eigen::Matrix<double, 6, 6>::Identity();
    struct PendingGeometryStats
    {
        bool valid = false;
        bool legacy_geometry = false;
        int effct_feat_num = 0;
        int feats_down_size = 0;
        int occupied_patches = 0;
        double geom_weight_sum = 0.0;
        double weighted_res_sq_sum = 0.0;
        double L_char = 1.0;
        double mean_res = 0.0;
        Eigen::Matrix<double, 6, 6> G_pose = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix3d R_wi = Eigen::Matrix3d::Identity();
        Eigen::Vector3d pos = Eigen::Vector3d::Zero();
        Eigen::Matrix3d offset_R_L_I = Eigen::Matrix3d::Identity();
        Eigen::Vector3d offset_T_L_I = Eigen::Vector3d::Zero();
    };
    PendingGeometryStats pending_geo_stats_;
    degen::GravityMetrics gravity_metrics_;
    degen::TrajMetrics traj_metrics_;
    degen::Logger degeneracy_logger_;
    Eigen::VectorXd g_eigenvalues_ = Eigen::VectorXd::Zero(6);
    Eigen::Matrix<double, 6, 6> g_eigenvectors_ = Eigen::Matrix<double, 6, 6>::Identity();
    bool g_is_degenerate_ = false;

    // PGO 位姿图优化后端管理
    PgoConfig pgo_config_;
    std::unique_ptr<PgoBackend> pgo_backend_;
    KeyFrameData tmp_keyframe_;
    pgo::WeakDirectionKeyframes weak_direction_keyframes_;
    pgo::DynamicKeyframeGate dynamic_keyframe_gate_;
    pgo::RawSensorWindow raw_sensor_window_{60.0, 2.5};
    pgo::RawScanEntry current_raw_scan_;
    V3D latest_raw_gyr_imu_ = Zero3d;
    bool nis_quarantine_active_ = false;
    pgo::QuarantineEvidence nis_evidence_;
    Eigen::Vector3d quarantine_safe_bg_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d quarantine_safe_ba_ = Eigen::Vector3d::Zero();
    bool has_prev_scan_nis_ref_ = false;
    double prev_scan_nis_stamp_ = 0.0;
    Eigen::Isometry3d prev_scan_odom_pose_lidar_ = Eigen::Isometry3d::Identity();
    Eigen::Vector3d prev_scan_vel_odom_ = Eigen::Vector3d::Zero();
    Eigen::Matrix3d prev_scan_vel_cov_ = Eigen::Matrix3d::Zero();
    bool has_anchor_nis_ref_ = false;
    double anchor_nis_stamp_ = 0.0;
    Eigen::Isometry3d anchor_nis_odom_pose_lidar_ = Eigen::Isometry3d::Identity();
    Eigen::Vector3d anchor_nis_vel_odom_ = Eigen::Vector3d::Zero();
    Eigen::Matrix3d anchor_vel_cov_ = Eigen::Matrix3d::Zero();
    // P1.3 unconditional scan-to-scan IMU velocity tracker for G-static / G-dynamic gravity models
    bool has_prev_imu_vel_ = false;
    double prev_imu_vel_stamp_ = 0.0;
    Eigen::Vector3d prev_imu_vel_world_ = Eigen::Vector3d::Zero();
    Eigen::Quaterniond prev_imu_rot_world_ = Eigen::Quaterniond::Identity();
    Eigen::Matrix3d prev_imu_vel_cov_ = Eigen::Matrix3d::Zero();
    int post_reset_warmup_remaining_ = 0;
    void evaluateNisAndUpdateQuarantine(double stamp);
    void applyPendingBackendReset();
    double pending_reset_first_seen_stamp_ = -1.0;
    bool has_last_keyframe_ = false;
    bool keyframe_in_flight_ = false;
    std::uint64_t pending_frame_id_ = 0;
    double pending_keyframe_stamp_ = 0.0;
    Eigen::Isometry3d pending_keyframe_pose_ = Eigen::Isometry3d::Identity();
    pgo::KeyframeAction pending_keyframe_action_ = pgo::KeyframeAction::Skip;
    bool pending_keyframe_merge_ = false;
    pgo::GeometrySnapshot pending_keyframe_geometry_;
    int pending_keyframe_points_ = 0;
    double last_keyframe_stamp_ = 0.0;
    Eigen::Isometry3d last_keyframe_odom_pose_lidar_ = Eigen::Isometry3d::Identity();

    // 日志文件输出流
    FILE* fp_pos_log_ = nullptr;
    std::ofstream fout_pre_;
    std::ofstream fout_out_;
    std::ofstream fout_dbg_;
    std::ofstream pgo_publication_log_;
    std::ofstream online_published_log_;
    std::ofstream integrity_log_;
    pgo::IntegrityConfig integrity_config_;
    pgo::IntegrityMonitor integrity_monitor_;
    bool integrity_summary_written_ = false;
    bool frontend_update_trace_en_ = false;
    std::ofstream frontend_update_log_;
    map_protection::Mode map_write_mode_ = map_protection::Mode::Off;
    map_protection::WriteGate map_write_gate_;
    ros::Subscriber map_recovery_pose_sub_;
    nav_msgs::Odometry::ConstPtr map_recovery_pose_;
    bool map_recovery_enabled_ = false;
    double map_recovery_max_position_error_m_ = 0.0;
    double map_recovery_max_angle_error_rad_ = 0.0;
    bool tryResumeMapWrites();
    std::ofstream map_write_log_;
    bool map_seeded_ = false;
};

#endif // LASER_MAPPING_HPP_
