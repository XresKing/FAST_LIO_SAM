// This is an advanced implementation of the algorithm described in the
// following paper:
//   J. Zhang and S. Singh. LOAM: Lidar Odometry and Mapping in Real-time.
//     Robotics: Science and Systems Conference (RSS). Berkeley, CA, July 2014.

// Modifier: Livox               dev@livoxtech.com

// Copyright 2013, Ji Zhang, Carnegie Mellon University
// Further contributions copyright (c) 2016, Southwest Research Institute
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from this
//    software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//#include <Eigen/src/Core/Matrix.h>
// 不要直接 include Eigen 的 src/ 内部头文件（Eigen/src/... 是实现细节，
// 换 Eigen 版本会直接编译失败），统一用 <Eigen/Dense> 这类公开入口。
#include <Eigen/Dense>
#include <Eigen/src/Geometry/Transform.h>
#include <cmath>
#include <deque>
#include <memory>
#include <omp.h>
#include <algorithm>
#include <mutex>
#include <math.h>
#include <thread>
#include <fstream>
#include <csignal>
#include <unistd.h>
#include <Python.h>
#include <so3_math.h>
#include <ros/ros.h>
#include <Eigen/Core>
#include "IMU_Processing.hpp"
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <visualization_msgs/Marker.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
#include <geometry_msgs/Vector3.h>
#include <livox_ros_driver2/CustomMsg.h>
#include "common_lib.h"
#include "preprocess.h"
#include <ikd-Tree/ikd_Tree.h>
#include <std_msgs/Float32MultiArray.h>
#include "degenerate_aware_module.hpp"
#include "ros/console.h"
#include "ros/publisher.h"
#include "use-ikfom.hpp"
#include "pose_graph.hpp"

#define INIT_TIME           (0.1)
#define LASER_POINT_COV     (0.001)
#define MAXN                (720000)
#define PUBFRAME_PERIOD     (20)

/*** Time Log Variables ***/
double kdtree_incremental_time = 0.0, kdtree_search_time = 0.0, kdtree_delete_time = 0.0;
double T1[MAXN], s_plot[MAXN], s_plot2[MAXN], s_plot3[MAXN], s_plot4[MAXN], s_plot5[MAXN], s_plot6[MAXN], s_plot7[MAXN], s_plot8[MAXN], s_plot9[MAXN], s_plot10[MAXN], s_plot11[MAXN];
double match_time = 0, solve_time = 0, solve_const_H_time = 0;
int    kdtree_size_st = 0, kdtree_size_end = 0, add_point_size = 0, kdtree_delete_counter = 0;
bool   runtime_pos_log = false, pcd_save_en = false, time_sync_en = false, extrinsic_est_en = true, path_en = true;
/**************************/

float res_last[100000] = {0.0};
float DET_RANGE = 300.0f;
const float MOV_THRESHOLD = 1.5f;
double time_diff_lidar_to_imu = 0.0;

mutex mtx_buffer;
condition_variable sig_buffer;

string root_dir = ROOT_DIR;
string map_file_path, lid_topic, imu_topic;

double res_mean_last = 0.05, total_residual = 0.0;
double last_timestamp_lidar = 0, last_timestamp_imu = -1.0;
double gyr_cov = 0.1, acc_cov = 0.1, b_gyr_cov = 0.0001, b_acc_cov = 0.0001;
double filter_size_corner_min = 0, filter_size_surf_min = 0, filter_size_map_min = 0, fov_deg = 0;
double cube_len = 0, HALF_FOV_COS = 0, FOV_DEG = 0, total_distance = 0, lidar_end_time = 0, first_lidar_time = 0.0;
int    effct_feat_num = 0, time_log_counter = 0, scan_count = 0, publish_count = 0;
int    iterCount = 0, feats_down_size = 0, NUM_MAX_ITERATIONS = 0, laserCloudValidNum = 0, pcd_save_interval = -1, pcd_index = 0;
bool   point_selected_surf[100000] = {0};
bool   lidar_pushed, flg_first_scan = true, flg_exit = false, flg_EKF_inited;
bool   scan_pub_en = false, dense_pub_en = false, scan_body_pub_en = false;
int lidar_type;

/****
    [Degeneracy-Aware modification BEGIN: Degeneracy-Aware project syntaxes]
 */
 // bool degeneracy_aware_subspace_projection = false;
degen::Params degeneracy_params;
degen::GeometryMetrics geometry_metrics;
// update 之前的、未被收紧过的 pose 先验协方差块。mu 必须对着诚实的先验算：
// 收紧先验会把 mu 压低，若 mu 再拿被收紧的 P 去算，下一帧就会收得更狠，
// 逐帧棘轮把退化方向的 P 压到 0。main 每帧在 update 前刷新它。
Eigen::Matrix<double, 6, 6> P_pose_honest = Eigen::Matrix<double, 6, 6>::Identity();
degen::GravityMetrics gravity_metrics;
degen::TrajMetrics traj_metrics;
degen::Logger degeneracy_logger;

ros::Publisher pub_degeneracy_marker;
ros::Publisher pub_eigen_values;

Eigen::VectorXd g_eigenvalues = Eigen::VectorXd::Zero(6);
Eigen::Matrix<double, 6, 6> g_eigenvectors = Eigen::Matrix<double, 6, 6>::Identity();
bool g_is_degenerate = false;
/****
    [Degeneracy-Aware modification END: Degeneracy-Aware project syntaxes]
 */

 /****
 * [PGO MODIFICATION BEGIN: graph]
 ****/
 PgoConfig pgo_config_;
 std::unique_ptr<PgoBackend> pgo_backend_;

 KeyFrameData tmp_keyframe;
 bool has_last_keyframe = false;
 double last_keyframe_stamp = 0.0;
 Eigen::Isometry3d last_keyframe_odom_pose_lidar = Eigen::Isometry3d::Identity();
  /****
 * [PGO MODIFICATION END: graph]
 ****/

vector<vector<int>>  pointSearchInd_surf; 
vector<BoxPointType> cub_needrm;
vector<PointVector>  Nearest_Points; 
vector<double>       extrinT(3, 0.0);
vector<double>       extrinR(9, 0.0);
deque<double>                     time_buffer;
deque<PointCloudXYZI::Ptr>        lidar_buffer;
deque<sensor_msgs::Imu::ConstPtr> imu_buffer;

PointCloudXYZI::Ptr featsFromMap(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_undistort(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_body(new PointCloudXYZI());
PointCloudXYZI::Ptr feats_down_world(new PointCloudXYZI());
PointCloudXYZI::Ptr normvec(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr laserCloudOri(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr corr_normvect(new PointCloudXYZI(100000, 1));
PointCloudXYZI::Ptr _featsArray;

pcl::VoxelGrid<PointType> downSizeFilterSurf;
pcl::VoxelGrid<PointType> downSizeFilterMap;

KD_TREE<PointType> ikdtree;

V3F XAxisPoint_body(LIDAR_SP_LEN, 0.0, 0.0);
V3F XAxisPoint_world(LIDAR_SP_LEN, 0.0, 0.0);
V3D euler_cur;
V3D position_last(Zero3d);
V3D Lidar_T_wrt_IMU(Zero3d);
M3D Lidar_R_wrt_IMU(Eye3d);

/*** EKF inputs and output ***/
MeasureGroup Measures;
esekfom::esekf<state_ikfom, 12, input_ikfom> kf;
state_ikfom state_point;
vect3 pos_lid;

nav_msgs::Path path;
nav_msgs::Odometry odomAftMapped;
geometry_msgs::Quaternion geoQuat;
geometry_msgs::PoseStamped msg_body_pose;

shared_ptr<Preprocess> p_pre(new Preprocess());
shared_ptr<ImuProcess> p_imu(new ImuProcess());

void SigHandle(int sig)
{
    flg_exit = true;
    ROS_WARN("catch sig %d", sig);
    sig_buffer.notify_all();
}

inline void dump_lio_state_to_log(FILE *fp)  
{
    V3D rot_ang(Log(state_point.rot.toRotationMatrix()));
    fprintf(fp, "%lf ", Measures.lidar_beg_time - first_lidar_time);
    fprintf(fp, "%lf %lf %lf ", rot_ang(0), rot_ang(1), rot_ang(2));                   // Angle
    fprintf(fp, "%lf %lf %lf ", state_point.pos(0), state_point.pos(1), state_point.pos(2)); // Pos  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // omega  
    fprintf(fp, "%lf %lf %lf ", state_point.vel(0), state_point.vel(1), state_point.vel(2)); // Vel  
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0);                                        // Acc  
    fprintf(fp, "%lf %lf %lf ", state_point.bg(0), state_point.bg(1), state_point.bg(2));    // Bias_g  
    fprintf(fp, "%lf %lf %lf ", state_point.ba(0), state_point.ba(1), state_point.ba(2));    // Bias_a  
    fprintf(fp, "%lf %lf %lf ", state_point.grav[0], state_point.grav[1], state_point.grav[2]); // Bias_a  
    fprintf(fp, "\r\n");  
    fflush(fp);
}

void pointBodyToWorld_ikfom(PointType const * const pi, PointType * const po, state_ikfom &s)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}


void pointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

template<typename T>
void pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
    V3D p_body(pi[0], pi[1], pi[2]);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po[0] = p_global(0);
    po[1] = p_global(1);
    po[2] = p_global(2);
}

void RGBpointBodyToWorld(PointType const * const pi, PointType * const po)
{
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(state_point.rot * (state_point.offset_R_L_I*p_body + state_point.offset_T_L_I) + state_point.pos);

    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
}

void RGBpointBodyLidarToIMU(PointType const * const pi, PointType * const po)
{
    V3D p_body_lidar(pi->x, pi->y, pi->z);
    V3D p_body_imu(state_point.offset_R_L_I*p_body_lidar + state_point.offset_T_L_I);

    po->x = p_body_imu(0);
    po->y = p_body_imu(1);
    po->z = p_body_imu(2);
    po->intensity = pi->intensity;
}

void points_cache_collect()
{
    PointVector points_history;
    ikdtree.acquire_removed_points(points_history);
    // for (int i = 0; i < points_history.size(); i++) _featsArray->push_back(points_history[i]);
}

BoxPointType LocalMap_Points;
bool Localmap_Initialized = false;
void lasermap_fov_segment()
{
    cub_needrm.clear();
    kdtree_delete_counter = 0;
    kdtree_delete_time = 0.0;    
    pointBodyToWorld(XAxisPoint_body, XAxisPoint_world);
    V3D pos_LiD = pos_lid;
    if (!Localmap_Initialized){
        for (int i = 0; i < 3; i++){
            LocalMap_Points.vertex_min[i] = pos_LiD(i) - cube_len / 2.0;
            LocalMap_Points.vertex_max[i] = pos_LiD(i) + cube_len / 2.0;
        }
        Localmap_Initialized = true;
        return;
    }
    float dist_to_map_edge[3][2];
    bool need_move = false;
    for (int i = 0; i < 3; i++){
        dist_to_map_edge[i][0] = fabs(pos_LiD(i) - LocalMap_Points.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_LiD(i) - LocalMap_Points.vertex_max[i]);
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE || dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE) need_move = true;
    }
    if (!need_move) return;
    BoxPointType New_LocalMap_Points, tmp_boxpoints;
    New_LocalMap_Points = LocalMap_Points;
    float mov_dist = max((cube_len - 2.0 * MOV_THRESHOLD * DET_RANGE) * 0.5 * 0.9, double(DET_RANGE * (MOV_THRESHOLD -1)));
    for (int i = 0; i < 3; i++){
        tmp_boxpoints = LocalMap_Points;
        if (dist_to_map_edge[i][0] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] -= mov_dist;
            New_LocalMap_Points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = LocalMap_Points.vertex_max[i] - mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        } else if (dist_to_map_edge[i][1] <= MOV_THRESHOLD * DET_RANGE){
            New_LocalMap_Points.vertex_max[i] += mov_dist;
            New_LocalMap_Points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = LocalMap_Points.vertex_min[i] + mov_dist;
            cub_needrm.push_back(tmp_boxpoints);
        }
    }
    LocalMap_Points = New_LocalMap_Points;

    points_cache_collect();
    double delete_begin = omp_get_wtime();
    if(cub_needrm.size() > 0) kdtree_delete_counter = ikdtree.Delete_Point_Boxes(cub_needrm);
    kdtree_delete_time = omp_get_wtime() - delete_begin;
}

void standard_pcl_cbk(const sensor_msgs::PointCloud2::ConstPtr &msg) 
{
    mtx_buffer.lock();
    scan_count ++;
    double preprocess_start_time = omp_get_wtime();
    if (msg->header.stamp.toSec() < last_timestamp_lidar)
    {
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer.clear();
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(msg->header.stamp.toSec());
    last_timestamp_lidar = msg->header.stamp.toSec();
    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

double timediff_lidar_wrt_imu = 0.0;
bool   timediff_set_flg = false;
void livox_pcl_cbk(const livox_ros_driver2::CustomMsg::ConstPtr &msg) 
{
    mtx_buffer.lock();
    double preprocess_start_time = omp_get_wtime();
    scan_count ++;
    if (msg->header.stamp.toSec() < last_timestamp_lidar)
    {
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer.clear();
    }
    last_timestamp_lidar = msg->header.stamp.toSec();
    
    if (!time_sync_en && abs(last_timestamp_imu - last_timestamp_lidar) > 10.0 && !imu_buffer.empty() && !lidar_buffer.empty() )
    {
        printf("IMU and LiDAR not Synced, IMU time: %lf, lidar header time: %lf \n",last_timestamp_imu, last_timestamp_lidar);
    }

    if (time_sync_en && !timediff_set_flg && abs(last_timestamp_lidar - last_timestamp_imu) > 1 && !imu_buffer.empty())
    {
        timediff_set_flg = true;
        timediff_lidar_wrt_imu = last_timestamp_lidar + 0.1 - last_timestamp_imu;
        printf("Self sync IMU and LiDAR, time diff is %.10lf \n", timediff_lidar_wrt_imu);
    }

    PointCloudXYZI::Ptr  ptr(new PointCloudXYZI());
    p_pre->process(msg, ptr);
    lidar_buffer.push_back(ptr);
    time_buffer.push_back(last_timestamp_lidar);
    
    s_plot11[scan_count] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

void imu_cbk(const sensor_msgs::Imu::ConstPtr &msg_in) 
{
    publish_count ++;
    // cout<<"IMU got at: "<<msg_in->header.stamp.toSec()<<endl;
    sensor_msgs::Imu::Ptr msg(new sensor_msgs::Imu(*msg_in));

    msg->header.stamp = ros::Time().fromSec(msg_in->header.stamp.toSec() - time_diff_lidar_to_imu);
    if (abs(timediff_lidar_wrt_imu) > 0.1 && time_sync_en)
    {
        msg->header.stamp = \
        ros::Time().fromSec(timediff_lidar_wrt_imu + msg_in->header.stamp.toSec());
    }

    double timestamp = msg->header.stamp.toSec();

    mtx_buffer.lock();

    if (timestamp < last_timestamp_imu)
    {
        ROS_WARN("imu loop back, clear buffer");
        imu_buffer.clear();
    }

    last_timestamp_imu = timestamp;

    imu_buffer.push_back(msg);
    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

double lidar_mean_scantime = 0.0;
int    scan_num = 0;
bool sync_packages(MeasureGroup &meas)
{
    if (lidar_buffer.empty() || imu_buffer.empty()) {
        return false;
    }

    /*** push a lidar scan ***/
    if(!lidar_pushed)
    {
        meas.lidar = lidar_buffer.front();
        meas.lidar_beg_time = time_buffer.front();


        if (meas.lidar->points.size() <= 1) // time too little
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
            ROS_WARN("Too few input point cloud!\n");
        }
        else if (meas.lidar->points.back().curvature / double(1000) < 0.5 * lidar_mean_scantime)
        {
            lidar_end_time = meas.lidar_beg_time + lidar_mean_scantime;
        }
        else
        {
            scan_num ++;
            lidar_end_time = meas.lidar_beg_time + meas.lidar->points.back().curvature / double(1000);
            lidar_mean_scantime += (meas.lidar->points.back().curvature / double(1000) - lidar_mean_scantime) / scan_num;
        }
        if(lidar_type == MARSIM)
            lidar_end_time = meas.lidar_beg_time;

        meas.lidar_end_time = lidar_end_time;

        lidar_pushed = true;
    }

    if (last_timestamp_imu < lidar_end_time)
    {
        return false;
    }

    /*** push imu data, and pop from imu buffer ***/
    double imu_time = imu_buffer.front()->header.stamp.toSec();
    meas.imu.clear();
    while ((!imu_buffer.empty()) && (imu_time < lidar_end_time))
    {
        imu_time = imu_buffer.front()->header.stamp.toSec();
        if(imu_time > lidar_end_time) break;
        meas.imu.push_back(imu_buffer.front());
        imu_buffer.pop_front();
    }

    lidar_buffer.pop_front();
    time_buffer.pop_front();
    lidar_pushed = false;
    return true;
}

int process_increments = 0;
void map_incremental()
{
    PointVector PointToAdd;
    PointVector PointNoNeedDownsample;
    PointToAdd.reserve(feats_down_size);
    PointNoNeedDownsample.reserve(feats_down_size);
    for (int i = 0; i < feats_down_size; i++)
    {
        /* transform to world frame */
        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
        /* decide if need add to map */
        if (!Nearest_Points[i].empty() && flg_EKF_inited)
        {
            const PointVector &points_near = Nearest_Points[i];
            bool need_add = true;
            BoxPointType Box_of_Point;
            PointType downsample_result, mid_point; 
            mid_point.x = floor(feats_down_world->points[i].x/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.y = floor(feats_down_world->points[i].y/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            mid_point.z = floor(feats_down_world->points[i].z/filter_size_map_min)*filter_size_map_min + 0.5 * filter_size_map_min;
            float dist  = calc_dist(feats_down_world->points[i],mid_point);
            if (fabs(points_near[0].x - mid_point.x) > 0.5 * filter_size_map_min && fabs(points_near[0].y - mid_point.y) > 0.5 * filter_size_map_min && fabs(points_near[0].z - mid_point.z) > 0.5 * filter_size_map_min){
                PointNoNeedDownsample.push_back(feats_down_world->points[i]);
                continue;
            }
            for (int readd_i = 0; readd_i < NUM_MATCH_POINTS; readd_i ++)
            {
                if (points_near.size() < NUM_MATCH_POINTS) break;
                if (calc_dist(points_near[readd_i], mid_point) < dist)
                {
                    need_add = false;
                    break;
                }
            }
            if (need_add) PointToAdd.push_back(feats_down_world->points[i]);
        }
        else
        {
            PointToAdd.push_back(feats_down_world->points[i]);
        }
    }

    double st_time = omp_get_wtime();
    add_point_size = ikdtree.Add_Points(PointToAdd, true);
    ikdtree.Add_Points(PointNoNeedDownsample, false); 
    add_point_size = PointToAdd.size() + PointNoNeedDownsample.size();
    kdtree_incremental_time = omp_get_wtime() - st_time;
}

PointCloudXYZI::Ptr pcl_wait_pub(new PointCloudXYZI(500000, 1));
PointCloudXYZI::Ptr pcl_wait_save(new PointCloudXYZI());
void publish_frame_world(const ros::Publisher & pubLaserCloudFull)
{
    if(scan_pub_en)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en ? feats_undistort : feats_down_body);
        int size = laserCloudFullRes->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&laserCloudFullRes->points[i], \
                                &laserCloudWorld->points[i]);
        }

        sensor_msgs::PointCloud2 laserCloudmsg;
        pcl::toROSMsg(*laserCloudWorld, laserCloudmsg);
        laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
        laserCloudmsg.header.frame_id = "camera_init";
        pubLaserCloudFull.publish(laserCloudmsg);
        publish_count -= PUBFRAME_PERIOD;
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. noted that pcd save will influence the real-time performences **/
    if (pcd_save_en)
    {
        int size = feats_undistort->points.size();
        PointCloudXYZI::Ptr laserCloudWorld( \
                        new PointCloudXYZI(size, 1));

        for (int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&feats_undistort->points[i], \
                                &laserCloudWorld->points[i]);
        }
        *pcl_wait_save += *laserCloudWorld;

        static int scan_wait_num = 0;
        scan_wait_num ++;
        if (pcl_wait_save->size() > 0 && pcd_save_interval > 0  && scan_wait_num >= pcd_save_interval)
        {
            pcd_index ++;
            string all_points_dir(string(string(ROOT_DIR) + "PCD/scans_") + to_string(pcd_index) + string(".pcd"));
            pcl::PCDWriter pcd_writer;
            cout << "current scan saved to /PCD/" << all_points_dir << endl;
            pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
            pcl_wait_save->clear();
            scan_wait_num = 0;
        }
    }
}

void publish_frame_body(const ros::Publisher & pubLaserCloudFull_body)
{
    int size = feats_undistort->points.size();
    PointCloudXYZI::Ptr laserCloudIMUBody(new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++)
    {
        RGBpointBodyLidarToIMU(&feats_undistort->points[i], \
                            &laserCloudIMUBody->points[i]);
    }

    sensor_msgs::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*laserCloudIMUBody, laserCloudmsg);
    laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudmsg.header.frame_id = "body";
    pubLaserCloudFull_body.publish(laserCloudmsg);
    publish_count -= PUBFRAME_PERIOD;
}

void publish_effect_world(const ros::Publisher & pubLaserCloudEffect)
{
    PointCloudXYZI::Ptr laserCloudWorld( \
                    new PointCloudXYZI(effct_feat_num, 1));
    for (int i = 0; i < effct_feat_num; i++)
    {
        RGBpointBodyToWorld(&laserCloudOri->points[i], \
                            &laserCloudWorld->points[i]);
    }
    sensor_msgs::PointCloud2 laserCloudFullRes3;
    pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
    laserCloudFullRes3.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudFullRes3.header.frame_id = "camera_init";
    pubLaserCloudEffect.publish(laserCloudFullRes3);
}

void publish_map(const ros::Publisher & pubLaserCloudMap)
{
    sensor_msgs::PointCloud2 laserCloudMap;
    pcl::toROSMsg(*featsFromMap, laserCloudMap);
    laserCloudMap.header.stamp = ros::Time().fromSec(lidar_end_time);
    laserCloudMap.header.frame_id = "camera_init";
    pubLaserCloudMap.publish(laserCloudMap);
}

template<typename T>
void set_posestamp(T & out)
{
    out.pose.position.x = state_point.pos(0);
    out.pose.position.y = state_point.pos(1);
    out.pose.position.z = state_point.pos(2);
    out.pose.orientation.x = geoQuat.x;
    out.pose.orientation.y = geoQuat.y;
    out.pose.orientation.z = geoQuat.z;
    out.pose.orientation.w = geoQuat.w;
    
}

void publish_odometry(const ros::Publisher & pubOdomAftMapped)
{
    odomAftMapped.header.frame_id = "camera_init";
    odomAftMapped.child_frame_id = "body";
    odomAftMapped.header.stamp = ros::Time().fromSec(lidar_end_time);// ros::Time().fromSec(lidar_end_time);
    set_posestamp(odomAftMapped.pose);
    pubOdomAftMapped.publish(odomAftMapped);
    auto P = kf.get_P();
    for (int i = 0; i < 6; i ++)
    {
        int k = i < 3 ? i + 3 : i - 3;
        odomAftMapped.pose.covariance[i*6 + 0] = P(k, 3);
        odomAftMapped.pose.covariance[i*6 + 1] = P(k, 4);
        odomAftMapped.pose.covariance[i*6 + 2] = P(k, 5);
        odomAftMapped.pose.covariance[i*6 + 3] = P(k, 0);
        odomAftMapped.pose.covariance[i*6 + 4] = P(k, 1);
        odomAftMapped.pose.covariance[i*6 + 5] = P(k, 2);
    }

    static tf::TransformBroadcaster br;
    tf::Transform                   transform;
    tf::Quaternion                  q;
    transform.setOrigin(tf::Vector3(odomAftMapped.pose.pose.position.x, \
                                    odomAftMapped.pose.pose.position.y, \
                                    odomAftMapped.pose.pose.position.z));
    q.setW(odomAftMapped.pose.pose.orientation.w);
    q.setX(odomAftMapped.pose.pose.orientation.x);
    q.setY(odomAftMapped.pose.pose.orientation.y);
    q.setZ(odomAftMapped.pose.pose.orientation.z);
    transform.setRotation( q );
    br.sendTransform( tf::StampedTransform( transform, odomAftMapped.header.stamp, "camera_init", "body" ) );
}

void publish_path(const ros::Publisher pubPath)
{
    set_posestamp(msg_body_pose);
    msg_body_pose.header.stamp = ros::Time().fromSec(lidar_end_time);
    msg_body_pose.header.frame_id = "camera_init";

    /*** if path is too large, the rvis will crash ***/
    static int jjj = 0;
    jjj++;
    if (jjj % 10 == 0) 
    {
        path.poses.push_back(msg_body_pose);
        pubPath.publish(path);
    }
}

void h_share_model(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data)
{
    double match_start = omp_get_wtime();
    laserCloudOri->clear(); 
    corr_normvect->clear(); 
    total_residual = 0.0; 

    /** closest surface search and residual computation **/
    #ifdef MP_EN
        omp_set_num_threads(MP_PROC_NUM);
        #pragma omp parallel for
    #endif
    for (int i = 0; i < feats_down_size; i++)
    {
        PointType &point_body  = feats_down_body->points[i]; 
        PointType &point_world = feats_down_world->points[i]; 

        /* transform to world frame */
        V3D p_body(point_body.x, point_body.y, point_body.z);
        V3D p_global(s.rot * (s.offset_R_L_I*p_body + s.offset_T_L_I) + s.pos);
        point_world.x = p_global(0);
        point_world.y = p_global(1);
        point_world.z = p_global(2);
        point_world.intensity = point_body.intensity;

        vector<float> pointSearchSqDis(NUM_MATCH_POINTS);

        auto &points_near = Nearest_Points[i];

        if (ekfom_data.converge)
        {
            /** Find the closest surfaces in the map **/
            ikdtree.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
            point_selected_surf[i] = points_near.size() < NUM_MATCH_POINTS ? false : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? false : true;
        }

        if (!point_selected_surf[i]) continue;

        VF(4) pabcd;
        point_selected_surf[i] = false;
        if (esti_plane(pabcd, points_near, 0.1f))
        {
            float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y + pabcd(2) * point_world.z + pabcd(3);
            float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());

            if (s > 0.9)
            {
                point_selected_surf[i] = true;
                normvec->points[i].x = pabcd(0);
                normvec->points[i].y = pabcd(1);
                normvec->points[i].z = pabcd(2);
                normvec->points[i].intensity = pd2;
                res_last[i] = abs(pd2);
            }
        }
    }
    
    effct_feat_num = 0;

    for (int i = 0; i < feats_down_size; i++)
    {
        if (point_selected_surf[i])
        {
            laserCloudOri->points[effct_feat_num] = feats_down_body->points[i];
            corr_normvect->points[effct_feat_num] = normvec->points[i];
            total_residual += res_last[i];
            effct_feat_num ++;
        }
    }

    if (effct_feat_num < 1)
    {
        ekfom_data.valid = false;
        ROS_WARN("No Effective Points! \n");
        return;
    }

    res_mean_last = total_residual / effct_feat_num;
    match_time  += omp_get_wtime() - match_start;
    double solve_start_  = omp_get_wtime();
    
    /*** Computation of Measuremnt Jacobian matrix H and measurents vector ***/
    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num, 12); //23
    ekfom_data.h.resize(effct_feat_num);
    
    for (int i = 0; i < effct_feat_num; i++)
    {
        const PointType &laser_p  = laserCloudOri->points[i];
        V3D point_this_be(laser_p.x, laser_p.y, laser_p.z);
        M3D point_be_crossmat;
        point_be_crossmat << SKEW_SYM_MATRX(point_this_be);
        V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
        M3D point_crossmat;
        point_crossmat<<SKEW_SYM_MATRX(point_this);
        
        /*** get the normal vector of closest surface/corner ***/
        const PointType &norm_p = corr_normvect->points[i];
        V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);
        
        /*** calculate the Measuremnt Jacobian matrix H ***/
        V3D C(s.rot.conjugate() *norm_vec);
        V3D A(point_crossmat * C);
        if (extrinsic_est_en)
        {
            V3D B(point_be_crossmat * s.offset_R_L_I.conjugate() * C); //s.rot.conjugate()*norm_vec);
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B), VEC_FROM_ARRAY(C);
        }
        else
        {
            ekfom_data.h_x.block<1, 12>(i,0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
        }
        
        /*** Measuremnt: distance to the closest surface/corner ***/
        ekfom_data.h(i) = -norm_p.intensity;
    }
/****
    [Degeneracy-Aware modification BEGIN: Degeneracy-Aware Subspace Projection]
    Intent: fix the map-bending problem when going through super long hallway 
*/
    geometry_metrics.valid = false;
    if (effct_feat_num > 10 &&
        (degeneracy_params.diagnostics_en || degeneracy_params.degeneracy_aware_subspace_projection))
        {
            // 原始 6 列：0-2 世界系平移（单位法向量），
            //           3-5 体系旋转（[p]x R^T n，米）
            Eigen::Matrix<double, Eigen::Dynamic, 6> H_pose = ekfom_data.h_x.leftCols<6>();
            const Eigen::Matrix<double, 6, 6> &P_pose = P_pose_honest;

            // 坐标系统一到body(IMU)系
            Eigen::Matrix3d R_wi = s.rot.toRotationMatrix();

            // calculate Lchar as intented
            double sum_sq_dist = 0.0;
            for(int i = 0; i < effct_feat_num; ++i)
            {
                const auto& point = laserCloudOri->points[i];
                sum_sq_dist += (point.x * point.x + point.y * point.y + point.z * point.z);
            }
            double L_char = std::sqrt(sum_sq_dist / effct_feat_num);
            L_char = std::max(L_char, 1.0);

            // T满足 H_u = H_pose * T：
            // 平移列右乘 R_wi 转到体系，旋转列除以 L_char 消掉米的单位。
            //const Eigen::Matrix3d I3          = Eigen::Matrix3d::Identity();
            
            Eigen::Matrix<double, 6, 6> T     = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 6> T_mat = Eigen::Matrix<double, 6, 6>::Zero();
            T.topLeftCorner<3, 3>()           = R_wi;
            T_mat.topLeftCorner<3, 3>()       = R_wi;
            T.bottomRightCorner<3, 3>()       = degen::I3 / L_char;
            T_mat.bottomRightCorner<3, 3>()   = degen::I3;

            Eigen::Matrix<double, Eigen::Dynamic, 6> H_u = H_pose * T;
            Eigen::Matrix<double, Eigen::Dynamic, 6> H_u_meas = H_pose * T_mat;
            Eigen::Matrix<double, 6, 6> A_prior = 
                        T_mat.transpose() * (P_pose + degen::EPS * degen::I6).inverse() * T_mat;
            A_prior = 0.5 * (A_prior + A_prior.transpose());

            // 每个元属于0～1， 平均每个点在自由度上提供多少信息
            Eigen::Matrix<double, 6, 6> A_meas = ((H_u_meas.transpose() * H_u_meas) / LASER_POINT_COV);
            Eigen::Matrix<double, 6, 6> A_geom = ((H_u.transpose() * H_u) / effct_feat_num);
            Eigen::Matrix3d A_tt = A_geom.topLeftCorner<3,3>();
            Eigen::Matrix3d A_tr = A_geom.topRightCorner<3,3>();
            Eigen::Matrix3d A_rt = A_geom.bottomLeftCorner<3,3>();
            Eigen::Matrix3d A_rr = A_geom.bottomRightCorner<3,3>();

            Eigen::Matrix3d A_tt_damped = A_tt + degen::EPS * degen::I3;
            Eigen::Matrix3d A_rr_damped = A_rr + degen::EPS * degen::I3;
            bool tt_invertible = std::abs(A_tt_damped.determinant()) > 1e-8;
            bool rr_invertible = std::abs(A_rr_damped.determinant()) > 1e-8;

            Eigen::Matrix3d A_tt_red = rr_invertible ? Eigen::Matrix3d(A_tt - (A_tr * A_rr_damped.inverse() * A_rt)) : A_tt;
            Eigen::Matrix3d A_rr_red = tt_invertible ? Eigen::Matrix3d(A_rr - (A_rt * A_tt_damped.inverse() * A_tr)) : A_rr;

            // do SVD on A
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 3, 3>> saes_trans(A_tt_red);
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 3, 3>> saes_rot(A_rr_red);
            // 广义特征问题 A_meas·v = mu·A_prior·v。
            // mu_k =「本帧 LiDAR 在第 k 个模态上的信息 / 先验已有的信息」，
            // 无量纲、不依赖场景标定，mu<1 即该方向上 LiDAR 不如先验可信。
            // Eigen 的归一化是 V^T·A_prior·V = I（已实测确认），于是
            //     P_prior(统一基) = A_prior^-1 = V·V^T，
            // 把第 k 个模态的先验方差乘 s_k^2，等价于 P <- (V·S·V^-1)·P·(V·S·V^-1)^T。
            Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> gsae(A_meas, A_prior);
            const Eigen::Matrix<double, 6, 1> mu = gsae.eigenvalues();   // 升序
            const Eigen::Matrix<double, 6, 6> V  = gsae.eigenvectors();

            geometry_metrics.V           = V;
            geometry_metrics.Lambda_body = A_meas;
            Eigen::Map<Eigen::Matrix<double, 6, 1>>(geometry_metrics.mu) = mu;

            // 收紧先验用的相似变换在这里算好：R_wi 用的是本帧的姿态，
            // main 里只负责套用，不必再重建一次基。
            {
                const double mu_th = std::max(degeneracy_params.mu_thresh, 1e-12);
                Eigen::Matrix<double, 6, 1> s_diag = Eigen::Matrix<double, 6, 1>::Ones();
                bool need_tighten = false;
                for (int k = 0; k < 6; ++k)
                {
                    if (mu(k) < mu_th)
                    {
                        // 收紧幅度随 mu 低于门限的程度平滑增大（mu=mu_th 时 s=1，不跳变）。
                        // 注意收紧本身没有不动点：它会进一步压低 mu，所以只能用一次就
                        // 还原（见 main 里的 M^-1 还原），不能让它在 P 上逐帧累积。
                        s_diag(k) = std::sqrt(std::max(mu(k), 0.0) / mu_th);
                        s_diag(k) = std::max(s_diag(k), 1e-2);   // 数值下限，保证 M 可逆
                        need_tighten = true;
                    }
                }
                if (need_tighten)
                {
                    const Eigen::Matrix<double, 6, 6> M_u = V * s_diag.asDiagonal() * V.inverse();
                    // 统一基（平移在体系）转回 h_x 的基（平移在世界系）
                    Eigen::Matrix<double, 6, 6> T_mat_inv = Eigen::Matrix<double, 6, 6>::Zero();
                    T_mat_inv.topLeftCorner<3, 3>()       = R_wi.transpose();
                    T_mat_inv.bottomRightCorner<3, 3>()   = degen::I3;
                    geometry_metrics.M_prior = T_mat * M_u * T_mat_inv;
                }
                else
                {
                    geometry_metrics.M_prior = degen::I6;
                }
            }
            geometry_metrics.mu_valid = true;

            double lambda_t_min = saes_trans.eigenvalues()(0);
            double lambda_r_min = saes_rot.eigenvalues()(0);
            Eigen::Vector3d v_t_min = saes_trans.eigenvectors().col(0);
            Eigen::Vector3d v_r_min = saes_rot.eigenvectors().col(0);

            // 0～1，实测一般性的走廊特侦值在0.04左右
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> saes(A_geom);
            g_eigenvalues = saes.eigenvalues();
            g_eigenvectors = saes.eigenvectors();

            // 另外保留一份未归一化的特征值作对照
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> saes_raw(H_pose.transpose() * H_pose);

            // 把所有雷霆数据都存到雷霆大结构体里
            geometry_metrics.valid           = true;
            geometry_metrics.L_char          = L_char;
            geometry_metrics.effect_feat_num = effct_feat_num;
            geometry_metrics.mean_res        = ekfom_data.h.cwiseAbs().mean();
            for (int k = 0; k < 6; ++k)
            {
                geometry_metrics.lambda_raw[k]  = saes_raw.eigenvalues()(k);
                geometry_metrics.lambda_norm[k] = g_eigenvalues(k);
                geometry_metrics.diag_norm[k]   = A_geom(k, k);
            }
            geometry_metrics.cond_norm = g_eigenvalues(5) / std::max(g_eigenvalues(0), 1e-12);
            for (int k = 0; k < 3; ++k)
            {
                geometry_metrics.lambda_t[k] = saes_trans.eigenvalues()(k);
                geometry_metrics.lambda_r[k] = saes_rot.eigenvalues()(k);
            }

            // 存档
            geometry_metrics.v_t_min = v_t_min;
            geometry_metrics.v_r_min = v_r_min;

            // 弱方向沿走廊轴，前进方向 = IMU 体系 x。
            geometry_metrics.degenrate_trans =
                (lambda_t_min < degeneracy_params.lambda_thresh_trans) && (std::abs(v_t_min.x()) > 0.85);
            geometry_metrics.degenrate_rot =
                (lambda_r_min < degeneracy_params.lambda_thresh_rot) && (std::abs(v_r_min.x()) > 0.85);

            // 旧路线：直接衰减 H 的 pose 列。默认关闭——残差没变而 H 缩了 s 倍时，
            // 修正量 dx ~ s/(s^2*lambda + (P^-1)) ，先验松的方向反而 ∝ 1/s 被放大，
            // 而走廊里退化方向恰恰就是先验最松的方向。保留代码只为可复现对比。
            if (degeneracy_params.legacy_h_attenuation_en)
            {
                // lamda下限
                const double LAMBDA_SAFE = degeneracy_params.lambda_safe_norm;
                bool need_regularization = false;

                for (int k = 0; k < 6; ++k)
                {
                    if (g_eigenvalues(k) < LAMBDA_SAFE) { need_regularization = true; break; }
                }

                // H_new = V * sqrt(Lambda_damped) * V^T
                if (need_regularization)
                {
                    Eigen::Matrix<double, 6, 6> S_scale = Eigen::Matrix<double, 6, 6>::Identity();
                    for (int k = 0; k < 6; ++k)
                    {
                        if (g_eigenvalues(k) < LAMBDA_SAFE)
                        {
                            double scale = std::sqrt(std::max(g_eigenvalues(k), 1e-4) / LAMBDA_SAFE);
                            S_scale -= (1.0 - scale) * g_eigenvectors.col(k) * g_eigenvectors.col(k).transpose();
                        }
                    }

                    // S_scale ，T * S_scale * T^-1
                    Eigen::Matrix<double, 6, 6> T_inv = Eigen::Matrix<double, 6, 6>::Zero();
                    T_inv.topLeftCorner<3, 3>()       = R_wi.transpose();
                    T_inv.bottomRightCorner<3, 3>()   = degen::I3 * L_char;

                    ekfom_data.h_x.leftCols<6>() = H_pose * (T * S_scale * T_inv);
                }
            }
        }
/****
    [Degeneracy-Aware modification END: Degeneracy-Aware Subspace Projection]
 */
    solve_time += omp_get_wtime() - solve_start_;
}

/****
    [Degeneracy-Aware modification BEGIN: Degeneracy-Aware project publisher]
 */
void publish_degeneracy_info(const ros::Time &stamp, const state_ikfom &state)
{
    if (pub_eigen_values.getNumSubscribers() > 0)
    {
        // 话题布局（启动打印一次）：
        // [0..5]   lambda_norm  归一化后的 6 个特征值
        // [6..11]  diag_norm    A_geom 对角线，即体系 x/y/z/roll/pitch/yaw 的边际信息
        // [12..14] lambda_t     平移块 Schur 约简后的特征值（升序）
        // [15..17] lambda_r     旋转块 Schur 约简后的特征值（升序）
        // [18]     cond_norm    条件数
        // [19]     L_char       本帧特征臂长
        // [20]     mean_res     平均 |pd2| 残差
        // [21]     effct_feat_num
        std_msgs::Float32MultiArray eig_msg;
        eig_msg.data.resize(22);
        for (int i = 0; i < 6; ++i)
        {
            eig_msg.data[i]     = static_cast<float>(geometry_metrics.lambda_norm[i]);
            eig_msg.data[6 + i] = static_cast<float>(geometry_metrics.diag_norm[i]);
        }
        for (int i = 0; i < 3; ++i)
        {
            eig_msg.data[12 + i] = static_cast<float>(geometry_metrics.lambda_t[i]);
            eig_msg.data[15 + i] = static_cast<float>(geometry_metrics.lambda_r[i]);
        }
        eig_msg.data[18] = static_cast<float>(geometry_metrics.cond_norm);
        eig_msg.data[19] = static_cast<float>(geometry_metrics.L_char);
        eig_msg.data[20] = static_cast<float>(geometry_metrics.mean_res);
        eig_msg.data[21] = static_cast<float>(geometry_metrics.effect_feat_num);
        pub_eigen_values.publish(eig_msg);
    }

    if (pub_degeneracy_marker.getNumSubscribers() > 0 && geometry_metrics.valid)
    {
        visualization_msgs::Marker marker;
        marker.header.frame_id = "camera_init"; // FAST-LIO 的世界坐标系
        marker.header.stamp = stamp;
        marker.ns = "degeneracy";
        marker.id = 0;
        marker.type = visualization_msgs::Marker::ARROW;
        marker.action = visualization_msgs::Marker::ADD;

        // 提取最小特征值对应的平移退化向量
        Eigen::Vector3d v_deg_pos =
            state.rot.toRotationMatrix() * geometry_metrics.v_t_min;
        if (v_deg_pos.norm() > 1e-5)
        {
            v_deg_pos.normalize();
        }

        // 箭头起点：当前机器人世界坐标系位置
        geometry_msgs::Point p_start;
        p_start.x = state.pos(0);
        p_start.y = state.pos(1);
        p_start.z = state.pos(2);

        // 箭头终点：起点沿退化方向延伸 2.0 米
        geometry_msgs::Point p_end;
        const double arrow_length = 2.0;
        p_end.x = p_start.x + arrow_length * v_deg_pos(0);
        p_end.y = p_start.y + arrow_length * v_deg_pos(1);
        p_end.z = p_start.z + arrow_length * v_deg_pos(2);

        marker.points.push_back(p_start);
        marker.points.push_back(p_end);

        // 箭头线宽
        marker.scale.x = 0.08; // 轴径
        marker.scale.y = 0.16; // 箭头直径
        marker.scale.z = 0.20; // 箭头长度

        // 状态显色：严重退化显示为高亮红色，几何良好显示为绿色
        g_is_degenerate = geometry_metrics.degenrate_trans || geometry_metrics.degenrate_rot;
        if (g_is_degenerate)
        {
            marker.color.r = 1.0f;
            marker.color.g = 0.0f;
            marker.color.b = 0.0f;
            marker.color.a = 0.9f;
        }
        else
        {
            marker.color.r = 0.0f;
            marker.color.g = 1.0f;
            marker.color.b = 0.0f;
            marker.color.a = 0.4f;
        }

        pub_degeneracy_marker.publish(marker);

        // 第二支箭头：旋转块最弱轴（退化的转轴，走廊里若是 pitch 退化应指向体系 y）。
        visualization_msgs::Marker marker_rot = marker;
        marker_rot.id = 1;
        marker_rot.points.clear();
        Eigen::Vector3d v_deg_rot =
            state.rot.toRotationMatrix() * geometry_metrics.v_r_min;
        if (v_deg_rot.norm() > 1e-5)
        {
            v_deg_rot.normalize();
        }
        geometry_msgs::Point p_end_rot;
        p_end_rot.x = p_start.x + arrow_length * v_deg_rot(0);
        p_end_rot.y = p_start.y + arrow_length * v_deg_rot(1);
        p_end_rot.z = p_start.z + arrow_length * v_deg_rot(2);
        marker_rot.points.push_back(p_start);
        marker_rot.points.push_back(p_end_rot);
        marker_rot.color.r = geometry_metrics.degenrate_rot ? 1.0f : 0.0f;
        marker_rot.color.g = 0.4f;
        marker_rot.color.b = 1.0f;
        marker_rot.color.a = geometry_metrics.degenrate_rot ? 0.9f : 0.4f;
        pub_degeneracy_marker.publish(marker_rot);
    }
}
/****
    [Degeneracy-Aware modification END: Degeneracy-Aware project publisher]
 */

void submitKeyframeIfNeeded(double stamp)
{
    ;
}

int main(int argc, char** argv)
{
    ros::init(argc, argv, "laserMapping");
    ros::NodeHandle nh;

    nh.param<bool>("publish/path_en",path_en, true);
    nh.param<bool>("publish/scan_publish_en",scan_pub_en, true);
    nh.param<bool>("publish/dense_publish_en",dense_pub_en, true);
    nh.param<bool>("publish/scan_bodyframe_pub_en",scan_body_pub_en, true);
    nh.param<int>("max_iteration",NUM_MAX_ITERATIONS,4);
    nh.param<string>("map_file_path",map_file_path,"");
    nh.param<string>("common/lid_topic",lid_topic,"/livox/lidar");
    nh.param<string>("common/imu_topic", imu_topic,"/livox/imu");
    nh.param<bool>("common/time_sync_en", time_sync_en, false);
    nh.param<double>("common/time_offset_lidar_to_imu", time_diff_lidar_to_imu, 0.0);
    nh.param<double>("filter_size_corner",filter_size_corner_min,0.5);
    nh.param<double>("filter_size_surf",filter_size_surf_min,0.5);
    nh.param<double>("filter_size_map",filter_size_map_min,0.5);
    nh.param<double>("cube_side_length",cube_len,200);
    nh.param<float>("mapping/det_range",DET_RANGE,300.f);
    nh.param<double>("mapping/fov_degree",fov_deg,180);
    nh.param<double>("mapping/gyr_cov",gyr_cov,0.1);
    nh.param<double>("mapping/acc_cov",acc_cov,0.1);
    nh.param<double>("mapping/b_gyr_cov",b_gyr_cov,0.0001);
    nh.param<double>("mapping/b_acc_cov",b_acc_cov,0.0001);
    nh.param<double>("preprocess/blind", p_pre->blind, 0.01);
    nh.param<int>("preprocess/lidar_type", lidar_type, AVIA);
    nh.param<int>("preprocess/scan_line", p_pre->N_SCANS, 16);
    nh.param<int>("preprocess/timestamp_unit", p_pre->time_unit, US);
    nh.param<int>("preprocess/scan_rate", p_pre->SCAN_RATE, 10);
    nh.param<int>("point_filter_num", p_pre->point_filter_num, 2);
    nh.param<bool>("feature_extract_enable", p_pre->feature_enabled, false);
    nh.param<bool>("runtime_pos_log_enable", runtime_pos_log, 0);
    nh.param<bool>("mapping/extrinsic_est_en", extrinsic_est_en, true);
    nh.param<bool>("pcd_save/pcd_save_en", pcd_save_en, false);
    nh.param<int>("pcd_save/interval", pcd_save_interval, -1);
    nh.param<vector<double>>("mapping/extrinsic_T", extrinT, vector<double>());
    nh.param<vector<double>>("mapping/extrinsic_R", extrinR, vector<double>());
/****
    [Degeneracy-Aware modification BEGIN: Degeneracy-Aware project syntaxes]
 */
    nh.param<bool>(  "degeneracy_aware_feature/degeneracy_aware_subspace_projection", degeneracy_params.degeneracy_aware_subspace_projection, false);
    nh.param<bool>(  "degeneracy_aware_feature/diagnostics_en", degeneracy_params.diagnostics_en, false);
    nh.param<double>("degeneracy_aware_feature/lambda_thresh", degeneracy_params.lambda_thresh, 0.02);
    // 未单独配置时回退到 lambda_thresh，保持旧 yaml 可用
    nh.param<double>("degeneracy_aware_feature/lambda_thresh_trans", degeneracy_params.lambda_thresh_trans, degeneracy_params.lambda_thresh);
    nh.param<double>("degeneracy_aware_feature/lambda_thresh_rot", degeneracy_params.lambda_thresh_rot, degeneracy_params.lambda_thresh);
    nh.param<double>("degeneracy_aware_feature/lambda_safe_norm", degeneracy_params.lambda_safe_norm, 0.05);
    nh.param<bool>(  "degeneracy_aware_feature/debug_en", degeneracy_params.debug_en, false);
    nh.param<string>("degeneracy_aware_feature/path_to_logs", degeneracy_params.path_to_logs, "");
    nh.param<double>("degeneracy_aware_feature/acc_quiet_thresh", degeneracy_params.acc_quiet_thresh, 0.35);
    nh.param<double>("degeneracy_aware_feature/acc_std_thresh", degeneracy_params.acc_std_thresh, 0.25);
    nh.param<double>("degeneracy_aware_feature/gyr_quiet_thresh", degeneracy_params.gyr_quiet_thresh, 0.15);
    nh.param<double>("degeneracy_aware_feature/mu_thresh", degeneracy_params.mu_thresh, 0.3);
    nh.param<bool>(  "degeneracy_aware_feature/legacy_h_attenuation_en", degeneracy_params.legacy_h_attenuation_en, false);

    nh.param<bool>(  "pgo_backend/enable",                 pgo_config_.enabled,                false);
    nh.param<double>("pgo_backend/keyframe_distance",      pgo_config_.keyframe_distance,      1.0);
    nh.param<double>("pgo_backend/keyframe_angle_deg",     pgo_config_.keyframe_angle_deg,     10.0);
    nh.param<double>("pgo_backend/keyframe_max_interval",  pgo_config_.keyframe_max_interval,  2.0);
    nh.param<double>("pgo_backend/keyframe_voxel_leaf",    pgo_config_.keyframe_voxel_leaf,    0.4);
    nh.param<bool>(  "pgo_backend/enable_loop_factors",    pgo_config_.enable_loop_factors,    false);
    nh.param<int>(   "pgo_backend/loop_min_index_gap",     pgo_config_.loop_min_index_gap,     50);
    nh.param<int>(   "pgo_backend/loop_candidate_num",     pgo_config_.loop_candidate_num,     5);
    nh.param<int>(   "pgo_backend/loop_submap_half_width", pgo_config_.loop_submap_half_width, 10);
    nh.param<double>("pgo_backend/loop_min_time_gap",      pgo_config_.loop_min_time_gap,      30.0);
    nh.param<double>("pgo_backend/loop_search_radius",     pgo_config_.loop_search_radius,     15.0);
    nh.param<int>(   "pgo_backend/icp_max_iterations",     pgo_config_.icp_max_iterations,     50);
    nh.param<int>(   "pgo_backend/icp_min_inliers",        pgo_config_.icp_min_inliers,        150);
    nh.param<double>("pgo_backend/icp_min_inlier_ratio",   pgo_config_.icp_min_inlier_ratio,   0.2);
    nh.param<double>("pgo_backend/icp_max_correspondence", pgo_config_.icp_max_correspondence, 1.5);
    nh.param<double>("pgo_backend/icp_fitness_threshold",  pgo_config_.icp_fitness_threshold,  0.25);
    nh.param<double>("pgo_backend/gicp_voxel_leaf",        pgo_config_.gicp_voxel_leaf,        0.3);
    nh.param<bool>(  "pgo_backend/publish_global_map",     pgo_config_.publish_global_map,     false);
    nh.param<double>("pgo_backend/global_map_voxel_lear",  pgo_config_.global_map_voxel_lear,  0.1);
    ROS_INFO_STREAM(ANSI_COLOR_GREEN
        << "Degeneracy-Aware: subspace_projection="
        << (degeneracy_params.degeneracy_aware_subspace_projection ? "ON" : "OFF")
        << ", diagnostics=" << (degeneracy_params.diagnostics_en ? "ON" : "OFF")
        << ", lambda_thresh=" << degeneracy_params.lambda_thresh
        << " (trans=" << degeneracy_params.lambda_thresh_trans
        << ", rot=" << degeneracy_params.lambda_thresh_rot << ")"
        << ", lambda_safe_norm=" << degeneracy_params.lambda_safe_norm
        << ", mu_thresh=" << degeneracy_params.mu_thresh
        << ", legacy_h_atten=" << (degeneracy_params.legacy_h_attenuation_en ? "ON" : "OFF")
        << ", debug=" << (degeneracy_params.debug_en ? "ON" : "OFF")
        << ANSI_COLOR_RESET);
    if (degeneracy_params.diagnostics_en)
    {
        ROS_INFO_STREAM(ANSI_COLOR_CYAN
            << "/fast_lio/eigenvalues layout: [0..5]lambda_norm [6..11]diag_norm(x,y,z,roll,pitch,yaw) "
            << "[12..14]lambda_t [15..17]lambda_r [18]cond [19]L_char [20]mean_res [21]n_feat"
            << ANSI_COLOR_RESET);
        degeneracy_logger.open(degeneracy_params.path_to_logs);
    }
/****
    [Degeneracy-Aware modification END: Degeneracy-Aware project syntaxes]
 */

    p_pre->lidar_type = lidar_type;
    cout<<"p_pre->lidar_type "<<p_pre->lidar_type<<endl;
    
    path.header.stamp    = ros::Time::now();
    path.header.frame_id ="camera_init";

    /*** variables definition ***/
    int effect_feat_num = 0, frame_num = 0;
    double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0, aver_time_match = 0, aver_time_incre = 0, aver_time_solve = 0, aver_time_const_H_time = 0;
    bool flg_EKF_converged, EKF_stop_flg = 0;
    
    FOV_DEG = (fov_deg + 10.0) > 179.9 ? 179.9 : (fov_deg + 10.0);
    HALF_FOV_COS = cos((FOV_DEG) * 0.5 * PI_M / 180.0);

    _featsArray.reset(new PointCloudXYZI());

    memset(point_selected_surf, true, sizeof(point_selected_surf));
    memset(res_last, -1000.0f, sizeof(res_last));
    downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
    downSizeFilterMap.setLeafSize(filter_size_map_min, filter_size_map_min, filter_size_map_min);
    memset(point_selected_surf, true, sizeof(point_selected_surf));
    memset(res_last, -1000.0f, sizeof(res_last));

    Lidar_T_wrt_IMU<<VEC_FROM_ARRAY(extrinT);
    Lidar_R_wrt_IMU<<MAT_FROM_ARRAY(extrinR);
    p_imu->set_extrinsic(Lidar_T_wrt_IMU, Lidar_R_wrt_IMU);
    p_imu->set_gyr_cov(V3D(gyr_cov, gyr_cov, gyr_cov));
    p_imu->set_acc_cov(V3D(acc_cov, acc_cov, acc_cov));
    p_imu->set_gyr_bias_cov(V3D(b_gyr_cov, b_gyr_cov, b_gyr_cov));
    p_imu->set_acc_bias_cov(V3D(b_acc_cov, b_acc_cov, b_acc_cov));
    p_imu->lidar_type = lidar_type;
    double epsi[23] = {0.001};
    fill(epsi, epsi+23, 0.001);
    kf.init_dyn_share(get_f, df_dx, df_dw, h_share_model, NUM_MAX_ITERATIONS, epsi);

    /*** debug record ***/
    FILE *fp;
    string pos_log_dir = root_dir + "/Log/pos_log.txt";
    fp = fopen(pos_log_dir.c_str(),"w");

    ofstream fout_pre, fout_out, fout_dbg;
    fout_pre.open(DEBUG_FILE_DIR("mat_pre.txt"),ios::out);
    fout_out.open(DEBUG_FILE_DIR("mat_out.txt"),ios::out);
    fout_dbg.open(DEBUG_FILE_DIR("dbg.txt"),ios::out);
    if (fout_pre && fout_out)
        cout << "~~~~"<<ROOT_DIR<<" file opened" << endl;
    else
        cout << "~~~~"<<ROOT_DIR<<" doesn't exist" << endl;

    /*** ROS subscribe initialization ***/
    ros::Subscriber sub_pcl = p_pre->lidar_type == AVIA ? \
        nh.subscribe(lid_topic, 200000, livox_pcl_cbk) : \
        nh.subscribe(lid_topic, 200000, standard_pcl_cbk);
    ros::Subscriber sub_imu = nh.subscribe(imu_topic, 200000, imu_cbk);
    ros::Publisher pubLaserCloudFull = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_registered", 100000);
    ros::Publisher pubLaserCloudFull_body = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_registered_body", 100000);
    ros::Publisher pubLaserCloudEffect = nh.advertise<sensor_msgs::PointCloud2>
            ("/cloud_effected", 100000);
    ros::Publisher pubLaserCloudMap = nh.advertise<sensor_msgs::PointCloud2>
            ("/Laser_map", 100000);
    ros::Publisher pubOdomAftMapped = nh.advertise<nav_msgs::Odometry> 
            ("/Odometry", 100000);
    ros::Publisher pubPath          = nh.advertise<nav_msgs::Path> 
            ("/path", 100000);

/****
    [Degeneracy-Aware modification BEGIN: Degeneracy-Aware project publisher]
 */
    pub_degeneracy_marker = nh.advertise<visualization_msgs::Marker>("/fast_lio/degeneracy_direction", 100);
    pub_eigen_values      = nh.advertise<std_msgs::Float32MultiArray>("/fast_lio/eigenvalues", 100);
/****
    [Degeneracy-Aware modification END: Degeneracy-Aware project publisher]
 */
//------------------------------------------------------------------------------------------------------
    signal(SIGINT, SigHandle);
    ros::Rate rate(5000);

    if(pgo_config_.enabled)
    {
        pgo_backend_->start();
    }
    bool status = ros::ok();
    while (status)
    {
        if (flg_exit) break;
        ros::spinOnce();
        if(sync_packages(Measures)) 
        {
            if (flg_first_scan)
            {
                first_lidar_time = Measures.lidar_beg_time;
                p_imu->first_lidar_time = first_lidar_time;
                flg_first_scan = false;
                continue;
            }

            double t0,t1,t2,t3,t4,t5,match_start, solve_start, svd_time;

            match_time = 0;
            kdtree_search_time = 0.0;
            solve_time = 0;
            solve_const_H_time = 0;
            svd_time   = 0;
            t0 = omp_get_wtime();

            p_imu->Process(Measures, kf, feats_undistort);
            state_point = kf.get_x();
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;

            if (feats_undistort->empty() || (feats_undistort == NULL))
            {
                ROS_WARN("No point, skip this scan!\n");
                continue;
            }

            flg_EKF_inited = (Measures.lidar_beg_time - first_lidar_time) < INIT_TIME ? \
                            false : true;
            /*** Segment the map in lidar FOV ***/
            lasermap_fov_segment();

            /*** downsample the feature points in a scan ***/
            downSizeFilterSurf.setInputCloud(feats_undistort);
            downSizeFilterSurf.filter(*feats_down_body);
            t1 = omp_get_wtime();
            feats_down_size = feats_down_body->points.size();
            /*** initialize the map kdtree ***/
            if(ikdtree.Root_Node == nullptr)
            {
                if(feats_down_size > 5)
                {
                    ikdtree.set_downsample_param(filter_size_map_min);
                    feats_down_world->resize(feats_down_size);
                    for(int i = 0; i < feats_down_size; i++)
                    {
                        pointBodyToWorld(&(feats_down_body->points[i]), &(feats_down_world->points[i]));
                    }
                    ikdtree.Build(feats_down_world->points);
                }
                continue;
            }
            int featsFromMapNum = ikdtree.validnum();
            kdtree_size_st = ikdtree.size();
            
            // cout<<"[ mapping ]: In num: "<<feats_undistort->points.size()<<" downsamp "<<feats_down_size<<" Map num: "<<featsFromMapNum<<"effect num:"<<effct_feat_num<<endl;

            /*** ICP and iterated Kalman filter update ***/
            if (feats_down_size < 5)
            {
                ROS_WARN("No point, skip this scan!\n");
                continue;
            }
            
            normvec->resize(feats_down_size);
            feats_down_world->resize(feats_down_size);

            V3D ext_euler = SO3ToEuler(state_point.offset_R_L_I);
            fout_pre<<setw(20)<<Measures.lidar_beg_time - first_lidar_time<<" "<<euler_cur.transpose()<<" "<< state_point.pos.transpose()<<" "<<ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<< " " << state_point.vel.transpose() \
            <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<< endl;

            if(0) // If you need to see map point, change to "if(1)"
            {
                PointVector ().swap(ikdtree.PCL_Storage);
                ikdtree.flatten(ikdtree.Root_Node, ikdtree.PCL_Storage, NOT_RECORD);
                featsFromMap->clear();
                featsFromMap->points = ikdtree.PCL_Storage;
            }

            pointSearchInd_surf.resize(feats_down_size);
            Nearest_Points.resize(feats_down_size);
            int  rematch_num = 0;
            bool nearest_search_en = true; //

            t2 = omp_get_wtime();
            
/****
    [Degeneracy-Aware modification BEGIN: Degeneracy-Aware project]
    退化方向收紧先验，等价于给这些方向加一条「别动」的伪量测。
    必须在 update 之前做，所以 M_prior 用的是上一帧算出来的——几何的变化
    远慢于帧率，一帧的滞后可以接受。
 */
            typedef esekfom::esekf<state_ikfom, 12, input_ikfom>::cov cov23;
            // 诚实先验先存一份，h_share_model 里算 mu 用它，不用被收紧过的 P
            P_pose_honest = kf.get_P().block<6, 6>(0, 0);

            // 合同变换 diag(M, I17)：左上块、互协方差一起变。
            // 互协方差必须跟着变，否则 P 失去一致性，下一次传播就开始乱。
            auto congruence6 = [](cov23 &P, const Eigen::Matrix<double, 6, 6> &M) {
                P.block<6, 6>(0, 0)  = M * P.block<6, 6>(0, 0) * M.transpose();
                P.block<6, 17>(0, 6) = M * P.block<6, 17>(0, 6);
                P.block<17, 6>(6, 0) = P.block<6, 17>(0, 6).transpose();
            };

            // M_prior 是上一帧算出来的（必须在 update 之前用，而 mu 是 update
            // 过程中才算出来的）。几何的变化远慢于帧率，一帧的滞后可以接受。
            Eigen::Matrix<double, 6, 6> M_applied = degen::I6;
            bool prior_tightened = false;
            if (degeneracy_params.degeneracy_aware_subspace_projection &&
                geometry_metrics.mu_valid &&
                !geometry_metrics.M_prior.isIdentity(1e-9))
            {
                M_applied       = geometry_metrics.M_prior;
                prior_tightened = true;
                cov23 P = kf.get_P();
                congruence6(P, M_applied);
                kf.change_P(P);
            }
 /****
    [Degeneracy-Aware modification END: Degeneracy-Aware project]
 */
            /*** iterated state estimation ***/
            double t_update_start = omp_get_wtime();
            double solve_H_time = 0;
            kf.update_iterated_dyn_share_modified(LASER_POINT_COV, solve_H_time);

            // 收紧只为了这一次 update 压低退化方向上的增益，用完立刻按 M^-1 撑回去。
            // 不还原的话 P 会逐帧越缩越小（收紧压低 mu -> 下一帧收得更狠）。
            // 还原后的后验与不收紧时几乎完全一致（退化方向上量测本来就没贡献信息），
            // 唯一留下的差别正是我们想要的：状态在退化方向上没被推动。
            if (prior_tightened)
            {
                cov23 P = kf.get_P();
                congruence6(P, M_applied.inverse());
                kf.change_P(P);
            }
            state_point = kf.get_x();
            euler_cur = SO3ToEuler(state_point.rot);
            pos_lid = state_point.pos + state_point.rot * state_point.offset_T_L_I;
            geoQuat.x = state_point.rot.coeffs()[0];
            geoQuat.y = state_point.rot.coeffs()[1];
            geoQuat.z = state_point.rot.coeffs()[2];
            geoQuat.w = state_point.rot.coeffs()[3];

            double t_update_end = omp_get_wtime();

            /******* Publish odometry *******/
            publish_odometry(pubOdomAftMapped);

            
/****
    [Degeneracy-Aware modification BEGIN: Degeneracy-Aware project]
 */
            if (geometry_metrics.valid && geometry_metrics.degenrate_trans)
            {
                ROS_WARN_THROTTLE(1.0, "X方向(前进方向)可能存在退化: lambda_t_min=%.4f",
                                  geometry_metrics.lambda_t[0]);
            }
            if (geometry_metrics.valid && geometry_metrics.degenrate_rot)
            {
                ROS_WARN_THROTTLE(1.0, "Y俯仰角可能存在退化: lambda_r_min=%.4f",
                                  geometry_metrics.lambda_r[0]);
            }
            geometry_metrics.timestamp = lidar_end_time;
            if(degeneracy_params.diagnostics_en)
            {
                gravity_metrics.timestamp = lidar_end_time;
                double accs = G_m_s2 / p_imu -> get_mean_acc().norm();
                degen::analyzeGravity(Measures.imu, 
                                     state_point,   
                                     accs, 
                                     degeneracy_params, 
                                     gravity_metrics);
                {
                    static bool   traj_init = false;
                    static V3D    last_pos  = V3D::Zero();
                    static double arc_len   = 0.0;
                    static double z_pred    = 0.0;
                    static double z_grav    = 0.0;
                    static double pitch_hold_rad = 0.0;
                    static std::deque<std::pair<double, double>> win; // arc_len, z

                    const V3D cur_pos = state_point.pos;
                    if(!traj_init)
                    {
                        last_pos = cur_pos;
                        traj_init = true;
                    }
                    const V3D d = cur_pos - last_pos;
                    const double d_arc = std::hypot(d.x(), d.y());
                    arc_len += d_arc;
                    last_pos = cur_pos;

                    traj_metrics.arc_len = arc_len;
                    traj_metrics.z = cur_pos.z();

                    const double WIN_ARC = 10.0;
                    win.emplace_back(arc_len, cur_pos.z());
                    while(win.size() > 2
                       && (arc_len - win.front().first > WIN_ARC))
                    {
                        win.pop_front();
                    }
                    if(win.size() >= 3)
                    {
                        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
                        const int n = win.size();
                        for(const auto& q : win)
                        {
                            sx += q.first;
                            sy += q.second;
                            sxx += q.first * q.first;
                            sxy += q.first * q.second;
                        }
                        const double den = n * sxx - sx * sx;;
                        traj_metrics.dz_darc = (std::fabs(den) > 1e-9) ? (n * sxy - sx * sy) / den : 0.0;

                    }

                    // 低动态窗口只负责刷新 pitch 估计；积分必须对全部弧长做。
                    // 若把积分也关进 if 里，z_pred 会按 quiet 占空比等比例少算
                    // （占空比 1/3 就只有真值的 1/3），闭环判据失去意义。
                    if(gravity_metrics.quiet)
                    {
                        pitch_hold_rad = gravity_metrics.att_res_pitch / degen::kRad2Deg;
                    }
                    z_pred += std::sin(pitch_hold_rad) * d_arc;
                    traj_metrics.z_pred = z_pred;

                    // 地面真水平时位移 d 垂直于真重力，估计器里的 dz 就全由重力
                    // 估计的倾斜决定：dz_grav = (d.x*g.x + d.y*g.y) / (-g.z)。
                    // 不依赖静止窗口，每帧都有效，是比 z_pred 更硬的见证量。
                    {
                        const V3D&   g  = gravity_metrics.grav_w;
                        const double gz = -g.z();
                        if(std::fabs(gz) > 1e-6)
                        {
                            z_grav += (d.x() * g.x() + d.y() * g.y()) / gz;
                        }
                    }
                    traj_metrics.z_grav = z_grav;
                };

                // 一帧一行 CSV + 终端彩色摘要（终端由 debug_en 单独控制）
                degeneracy_logger.write(geometry_metrics, gravity_metrics, traj_metrics);
                degen::printConsole(geometry_metrics, gravity_metrics,
                                    traj_metrics, degeneracy_params);
            }
            publish_degeneracy_info(ros::Time().fromSec(lidar_end_time), state_point);
/****
    [Degeneracy-Aware modification END: Degeneracy-Aware project publisher]
 */

            /*** add the feature points to map kdtree ***/
            t3 = omp_get_wtime();
            map_incremental();
            t5 = omp_get_wtime();
            
            /******* Publish points *******/
            if (path_en)                         publish_path(pubPath);
            if (scan_pub_en || pcd_save_en)      publish_frame_world(pubLaserCloudFull);
            if (scan_pub_en && scan_body_pub_en) publish_frame_body(pubLaserCloudFull_body);
            // publish_effect_world(pubLaserCloudEffect);
            // publish_map(pubLaserCloudMap);

            /*** Debug variables ***/
            if (runtime_pos_log)
            {
                frame_num ++;
                kdtree_size_end = ikdtree.size();
                aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t5 - t0) / frame_num;
                aver_time_icp = aver_time_icp * (frame_num - 1)/frame_num + (t_update_end - t_update_start) / frame_num;
                aver_time_match = aver_time_match * (frame_num - 1)/frame_num + (match_time)/frame_num;
                aver_time_incre = aver_time_incre * (frame_num - 1)/frame_num + (kdtree_incremental_time)/frame_num;
                aver_time_solve = aver_time_solve * (frame_num - 1)/frame_num + (solve_time + solve_H_time)/frame_num;
                aver_time_const_H_time = aver_time_const_H_time * (frame_num - 1)/frame_num + solve_time / frame_num;
                T1[time_log_counter] = Measures.lidar_beg_time;
                s_plot[time_log_counter] = t5 - t0;
                s_plot2[time_log_counter] = feats_undistort->points.size();
                s_plot3[time_log_counter] = kdtree_incremental_time;
                s_plot4[time_log_counter] = kdtree_search_time;
                s_plot5[time_log_counter] = kdtree_delete_counter;
                s_plot6[time_log_counter] = kdtree_delete_time;
                s_plot7[time_log_counter] = kdtree_size_st;
                s_plot8[time_log_counter] = kdtree_size_end;
                s_plot9[time_log_counter] = aver_time_consu;
                s_plot10[time_log_counter] = add_point_size;
                time_log_counter ++;
                printf("[ mapping ]: time: IMU + Map + Input Downsample: %0.6f ave match: %0.6f ave solve: %0.6f  ave ICP: %0.6f  map incre: %0.6f ave total: %0.6f icp: %0.6f construct H: %0.6f \n",t1-t0,aver_time_match,aver_time_solve,t3-t1,t5-t3,aver_time_consu,aver_time_icp, aver_time_const_H_time);
                ext_euler = SO3ToEuler(state_point.offset_R_L_I);
                fout_out << setw(20) << Measures.lidar_beg_time - first_lidar_time << " " << euler_cur.transpose() << " " << state_point.pos.transpose()<< " " << ext_euler.transpose() << " "<<state_point.offset_T_L_I.transpose()<<" "<< state_point.vel.transpose() \
                <<" "<<state_point.bg.transpose()<<" "<<state_point.ba.transpose()<<" "<<state_point.grav<<" "<<feats_undistort->points.size()<<endl;
                dump_lio_state_to_log(fp);
            }
        }

        status = ros::ok();
        rate.sleep();
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
    /* 2. pcd save will largely influence the real-time performences **/
    if (pcl_wait_save->size() > 0 && pcd_save_en)
    {
        string file_name = string("scans.pcd");
        string all_points_dir(string(string(ROOT_DIR) + "PCD/") + file_name);
        pcl::PCDWriter pcd_writer;
        cout << "current scan saved to /PCD/" << file_name<<endl;
        pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
    }

    fout_out.close();
    fout_pre.close();
    degeneracy_logger.close();

    if (runtime_pos_log)
    {
        vector<double> t, s_vec, s_vec2, s_vec3, s_vec4, s_vec5, s_vec6, s_vec7;    
        FILE *fp2;
        string log_dir = root_dir + "/Log/fast_lio_time_log.csv";
        fp2 = fopen(log_dir.c_str(),"w");
        fprintf(fp2,"time_stamp, total time, scan point size, incremental time, search time, delete size, delete time, tree size st, tree size end, add point size, preprocess time\n");
        for (int i = 0;i<time_log_counter; i++){
            fprintf(fp2,"%0.8f,%0.8f,%d,%0.8f,%0.8f,%d,%0.8f,%d,%d,%d,%0.8f\n",T1[i],s_plot[i],int(s_plot2[i]),s_plot3[i],s_plot4[i],int(s_plot5[i]),s_plot6[i],int(s_plot7[i]),int(s_plot8[i]), int(s_plot10[i]), s_plot11[i]);
            t.push_back(T1[i]);
            s_vec.push_back(s_plot9[i]);
            s_vec2.push_back(s_plot3[i] + s_plot6[i]);
            s_vec3.push_back(s_plot4[i]);
            s_vec5.push_back(s_plot[i]);
        }
        fclose(fp2);
    }

    return 0;
}
