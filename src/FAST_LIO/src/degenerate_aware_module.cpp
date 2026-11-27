#include "degenerate_aware_module.hpp"
#include "diagnostic_io.hpp"
#include "common_lib.h"
#include <ros/ros.h>
#include <cmath>
#include <cstdio>
#include <iomanip>

void degen::analyzeGravity(const std::deque<sensor_msgs::Imu::ConstPtr> &imu, 
                           const state_ikfom &s, 
                           double acc_scale, 
                           const Params &param, 
                           GravityMetrics &out)
{
    out.ba     = Eigen::Vector3d(s.ba[0], s.ba[1], s.ba[2]);
    out.bg     = Eigen::Vector3d(s.bg[0], s.bg[1], s.bg[2]);
    out.grav_w = Eigen::Vector3d(s.grav[0], s.grav[1], s.grav[2]);

    // World系的倾角，每一帧计算
    static bool g_ref_init =false;
    static Eigen::Vector3d g_ref = Eigen::Vector3d::Zero();
    if(!g_ref_init && out.grav_w.norm() > 1e-6)
    {
        g_ref = out.grav_w.normalized();
        g_ref_init = true;
    }

    if(g_ref_init)
    {
        Eigen::Vector3d gn = out.grav_w.normalized();
        // 超绝防止NaN错误
        double c = std::max(-1.0, std::min(1.0, gn.dot(g_ref)));
        out.grav_tilt_deg = std::acos(c) * degen::kRad2Deg;
        Eigen::Vector3d axis = g_ref.cross(gn);
        out.grav_tilt_dir = std::atan2(axis.y(), axis.x()) * degen::kRad2Deg;
    }

    if(imu.empty())
    {
        out.quiet = false;
        return;
    }
    const int N = imu.size();
    Eigen::Vector3d a_sum = Eigen::Vector3d::Zero();
    double n_sum = 0.0, n2_sum = 0.0, gyr_max = 0.0;
    for(const auto& m : imu)
    {
        Eigen::Vector3d a(m -> linear_acceleration.x,
                          m -> linear_acceleration.y,
                          m -> linear_acceleration.z);
        // 必须扣掉 ba 再判静止：走廊数据 |ba| 峰值 0.465 m/s^2，已超过
        // acc_quiet_thresh 本身，不扣的话最需要静止窗口时它恰好失效。
        a = a * acc_scale - out.ba;
        a_sum += a;
        double an = a.norm();
        n_sum += an;
        n2_sum += an * an;

        Eigen::Vector3d w(m -> angular_velocity.x,
                          m -> angular_velocity.y,
                          m -> angular_velocity.z);
        gyr_max = std::max(gyr_max, (w - out.bg).norm());
    }

    out.acc_norm_mean = n_sum / N;
    out.acc_norm_std  = std::sqrt(std::max(0.0,
                                    n2_sum / N - out.acc_norm_mean * out.acc_norm_mean));
    out.gyr_norm_max  = gyr_max;

    out.quiet         = std::fabs(out.acc_norm_mean - G_m_s2) < param.acc_quiet_thresh
                     && out.acc_norm_std < param.acc_std_thresh
                     && out.gyr_norm_max < param.gyr_quiet_thresh;
    if(!out.quiet)
        return;

    // 姿态残差
    Eigen::Vector3d g_meas_b = -(a_sum / N).normalized();
    Eigen::Vector3d g_pred_b = (s.rot.conjugate() * out.grav_w).normalized();

    double c = std::max(-1.0, std::min(1.0, g_meas_b.dot(g_pred_b)));
    out.att_res_deg = std::acos(c) * degen::kRad2Deg;
    
    Eigen::Vector3d e = g_pred_b.cross(g_meas_b);
    out.att_res_roll  = e.x() * degen::kRad2Deg;
    out.att_res_pitch = e.y() * degen::kRad2Deg; 
}
/****
    [Degeneracy-Aware modification BEGIN: CSV logger & console print]
 */

degen::Logger::~Logger()
{
    close();
}

bool degen::Logger::open(const std::string &path)
{
    if (fout_.is_open()) return true;

    const std::string file = path.empty()
                           ? (std::string(ROOT_DIR) + "Log/degeneracy_log.csv")
                           : path;
    fout_.open(file.c_str(), std::ios::out | std::ios::trunc);
    if (!fout_.is_open())
    {
        ROS_ERROR_STREAM(ANSI_COLOR_RED << "[degen] CSV 打开失败: " << file
                                        << " (Log/ 目录是否存在?)" << ANSI_COLOR_RESET);
        return false;
    }
    rows_ = 0;
    fout_ << std::fixed;
    writeHeader();
    ROS_INFO_STREAM(ANSI_COLOR_GREEN << "[degen] CSV: " << file << ANSI_COLOR_RESET);
    return true;
}

void degen::Logger::close()
{
    if (fout_.is_open())
    {
        fout_.flush();
        fout_.close();
    }
}

// 表头与 write() 必须逐列对应，改一处就要改另一处
void degen::Logger::writeHeader()
{
    fout_ << "t,n_feat,L_char,mean_res,"
          << "lam_n0,lam_n1,lam_n2,lam_n3,lam_n4,lam_n5,"
          << "diag_x,diag_y,diag_z,diag_roll,diag_pitch,diag_yaw,"
          << "cond_norm,"
          << "lam_t0,lam_t1,lam_t2,lam_r0,lam_r1,lam_r2,"
          << "vt_x,vt_y,vt_z,vr_x,vr_y,vr_z,"
          << "degen_trans,degen_rot,"
          << "quiet,acc_mean,acc_std,gyr_max,"
          << "att_res_deg,att_res_roll,att_res_pitch,"
          << "grav_tilt_deg,grav_tilt_dir,grav_x,grav_y,grav_z,"
          << "ba_x,ba_y,ba_z,bg_x,bg_y,bg_z,"
          << "arc_len,z,dz_darc,z_pred,z_grav,"
          << "mu0,mu1,mu2,mu3,mu4,mu5,frame_id,geometry_valid,mu_valid,att_res_valid";
    diagnostic::poseHeader(fout_, "odom_imu_");
    diagnostic::poseHeader(fout_, "odom_lidar_");
    diagnostic::poseHeader(fout_, "imu_T_lidar_");
    fout_ << '\n';
    fout_.flush();
}

void degen::Logger::write(const GeometryMetrics &geo,
                          const GravityMetrics &grav,
                          const TrajMetrics &traj, std::uint64_t frame_id,
                          const state_ikfom& state)
{
    if (!fout_.is_open()) return;

    // 几何块无效时（点数不足）几何列一律写 0，不能沿用上一帧的残值：
    // 那样离线画图会看到一条假的平线。重力/轨迹列照常记录。
    // n_feat=0 即是该帧几何无效的标志。
    const bool gv = geo.valid;
    fout_ << std::setprecision(6) << geo.timestamp << ','
          << (gv ? geo.effect_feat_num : 0) << ','
          << (gv ? geo.L_char : 0.0) << ',' << (gv ? geo.mean_res : 0.0);

    for (int i = 0; i < 6; ++i) fout_ << ',' << (gv ? geo.lambda_norm[i] : 0.0);
    for (int i = 0; i < 6; ++i) fout_ << ',' << (gv ? geo.diag_norm[i] : 0.0);
    fout_ << ',' << (gv ? geo.cond_norm : 0.0);
    for (int i = 0; i < 3; ++i) fout_ << ',' << (gv ? geo.lambda_t[i] : 0.0);
    for (int i = 0; i < 3; ++i) fout_ << ',' << (gv ? geo.lambda_r[i] : 0.0);
    for (int i = 0; i < 3; ++i) fout_ << ',' << (gv ? geo.v_t_min(i) : 0.0);
    for (int i = 0; i < 3; ++i) fout_ << ',' << (gv ? geo.v_r_min(i) : 0.0);
    fout_ << ',' << (gv && geo.degenrate_trans ? 1 : 0)
          << ',' << (gv && geo.degenrate_rot   ? 1 : 0);

    fout_ << ',' << (grav.quiet ? 1 : 0)
          << ',' << grav.acc_norm_mean
          << ',' << grav.acc_norm_std
          << ',' << grav.gyr_norm_max
          << ',' << grav.att_res_deg
          << ',' << grav.att_res_roll
          << ',' << grav.att_res_pitch
          << ',' << grav.grav_tilt_deg
          << ',' << grav.grav_tilt_dir;
    for (int i = 0; i < 3; ++i) fout_ << ',' << grav.grav_w(i);
    for (int i = 0; i < 3; ++i) fout_ << ',' << grav.ba(i);
    for (int i = 0; i < 3; ++i) fout_ << ',' << grav.bg(i);

    fout_ << ',' << traj.arc_len
          << ',' << traj.z
          << ',' << traj.dz_darc
          << ',' << traj.z_pred
          << ',' << traj.z_grav;
    
    for (int i = 0; i < 6; ++i) fout_ << ',' << geo.mu[i];

    Eigen::Isometry3d odom_imu = Eigen::Isometry3d::Identity();
    odom_imu.linear() = state.rot.toRotationMatrix();
    odom_imu.translation() = state.pos;
    Eigen::Isometry3d imu_lidar = Eigen::Isometry3d::Identity();
    imu_lidar.linear() = state.offset_R_L_I.toRotationMatrix();
    imu_lidar.translation() = state.offset_T_L_I;
    fout_ << ',' << frame_id << ',' << gv << ',' << geo.mu_valid << ',' << grav.quiet
          << std::setprecision(9);
    diagnostic::pose(fout_, odom_imu);
    diagnostic::pose(fout_, odom_imu * imu_lidar);
    diagnostic::pose(fout_, imu_lidar);

    fout_ << '\n';

    // 不每帧 flush，攒够一批再落盘；析构和 close() 会补最后一次
    diagnostic::check(fout_, "degeneracy_log.csv", ++rows_ % 20 == 0);
}

void degen::printConsole(const GeometryMetrics &geo,
                         const GravityMetrics &grav,
                         const TrajMetrics &traj,
                         const Params &param)
{
    if (!param.debug_en) return;

    char buf[512];

    // 青色：几何观测度。lam_t/lam_r 是分块 Schur 约简后的最小特征值
    if (geo.valid)
    {
        snprintf(buf, sizeof(buf),
                 "[GEO ] n=%4d L=%5.2f res=%.3f | lam_t=%.4f lam_r=%.4f cond=%7.1f | "
                 "diag xyz=%.3f/%.3f/%.3f rpy=%.3f/%.3f/%.3f",
                 geo.effect_feat_num, geo.L_char, geo.mean_res,
                 geo.lambda_t[0], geo.lambda_r[0], geo.cond_norm,
                 geo.diag_norm[0], geo.diag_norm[1], geo.diag_norm[2],
                 geo.diag_norm[3], geo.diag_norm[4], geo.diag_norm[5]);
        ROS_INFO_STREAM_THROTTLE(1.0, ANSI_COLOR_CYAN << buf << ANSI_COLOR_RESET);
    }

    // 红色：退化命中，说明该方向已经几乎没有 LiDAR 约束
    if (geo.valid && (geo.degenrate_trans || geo.degenrate_rot))
    {
        snprintf(buf, sizeof(buf),
                 "[DEGEN] trans=%d(v_t=[%.2f %.2f %.2f]) rot=%d(v_r=[%.2f %.2f %.2f])",
                 geo.degenrate_trans ? 1 : 0,
                 geo.v_t_min.x(), geo.v_t_min.y(), geo.v_t_min.z(),
                 geo.degenrate_rot ? 1 : 0,
                 geo.v_r_min.x(), geo.v_r_min.y(), geo.v_r_min.z());
        ROS_INFO_STREAM_THROTTLE(1.0, ANSI_COLOR_RED << ANSI_COLOR_BOLD
                                      << buf << ANSI_COLOR_RESET);
    }

    // 洋红：重力见证。att_res 只在低动态窗口有效，grav_tilt 每帧都有效
    if (grav.quiet)
    {
        snprintf(buf, sizeof(buf),
                 "[GRAV] QUIET att=%.3fdeg (roll=%.3f pitch=%.3f) tilt=%.3fdeg@%.0f | "
                 "ba=[%.3f %.3f %.3f] bg=[%.4f %.4f %.4f]",
                 grav.att_res_deg, grav.att_res_roll, grav.att_res_pitch,
                 grav.grav_tilt_deg, grav.grav_tilt_dir,
                 grav.ba.x(), grav.ba.y(), grav.ba.z(),
                 grav.bg.x(), grav.bg.y(), grav.bg.z());
        ROS_INFO_STREAM_THROTTLE(1.0, ANSI_COLOR_MAGENTA << buf << ANSI_COLOR_RESET);
    }
    else
    {
        snprintf(buf, sizeof(buf),
                 "[GRAV] move  tilt=%.3fdeg@%.0f | acc=%.2f+-%.2f gyr=%.3f",
                 grav.grav_tilt_deg, grav.grav_tilt_dir,
                 grav.acc_norm_mean, grav.acc_norm_std, grav.gyr_norm_max);
        ROS_INFO_STREAM_THROTTLE(1.0, ANSI_COLOR_YELLOW << buf << ANSI_COLOR_RESET);
    }

    // 蓝色：弓形本体。dz_darc 与 sin(att_res_pitch) 吻合即坐实重力漂移为根因
    snprintf(buf, sizeof(buf),
             "[TRAJ] arc=%8.2fm z=%7.3f dz/darc=%+.5f z_pred=%7.3f",
             traj.arc_len, traj.z, traj.dz_darc, traj.z_pred);
    ROS_INFO_STREAM_THROTTLE(1.0, ANSI_COLOR_BLUE << buf << ANSI_COLOR_RESET);
}

/****
    [Degeneracy-Aware modification END: CSV logger & console print]
 */
