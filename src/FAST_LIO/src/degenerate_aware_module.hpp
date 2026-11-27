#ifndef DEGENERATE_AWARE_MODULE_HPP_
#define DEGENERATE_AWARE_MODULE_HPP_

// #include <Eigen/src/Core/Matrix.h>
#include <Eigen/Dense>
//#include <Eigen/src/Core/Matrix.h>
#include <string>
#include <fstream>
#include <sensor_msgs/Imu.h>
#include <use-ikfom.hpp>
#include <deque>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>


#define ANSI_COLOR_RESET   "\033[0m"
#define ANSI_COLOR_RED     "\033[31m"
#define ANSI_COLOR_GREEN   "\033[32m"
#define ANSI_COLOR_YELLOW  "\033[33m"
#define ANSI_COLOR_BLUE    "\033[34m"
#define ANSI_COLOR_MAGENTA "\033[35m"
#define ANSI_COLOR_CYAN    "\033[36m"
#define ANSI_COLOR_BOLD    "\033[1m"

namespace degen {
    constexpr double kRad2Deg = 180.0 / 3.14159265358979323846; // 57.29577951308232
    struct Params {
        bool degeneracy_aware_subspace_projection;
        bool diagnostics_en;
        bool debug_en;            // 终端彩色打印开关，只影响终端，不影响 CSV
        std::string path_to_logs; // CSV 输出路径，空则用 Log/degeneracy_log.csv

        // 平移与旋转的最小特征值量纲不可比，必须分开标定。
        // 走廊实测：lam_t 两总体只差 1.8x（没真退化），lam_r 差 6.2x。
        double lambda_thresh;       // 二者未配置时的回退值
        double lambda_thresh_trans;
        double lambda_thresh_rot;
        double lambda_safe_norm;  // 该值必须用诊断数据标定后再启用投影。

        double acc_quiet_thresh;
        double acc_std_thresh;
        double gyr_quiet_thresh;

        Params(){
            degeneracy_aware_subspace_projection = false;
            diagnostics_en                       = false;
            debug_en                             = false;
            path_to_logs                         = "";
            lambda_thresh                        = 0.02;
            lambda_thresh_trans                  = 0.075;
            lambda_thresh_rot                    = 0.046;
            lambda_safe_norm                     = 0.05;
            acc_quiet_thresh                     = 0.35;
            acc_std_thresh                       = 0.25;
            gyr_quiet_thresh                     = 0.15;
        };
    };

    struct TrajMetrics
    {
        double arc_len          = 0.0; // 累积弧长
        double z                = 0.0; // 当前高度
        double dz_darc          = 0.0; // 滑窗最小斜率
        double z_pred           = 0.0; // 预测高度（pitch 残差积分，依赖低动态窗口）
        double z_grav           = 0.0; // 重力倾角在航向上的投影积分，每帧都有效
    };

    struct GeometryMetrics {
        double timestamp        = 0.0;
        double L_char           = 0.0;
        double mean_res         = 0.0;    // 平均|pd2|残差

        double lambda_raw[6]    = {0.0};
        double lambda_norm[6]   = {0.0};
        double cond_norm        = 1.0;

        double diag_norm[6]     = {0.0};

        double lambda_t[3]      = {0.0};
        double lambda_r[3]      = {0.0};

        // IMU 体系下的方向（x 前进 / y 俯仰），
        // 用 state_point.rot 转回世界系。
        Eigen::Vector3d v_t_min = Eigen::Vector3d::Zero();
        Eigen::Vector3d v_r_min = Eigen::Vector3d::Zero();

        int effect_feat_num     = 0;
        bool valid              = false;  // 本帧诊断量是否有效（点数不足时为 false）

        bool degenrate_trans    = false;
        bool degenrate_rot      = false;
    };

    struct GravityMetrics {
        double timestamp        = 0.0;

        double acc_norm_mean    = 0.0;
        double acc_norm_std     = 0.0;
        double gyr_norm_max     = 0.0;

        // only avalible when quiet is TRUE
        double att_res_deg      = 0.0;  // define as the angle between actual gravity vector and predicted vector 
        double att_res_roll     = 0.0;  // x direction
        double att_res_pitch    = 0.0;  // y direction //

        double grav_tilt_deg    = 0.0;
        double grav_tilt_dir    = 0.0;

        Eigen::Vector3d grav_w  = Eigen::Vector3d::Zero();
        Eigen::Vector3d ba      = Eigen::Vector3d::Zero();
        Eigen::Vector3d bg      = Eigen::Vector3d::Zero();

        bool quiet              = false;
    };

    void analyzeGravity(const std::deque<sensor_msgs::Imu::ConstPtr>& imu,
                                    const state_ikfom& s,
                                    double acc_scale,
                                    const Params& param,
                                    GravityMetrics& out);


    // 一帧诊断量落盘成一行 CSV。字段顺序见 writeHeader()。
    class Logger {
    public:
        ~Logger();
        // path 为空时写到 ROOT_DIR/Log/degeneracy_log.csv
        bool open(const std::string& path);
        bool isOpen() const { return fout_.is_open(); }
        void write(const GeometryMetrics& geo,
                   const GravityMetrics& grav,
                   const TrajMetrics&    traj);
        void close();

    private:
        void writeHeader();
        std::ofstream fout_;
    };

    // 终端彩色打印，1 Hz 限流。由 Params::debug_en 控制是否调用。
    void printConsole(const GeometryMetrics& geo,
                      const GravityMetrics& grav,
                      const TrajMetrics&    traj,
                      const Params&         param);
}

#endif //DEGENERATE_AWARE_MODULE_HPP_