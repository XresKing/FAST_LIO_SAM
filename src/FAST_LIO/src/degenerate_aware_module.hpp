#ifndef DEGENERATE_AWARE_MODULE_HPP_
#define DEGENERATE_AWARE_MODULE_HPP_

// #include <Eigen/src/Core/Matrix.h>
#include <Eigen/Dense>
#include <string>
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
    struct Params {
        bool degeneracy_aware_subspace_projection;
        bool diagnostics_en;
        std::string path_to_logs;
        double lambda_thresh;

        // 该值必须用诊断数据标定后再启用投影。
        double lambda_safe_norm;

        Params(){
            degeneracy_aware_subspace_projection = false;
            diagnostics_en                       = false;
            path_to_logs                         = "";
            lambda_thresh                        = 0.02;
            lambda_safe_norm                     = 0.05;
        };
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

    };
    void analyzeGravity(const std::deque<sensor_msgs::Imu::ConstPtr>& imu,
                                    const state_ikfom& state,
                                    const Params& param,
                                    GeometryMetrics& out);


    class Logger {
    public:
        void writeHeader();
        void write(const GeometryMetrics&);
    };
}

#endif //DEGENERATE_AWARE_MODULE_HPP_