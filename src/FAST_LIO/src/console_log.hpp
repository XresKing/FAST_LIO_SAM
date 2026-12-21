#ifndef FAST_LIO_CONSOLE_LOG_HPP
#define FAST_LIO_CONSOLE_LOG_HPP

#include <ros/ros.h>
#include <atomic>
#include <cmath>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>

namespace fastlio_log
{
enum class Level { Info, Warning, Error };
inline std::atomic<bool> color_enabled{true};
inline std::atomic<bool> verbose_enabled{false};
inline std::atomic<bool> keyframe_enabled{true};
inline std::atomic<double> status_interval{1.0};

inline void configure(bool color, bool verbose, bool keyframes, double interval)
{
    color_enabled.store(color);
    verbose_enabled.store(verbose);
    keyframe_enabled.store(keyframes);
    status_interval.store(std::isfinite(interval) && interval > 0.0 ? interval : 1.0);
}

inline const char* color(Level level, const std::string& module)
{
    if(level == Level::Error) return "\033[31m";
    if(level == Level::Warning) return "\033[33m";
    if(module == "KEYFRAME" || module == "STATUS") return "\033[36m";
    if(module == "GICP" || module == "PERF") return "\033[34m";
    if(module == "LOOP" || module == "RECOVERY") return "\033[35m";
    return "\033[32m";
}

inline std::string singleLine(std::string text)
{
    for(char& ch : text)
    {
        if(ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
    }
    return text;
}

inline std::string format(Level level, const std::string& module, const std::string& event, const std::string& fields)
{
    const bool colored = color_enabled.load();
    return (colored ? std::string(color(level, module)) : std::string()) +
        "[FASTLIO][" + singleLine(module) + "] event=" + singleLine(event) +
        (fields.empty() ? "" : " " + singleLine(fields)) + (colored ? "\033[0m" : "");
}

// Wall time: pausing /clock must not prevent status throttling or shutdown logs.
class RateGate
{
public:
    bool ready(double now, double interval, bool changed = false)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if(changed || !has_last_ || now < last_ || now - last_ >= interval)
        {
            has_last_ = true;
            last_ = now;
            return true;
        }
        return false;
    }
private:
    std::mutex mutex_;
    bool has_last_ = false;
    double last_ = 0.0;
};
} // namespace fastlio_log

// One ROS message per event; streaming also provides consistent numeric precision.
#define FL_LOG_IMPL(ros_macro, level, module, event, fields) \
    do \
    { \
        std::ostringstream fl_message; \
        fl_message << std::fixed << std::setprecision(3) << fields; \
        ros_macro(fastlio_log::format(level, module, event, fl_message.str())); \
    } while(false)
#define FL_INFO(module, event, fields) FL_LOG_IMPL(ROS_INFO_STREAM, fastlio_log::Level::Info, module, event, fields)
#define FL_WARN(module, event, fields) FL_LOG_IMPL(ROS_WARN_STREAM, fastlio_log::Level::Warning, module, event, fields)
#define FL_ERROR(module, event, fields) FL_LOG_IMPL(ROS_ERROR_STREAM, fastlio_log::Level::Error, module, event, fields)
#define FL_FATAL(module, event, fields) FL_LOG_IMPL(ROS_FATAL_STREAM, fastlio_log::Level::Error, module, event, fields)
#define FL_DETAIL(module, event, fields) \
    do \
    { \
        if(fastlio_log::verbose_enabled.load()) FL_INFO(module, event, fields); \
    } while(false)
#define FL_WARN_EVERY(seconds, module, event, fields) \
    do \
    { \
        static fastlio_log::RateGate fl_gate; \
        if(fl_gate.ready(ros::WallTime::now().toSec(), seconds)) FL_WARN(module, event, fields); \
    } while(false)
#define FL_ERROR_EVERY(seconds, module, event, fields) \
    do \
    { \
        static fastlio_log::RateGate fl_gate; \
        if(fl_gate.ready(ros::WallTime::now().toSec(), seconds)) FL_ERROR(module, event, fields); \
    } while(false)
#endif // FAST_LIO_CONSOLE_LOG_HPP