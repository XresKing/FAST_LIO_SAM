#ifndef FAST_LIO_DIAGNOSTIC_IO_HPP
#define FAST_LIO_DIAGNOSTIC_IO_HPP
#include "console_log.hpp"

#include <Eigen/Geometry>
#include <fstream>
#include <iomanip>
#include <ros/console.h>
#include <string>

// Small serialization helpers shared by the existing mapper/logger/backend.
// No ownership, threads, or estimator state live here.
namespace diagnostic
{
inline void poseHeader(std::ostream& out, const std::string& prefix)
{
    for(const char* name : {"x", "y", "z", "qx", "qy", "qz", "qw"})
        out << ',' << prefix << name;
}

inline void pose(std::ostream& out, const Eigen::Isometry3d& transform)
{
    const Eigen::Quaterniond q(transform.linear());
    out << ',' << transform.translation().x() << ',' << transform.translation().y()
        << ',' << transform.translation().z() << ',' << q.x() << ',' << q.y()
        << ',' << q.z() << ',' << q.w();
}

inline bool open(std::ofstream& out, const std::string& path)
{
    out.open(path, std::ios::out | std::ios::trunc);
    if(!out)
    {
        FL_ERROR("DIAGNOSTICS", "open_failed", "file=" << path);
        return false;
    }
    out << std::setprecision(17);
    return true;
}

inline void check(std::ofstream& out, const char* name, bool flush = false)
{
    if(!out.is_open()) return;
    if(flush) out.flush();
    if(!out)
    {
        FL_ERROR("DIAGNOSTICS", "write_failed", "file=" << name << " action=disable");
        out.close();
    }
}
}
#endif