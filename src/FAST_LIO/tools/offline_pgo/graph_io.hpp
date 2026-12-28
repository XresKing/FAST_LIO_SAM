#ifndef FAST_LIO_OFFLINE_GRAPH_IO_HPP
#define FAST_LIO_OFFLINE_GRAPH_IO_HPP
// Shared offline CSV/graph helpers. Never linked into the online mapper.
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/AttitudeFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <Eigen/Cholesky>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace offline_pgo
{
using Row = std::map<std::string, std::string>;
using Rows = std::vector<Row>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;
constexpr double rad2deg = 180.0 / 3.14159265358979323846;

inline std::vector<std::string> split(const std::string& line)
{
    std::vector<std::string> cells;
    std::istringstream in(line);
    std::string cell;
    while(std::getline(in, cell, ',')) cells.push_back(cell);
    if(!line.empty() && line.back() == ',') cells.emplace_back();
    return cells;
}

// Diagnostic CSV schema has unquoted cells. Fail instead of skipping bad rows.
inline Rows csv(const std::filesystem::path& file)
{
    std::ifstream in(file);
    if(!in) throw std::runtime_error("Cannot read " + file.string());
    std::string line;
    if(!std::getline(in, line)) throw std::runtime_error("Empty CSV: " + file.string());
    if(!line.empty() && line.back() == '\r') line.pop_back();
    auto header = split(line);
    if(std::set<std::string>(header.begin(), header.end()).size() != header.size())
        throw std::runtime_error("Duplicate CSV columns: " + file.string());
    Rows rows;
    std::size_t number = 1;
    while(std::getline(in, line))
    {
        ++number;
        if(!line.empty() && line.back() == '\r') line.pop_back();
        auto cells = split(line);
        if(cells.size() != header.size())
            throw std::runtime_error("CSV width: " + file.string() + ":" + std::to_string(number));
        Row row;
        for(std::size_t i = 0; i < cells.size(); ++i) row.emplace(header[i], cells[i]);
        rows.push_back(std::move(row));
    }
    if(!in.eof()) throw std::runtime_error("Read failure: " + file.string());
    return rows;
}

inline double num(const Row& row, const std::string& key)
{
    std::size_t end = 0;
    const std::string& text = row.at(key);
    double value = std::stod(text, &end);
    if(end != text.size() || !std::isfinite(value))
        throw std::runtime_error("Invalid numeric field: " + key);
    return value;
}

inline std::size_t id(const Row& row, const std::string& key)
{
    double value = num(row, key);
    if(value < 0 || value > 1e12 || value != std::floor(value))
        throw std::runtime_error("Invalid integer: " + key);
    return static_cast<std::size_t>(value);
}

inline gtsam::Key symbol(std::size_t i) { return gtsam::Symbol('x', i); }

inline gtsam::Vector3 vector3(const Row& row, const std::string& prefix)
{
    return gtsam::Vector3(num(row, prefix + "x"), num(row, prefix + "y"), num(row, prefix + "z"));
}

inline gtsam::Pose3 pose(const Row& row, const std::string& prefix)
{
    Eigen::Quaterniond q(num(row, prefix + "qw"), num(row, prefix + "qx"),
                         num(row, prefix + "qy"), num(row, prefix + "qz"));
    if(std::abs(q.norm() - 1.0) > 1e-6) throw std::runtime_error("Invalid quaternion: " + prefix);
    q.normalize();
    return gtsam::Pose3(gtsam::Rot3(q.toRotationMatrix()), vector3(row, prefix));
}

inline gtsam::SharedNoiseModel noise(const Row& row)
{
    Matrix6 covariance;
    for(int r = 0; r < 6; ++r)
        for(int c = 0; c < 6; ++c)
            covariance(r, c) = num(row, "cov_" + std::to_string(r) + std::to_string(c));
    if(!covariance.isApprox(covariance.transpose(), 1e-10) ||
       Eigen::LLT<Matrix6>(covariance).info() != Eigen::Success)
        throw std::runtime_error("Covariance is not symmetric positive definite");
    // Online prior/loop use Diagonal::Sigmas, odom uses Gaussian::Covariance.
    if(row.at("type") != "odom")
    {
        Matrix6 off_diagonal = covariance;
        off_diagonal.diagonal().setZero();
        if(off_diagonal.cwiseAbs().maxCoeff() != 0.0)
            throw std::runtime_error("Expected diagonal prior/loop noise");
        return gtsam::noiseModel::Diagonal::Sigmas(covariance.diagonal().cwiseSqrt());
    }
    return gtsam::noiseModel::Gaussian::Covariance(covariance);
}

inline gtsam::NonlinearFactor::shared_ptr poseFactor(const Row& row)
{
    const auto measurement = pose(row, "measurement_");
    const auto model = noise(row);
    if(row.at("type") == "prior")
        return boost::make_shared<gtsam::PriorFactor<gtsam::Pose3>>(
            symbol(id(row, "to_id")), measurement, model);
    if(row.at("type") != "odom" && row.at("type") != "loop")
        throw std::runtime_error("Unknown pose factor type");
    return boost::make_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
        symbol(id(row, "from_id")), symbol(id(row, "to_id")), measurement, model);
}

inline gtsam::NonlinearFactor::shared_ptr gravityFactor(const Row& row, double sigma_deg)
{
    const auto measured = vector3(row, "measured_down_");
    const auto reference = vector3(row, "reference_map_");
    if(std::abs(measured.norm() - 1) > 1e-6 || std::abs(reference.norm() - 1) > 1e-6)
        throw std::runtime_error("Invalid Unit3 direction");
    const double sigma = sigma_deg < 0 ? num(row, "sigma_rad") : sigma_deg / rad2deg;
    if(sigma <= 0) throw std::runtime_error("Invalid gravity sigma");
    return boost::make_shared<gtsam::Pose3AttitudeFactor>(symbol(id(row, "id")),
        gtsam::Unit3(reference), gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector2::Constant(sigma)),
        gtsam::Unit3(measured));
}

inline std::ofstream output(const std::filesystem::path& file)
{
    std::ofstream out(file);
    if(!out) throw std::runtime_error("Cannot write " + file.string());
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17);
    return out;
}

inline void savePoses(const std::filesystem::path& file, const Rows& frames, const gtsam::Values& values)
{
    auto out = output(file);
    out << "id,frame_id,t,map_lidar_x,map_lidar_y,map_lidar_z,map_lidar_qx,map_lidar_qy,map_lidar_qz,map_lidar_qw\n";
    for(const auto& row : frames)
    {
        const auto& p = values.at<gtsam::Pose3>(symbol(id(row, "id")));
        const auto q = p.rotation().toQuaternion();
        const auto t = p.translation();
        out << id(row, "id") << ',' << row.at("frame_id") << ',' << row.at("t") << ','
            << t.x() << ',' << t.y() << ',' << t.z() << ',' << q.x() << ',' << q.y()
            << ',' << q.z() << ',' << q.w() << '\n';
    }
}

inline void saveCosts(const std::filesystem::path& file, const gtsam::NonlinearFactorGraph& graph,
               const std::vector<std::string>& types, const gtsam::Values& values)
{
    auto out = output(file);
    out << "factor_index,type,from_id,to_id,whitened_squared_norm\n";
    for(std::size_t i = 0; i < graph.size(); ++i)
        out << i << ',' << types.at(i) << ',' << gtsam::Symbol(graph[i]->keys().front()).index()
            << ',' << gtsam::Symbol(graph[i]->keys().back()).index() << ','
            << 2 * graph[i]->error(values) << '\n';
}

}
#endif
