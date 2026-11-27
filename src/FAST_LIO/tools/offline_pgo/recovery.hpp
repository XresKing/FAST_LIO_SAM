#pragma once

#include "graph_io.hpp"

namespace offline_pgo
{
// One measured translation component in the historical LiDAR frame.
class WeakAxisRecoveryFactor : public gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Pose3>
{
public:
    WeakAxisRecoveryFactor(gtsam::Key from, gtsam::Key to, const gtsam::Vector3& axis,
                           double displacement, double sigma)
        : NoiseModelFactor2(gtsam::noiseModel::Isotropic::Sigma(1, sigma), from, to),
          axis_(axis), displacement_(displacement) {}

    gtsam::Vector evaluateError(const gtsam::Pose3& a, const gtsam::Pose3& b,
        boost::optional<gtsam::Matrix&> H1 = boost::none,
        boost::optional<gtsam::Matrix&> H2 = boost::none) const override
    {
        Eigen::Matrix<double, 3, 6> Da;
        Eigen::Matrix3d Db;
        const auto displacement = a.transformTo(b.translation(), Da, Db);
        if(H1) *H1 = axis_.transpose() * Da;
        if(H2)
        {
            H2->resize(1, 6);
            H2->leftCols(3).setZero();
            H2->rightCols(3) = axis_.transpose() * Db * b.rotation().matrix();
        }
        return gtsam::Vector1(axis_.dot(displacement) - displacement_);
    }

private:
    gtsam::Vector3 axis_;
    double displacement_;
};

inline void checkEndpoint(const Row& row, const Rows& frames, const std::string& prefix)
{
    const auto& frame = frames.at(id(row, prefix + "id"));
    if(id(row, prefix + "frame_id") != id(frame, "frame_id") ||
       num(row, prefix + "t") != num(frame, "t"))
        throw std::runtime_error("Recovery input does not match the frozen keyframe identity/stamp");
}

inline gtsam::Vector3 recoveryAxis(const Row& row)
{
    const auto axis = vector3(row, "axis_");
    if(std::abs(axis.norm() - 1.0) > 1e-6) throw std::runtime_error("Recovery axis must be a unit vector");
    return axis;
}

inline gtsam::NonlinearFactorGraph recoveryFactors(const Rows& rows, const Rows& frames)
{
    gtsam::NonlinearFactorGraph factors;
    std::set<std::size_t> seen_queries;
    for(const auto& row : rows)
    {
        const auto from = id(row, "from_id"), to = id(row, "to_id");
        checkEndpoint(row, frames, "from_");
        checkEndpoint(row, frames, "to_");
        const auto sigma = num(row, "sigma_m");
        const auto& digest = row.at("evidence_sha256");
        if(from >= to || num(row, "from_t") >= num(row, "to_t") ||
           !seen_queries.insert(to).second || sigma <= 0 ||
           row.at("label") != "covisible" || row.at("source") != "historical_registration" ||
           row.at("review") != "accepted" || digest.size() != 64 ||
           digest.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error("Invalid or unapproved recovery measurement");
        factors.emplace_shared<WeakAxisRecoveryFactor>(symbol(from), symbol(to), recoveryAxis(row),
                                                        num(row, "displacement_m"), sigma);
    }
    return factors;
}

inline void recoveryMetrics(std::ostream& out, const Rows& reference, const Rows& frames,
                            const gtsam::Values& off, const gtsam::Values& on)
{
    out << "metric,off_m,on_m,reference_status\n";
    const auto pose_at = [](const gtsam::Values& values, const Row& row, const std::string& p) {
        return values.at<gtsam::Pose3>(symbol(id(row, p + "id")));
    };
    for(const std::string metric : {"weak_axis_displacement_error", "exit_position_error"})
    {
        out << metric << ',';
        const Row* selected = nullptr;
        for(const auto& row : reference)
        {
            const auto& name = row.at("metric");
            if(name != "weak_axis_displacement_error" && name != "exit_position_error")
                throw std::runtime_error("Unknown recovery reference metric");
            if(name != metric) continue;
            if(selected) throw std::runtime_error("Duplicate recovery reference metric");
            selected = &row;
        }
        if(!selected)
        {
            out << "N/A,N/A,missing_independent_reference\n";
            continue;
        }
        const auto& row = *selected;
        if(row.at("review") != "independent_verified" || row.at("reference_id").empty())
            throw std::runtime_error("Checkpoint reference must be independently verified");
        checkEndpoint(row, frames, "to_");
        if(metric == "weak_axis_displacement_error")
        {
            checkEndpoint(row, frames, "from_");
            if(id(row, "from_id") >= id(row, "to_id"))
                throw std::runtime_error("Invalid weak-axis checkpoint interval");
            const auto axis = recoveryAxis(row);
            const auto ref = num(row, "displacement_m");
            for(const auto* values : {&off, &on})
                out << std::abs(axis.dot(pose_at(*values, row, "from_").transformTo(
                    pose_at(*values, row, "to_").translation())) - ref) << ',';
        }
        else
        {
            const auto ref = vector3(row, "map_lidar_");
            for(const auto* values : {&off, &on})
                out << (pose_at(*values, row, "to_").translation() - ref).norm() << ',';
        }
        out << "independent_verified\n";
    }
}
} // namespace offline_pgo