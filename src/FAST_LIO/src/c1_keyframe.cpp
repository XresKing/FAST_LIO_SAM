#include "c1_keyframe.hpp"

namespace pgo
{
namespace
{
constexpr double kMinInterval = 0.3; // s, additional keyframes only
constexpr double kMinMotionFraction = 0.25;
constexpr int kMinMatches = 20;
constexpr double kMinMatchRatio = 0.30;
constexpr double kMaxAge = 5.0; // s
constexpr std::size_t kMaxSamples = 8;
constexpr std::size_t kMinSamples = 2;
constexpr double kWeakFraction = 0.10;
constexpr double kMinGain = 0.10;

bool usable(const KeyframeObservation& observation)
{
    const auto& g = observation.geometry;
    if(!g.valid || observation.frame_id == 0 || g.frame_id != observation.frame_id ||
       !std::isfinite(observation.stamp) || g.stamp != observation.stamp ||
       g.effective_points < kMinMatches || observation.downsampled_points < g.effective_points ||
       g.effective_points < kMinMatchRatio * observation.downsampled_points ||
       !std::isfinite(g.L_char) || g.L_char < 1.0 ||
       !g.world_T_imu.translation().allFinite() || !isRotation(g.world_T_imu.linear()) ||
       !g.information_imu.allFinite() || !g.information_imu.isApprox(g.information_imu.transpose(), 1e-9))
        return false;

    const Eigen::SelfAdjointEigenSolver<Matrix6> spectrum(g.information_imu, Eigen::EigenvaluesOnly);
    return spectrum.info() == Eigen::Success && spectrum.eigenvalues().allFinite() &&
           spectrum.eigenvalues()(5) > 0.0 &&
           spectrum.eigenvalues()(0) >= -1e-9 * spectrum.eigenvalues()(5);
}

Matrix6 informationAtAnchor(const GeometrySnapshot& sample, const GeometrySnapshot& anchor)
{
    // Map [dp_A, L_A*dtheta_A] at the anchor IMU origin to the sample's
    // [dp_I, dtheta_I] at its own linearization origin. Both represent the
    // same infinitesimal world rigid motion; dp at a new origin includes omega x lever.
    const Eigen::Matrix3d R_ia = sample.world_T_imu.linear().transpose() * anchor.world_T_imu.linear();
    const Eigen::Vector3d lever_a = anchor.world_T_imu.linear().transpose() *
        (sample.world_T_imu.translation() - anchor.world_T_imu.translation());
    Matrix6 J = Matrix6::Zero();
    J.topLeftCorner<3, 3>() = R_ia;
    J.topRightCorner<3, 3>() = -R_ia * skew(lever_a) / anchor.L_char;
    J.bottomRightCorner<3, 3>() = R_ia / anchor.L_char;
    // Per-match curvature; averaging does not treat shared scans/map as independent measurements.
    return J.transpose() * (sample.information_imu / sample.effective_points) * J;
}

Matrix6 symmetric(const Matrix6& matrix)
{
    return 0.5 * matrix + 0.5 * matrix.transpose();
}
} // namespace

WeakDirectionKeyframes::Decision WeakDirectionKeyframes::decide(
    bool has_last, const KeyframeMotion& motion, const KeyframeMotion& limits,
    const KeyframeObservation& observation) const
{
    // Preserve the original strict comparisons, including their equality boundaries.
    if(!has_last || !(motion.distance < limits.distance && motion.angle_deg < limits.angle_deg &&
                      motion.interval < limits.interval))
        return {Reason::Legacy};

    if(!enabled || window_.size() < kMinSamples || motion.interval < kMinInterval ||
       motion.distance < 0.0 || motion.angle_deg < 0.0 ||
       (motion.distance < kMinMotionFraction * limits.distance &&
        motion.angle_deg < kMinMotionFraction * limits.angle_deg) || !usable(observation))
        return {Reason::Skip};

    const auto& anchor = window_.back();
    if(observation.stamp <= anchor.stamp || observation.frame_id <= anchor.frame_id)
        return {Reason::Skip};

    Matrix6 sum = Matrix6::Zero();
    std::size_t count = 0;
    for(const auto& sample : window_)
    {
        if(observation.stamp - sample.stamp > kMaxAge)
            continue;
        sum += informationAtAnchor(sample, anchor);
        ++count;
    }
    if(count < kMinSamples || !sum.allFinite())
        return {Reason::Skip};

    const Matrix6 average = symmetric(sum / count);
    const Eigen::SelfAdjointEigenSolver<Matrix6> spectrum(average);
    if(spectrum.info() != Eigen::Success || !spectrum.eigenvalues().allFinite() ||
       spectrum.eigenvalues()(5) <= 0.0)
        return {Reason::Skip};

    const double peak = spectrum.eigenvalues()(5);
    Matrix6 weak = spectrum.eigenvectors();
    if(spectrum.eigenvalues()(0) > kWeakFraction * peak)
        return {Reason::Skip};
    for(int i = 0; i < 6; ++i)
        if(spectrum.eigenvalues()(i) > kWeakFraction * peak)
            weak.col(i).setZero();

    // Largest positive gain over the window on any weak mode, relative to its
    // strongest mode. This is only a frontend prefilter, not registration evidence.
    const Matrix6 candidate = informationAtAnchor(observation.geometry, anchor);
    const Matrix6 gain = symmetric(weak.transpose() * (candidate - average) * weak / peak);
    if(!gain.allFinite())
        return {Reason::Skip};
    const Eigen::SelfAdjointEigenSolver<Matrix6> gain_spectrum(gain, Eigen::EigenvaluesOnly);
    if(gain_spectrum.info() != Eigen::Success || !gain_spectrum.eigenvalues().allFinite())
        return {Reason::Skip};
    const double score = std::max(0.0, gain_spectrum.eigenvalues()(5));
    return {score >= kMinGain ? Reason::Complementary : Reason::Skip, score};
}

void WeakDirectionKeyframes::recordAccepted(const KeyframeObservation& observation)
{
    if(!enabled || !std::isfinite(observation.stamp))
        return;
    if(!window_.empty() && (observation.stamp < window_.back().stamp ||
                           observation.frame_id < window_.back().frame_id))
        window_.clear();
    while(!window_.empty() && observation.stamp - window_.front().stamp > kMaxAge)
        window_.pop_front();
    if(!usable(observation) || (!window_.empty() && (observation.stamp == window_.back().stamp ||
                                                     observation.frame_id == window_.back().frame_id)))
        return;
    window_.push_back(observation.geometry);
    if(window_.size() > kMaxSamples)
        window_.pop_front();
}
} // namespace pgo