#ifndef FAST_LIO_C1_KEYFRAME_HPP
#define FAST_LIO_C1_KEYFRAME_HPP

#include "pgo_measurements.hpp"
#include <deque>

namespace pgo
{
struct KeyframeMotion
{
    double distance;
    double angle_deg;
    double interval;
};

struct KeyframeObservation
{
    const GeometrySnapshot& geometry;
    double stamp;
    std::uint64_t frame_id;
    int downsampled_points;
};

class WeakDirectionKeyframes
{
public:
    enum class Reason { Skip, Legacy, Complementary };
    struct Decision
    {
        Reason reason;
        double score = 0.0;
    };

    bool enabled = false;
    Decision decide(bool has_last, const KeyframeMotion& motion, const KeyframeMotion& limits,
                    const KeyframeObservation& observation) const;
    // Call only after the backend has accepted the keyframe into its queue.
    void recordAccepted(const KeyframeObservation& observation);

private:
    std::deque<GeometrySnapshot> window_;
};
} // namespace pgo

#endif // FAST_LIO_C1_KEYFRAME_HPP