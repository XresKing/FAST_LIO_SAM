#pragma once

#include <cmath>

namespace map_protection
{
enum class Mode { Off, Audit, Enforce };
enum class State { Healthy, Degraded, Isolated, RecoveryCandidate };
enum class Evidence { Supported, LowSupport, Unusable, InvalidPoseOrTime };

constexpr bool holdsMap(State state)
{
    return state == State::Isolated || state == State::RecoveryCandidate;
}

class WriteGate
{
public:
    static constexpr int low_match_count = 10;
    static constexpr int isolation_streak = 3;
    static constexpr double max_evidence_gap_s = 0.5;
    static constexpr int candidate_match_count = 30;
    static constexpr double candidate_match_ratio = 0.30;
    static constexpr int candidate_streak = 5;

    void observe(double stamp, int matched, int points, bool finite_pose)
    {
        if(!finite_pose || !std::isfinite(stamp) || (has_stamp_ && stamp <= stamp_))
        {
            state_ = State::Isolated;
            evidence_ = Evidence::InvalidPoseOrTime;
            weak_ = strong_ = 0;
            return;
        }
        if(has_stamp_ && stamp - stamp_ > max_evidence_gap_s) weak_ = strong_ = 0;
        stamp_ = stamp;
        has_stamp_ = true;
        const bool usable = points >= 5 && matched >= 0 && matched <= points;
        evidence_ = !usable ? Evidence::Unusable :
            (matched <= low_match_count ? Evidence::LowSupport : Evidence::Supported);
        if(holdsMap(state_))
        {
            const bool strong = usable && matched >= candidate_match_count &&
                static_cast<double>(matched) / points >= candidate_match_ratio;
            if(!strong) strong_ = 0;
            else if(strong_ < candidate_streak) ++strong_;
            // Self-matching against this tree cannot validate re-entry.
            state_ = strong_ >= candidate_streak ? State::RecoveryCandidate : State::Isolated;
            return;
        }
        if(evidence_ == Evidence::Supported)
        {
            weak_ = 0;
            state_ = State::Healthy;
        }
        else
            state_ = ++weak_ >= isolation_streak ? State::Isolated : State::Degraded;
    }

    State state() const { return state_; }
    Evidence evidence() const { return evidence_; }
    bool blocks(Mode mode) const { return mode == Mode::Enforce && holdsMap(state_); }

    bool tryResume(Mode mode, bool enabled, bool independent_pose_agrees)
    {
        if(mode != Mode::Enforce || !enabled || !independent_pose_agrees ||
           state_ != State::RecoveryCandidate)
            return false;
        state_ = State::Healthy;
        weak_ = strong_ = 0;
        return true;
    }

private:
    State state_ = State::Healthy;
    Evidence evidence_ = Evidence::Supported;
    bool has_stamp_ = false;
    double stamp_ = 0.0;
    int weak_ = 0;
    int strong_ = 0;
};

inline bool canCommitMapAndKeyframe(bool ieskf_committed, bool map_write_blocked, bool nis_quarantine_active)
{
    return ieskf_committed && !map_write_blocked && !nis_quarantine_active;
}
} // namespace map_protection