#include <limits>
#include <gtest/gtest.h>
#include "c2_map_gate.hpp"

using namespace map_protection;

TEST(C2MapGate, SingleLowMatchDoesNotIsolate)
{
    WriteGate gate;
    gate.observe(1.0, 10, 100, true);
    EXPECT_EQ(gate.state(), State::Degraded);
    EXPECT_FALSE(gate.blocks(Mode::Enforce));
    gate.observe(1.1, 11, 100, true);
    EXPECT_EQ(gate.state(), State::Healthy);
}

TEST(C2MapGate, ThirdConsecutiveWeakScanBlocksOnlyInEnforce)
{
    WriteGate gate;
    gate.observe(1.0, 10, 100, true);
    gate.observe(1.1, 0, 4, true);
    EXPECT_EQ(gate.evidence(), Evidence::Unusable);
    EXPECT_FALSE(gate.blocks(Mode::Enforce));
    gate.observe(1.2, 0, 100, true);
    EXPECT_EQ(gate.state(), State::Isolated);
    EXPECT_TRUE(gate.blocks(Mode::Enforce));
    EXPECT_FALSE(gate.blocks(Mode::Audit));
    EXPECT_FALSE(gate.blocks(Mode::Off));
}

TEST(C2MapGate, GapBreaksEvidenceStreak)
{
    WriteGate gate;
    gate.observe(1.0, 1, 50, true);
    gate.observe(1.1, 1, 50, true);
    gate.observe(2.0, 1, 50, true);
    EXPECT_EQ(gate.state(), State::Degraded);
}

TEST(C2MapGate, RecoveryCandidateCannotWriteAndDropsOnMissingSupport)
{
    WriteGate gate;
    gate.observe(1.0, 0, 50, false);
    for(int i = 1; i <= 4; ++i) gate.observe(1.0 + 0.1 * i, 30, 100, true);
    EXPECT_EQ(gate.state(), State::Isolated);
    gate.observe(1.5, 30, 100, true);
    EXPECT_EQ(gate.state(), State::RecoveryCandidate);
    EXPECT_TRUE(gate.blocks(Mode::Enforce));
    gate.observe(1.6, 30, 101, true);
    EXPECT_EQ(gate.state(), State::Isolated);
    gate.observe(1.7, 99, 100, true);
    gate.observe(2.3, 99, 100, true);
    EXPECT_EQ(gate.state(), State::Isolated);
}

TEST(C2MapGate, NonFiniteAndReversedTimeFailClosed)
{
    WriteGate gate;
    gate.observe(1.0, 99, 100, true);
    gate.observe(1.0, 99, 100, true);
    EXPECT_EQ(gate.evidence(), Evidence::InvalidPoseOrTime);
    EXPECT_TRUE(gate.blocks(Mode::Enforce));
    WriteGate invalid;
    invalid.observe(std::numeric_limits<double>::quiet_NaN(), 99, 100, true);
    EXPECT_TRUE(invalid.blocks(Mode::Enforce));
}

TEST(C2MapGate, ReentryNeedsEnforceOptInAndIndependentAgreement)
{
    WriteGate gate;
    EXPECT_FALSE(gate.tryResume(Mode::Enforce, true, true));
    gate.observe(1.0, 0, 50, false);
    EXPECT_FALSE(gate.tryResume(Mode::Enforce, true, true));
    for(int i = 1; i <= 5; ++i) gate.observe(1.0 + 0.1 * i, 40, 100, true);
    ASSERT_EQ(gate.state(), State::RecoveryCandidate);
    EXPECT_FALSE(gate.tryResume(Mode::Audit, true, true));
    EXPECT_FALSE(gate.tryResume(Mode::Enforce, false, true));
    EXPECT_FALSE(gate.tryResume(Mode::Enforce, true, false));
    EXPECT_TRUE(gate.blocks(Mode::Enforce));
    EXPECT_TRUE(gate.tryResume(Mode::Enforce, true, true));
    EXPECT_FALSE(gate.blocks(Mode::Enforce));
    EXPECT_FALSE(gate.tryResume(Mode::Enforce, true, true));
    gate.observe(1.6, 99, 100, false);
    EXPECT_TRUE(gate.blocks(Mode::Enforce));
}

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}