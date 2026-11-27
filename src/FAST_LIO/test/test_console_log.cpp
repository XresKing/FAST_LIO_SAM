#include "console_log.hpp"
#include <gtest/gtest.h>
#include <limits>

namespace
{
TEST(ConsoleLog, PlainFormatHasStablePrefixAndSingleLine)
{
    fastlio_log::configure(false, false, true, 1.0);
    const auto message = fastlio_log::format(fastlio_log::Level::Info, "KEYFRAME", "accepted", "kf=42\nframe=318\r\tpoints=200");
    EXPECT_EQ(message, "[FASTLIO][KEYFRAME] event=accepted kf=42 frame=318  points=200");
    EXPECT_EQ(message.find('\033'), std::string::npos);
}

TEST(ConsoleLog, ColorsAreDistinctResetAndSeverityOverridesModule)
{
    fastlio_log::configure(true, true, true, 1.0);
    const auto info = fastlio_log::format(fastlio_log::Level::Info, "KEYFRAME", "accepted", "kf=1");
    EXPECT_EQ(info.substr(0, 5), "\033[36m");
    EXPECT_EQ(info.substr(info.size() - 4), "\033[0m");
    EXPECT_STREQ(fastlio_log::color(fastlio_log::Level::Warning, "KEYFRAME"), "\033[33m");
    EXPECT_STREQ(fastlio_log::color(fastlio_log::Level::Error, "LOOP"), "\033[31m");
    EXPECT_STREQ(fastlio_log::color(fastlio_log::Level::Info, "LOOP"), "\033[35m");
    EXPECT_STREQ(fastlio_log::color(fastlio_log::Level::Info, "GICP"), "\033[34m");
    EXPECT_STREQ(fastlio_log::color(fastlio_log::Level::Info, "SAVE"), "\033[32m");
}

TEST(ConsoleLog, ThrottleSupportsTransitionsAndClockRegression)
{
    fastlio_log::RateGate gate;
    EXPECT_TRUE(gate.ready(10.0, 1.0));
    EXPECT_FALSE(gate.ready(10.5, 1.0));
    EXPECT_TRUE(gate.ready(10.6, 1.0, true));
    EXPECT_FALSE(gate.ready(11.0, 1.0));
    EXPECT_TRUE(gate.ready(11.6, 1.0));
    EXPECT_TRUE(gate.ready(2.0, 1.0));
}

TEST(ConsoleLog, ConfigurationSeparatesFlagsAndRejectsInvalidInterval)
{
    fastlio_log::configure(false, true, false, std::numeric_limits<double>::quiet_NaN());
    EXPECT_FALSE(fastlio_log::color_enabled.load());
    EXPECT_TRUE(fastlio_log::verbose_enabled.load());
    EXPECT_FALSE(fastlio_log::keyframe_enabled.load());
    EXPECT_DOUBLE_EQ(fastlio_log::status_interval.load(), 1.0);
    fastlio_log::configure(true, false, true, 2.0);
    EXPECT_DOUBLE_EQ(fastlio_log::status_interval.load(), 2.0);
}
} // namespace