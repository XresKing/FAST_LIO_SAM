#include "pgo_map_io.hpp"
#include <gtest/gtest.h>
#include <cstdlib>
#include <fstream>
#include <limits>

namespace
{
class PgoMapIoTest : public testing::Test
{
protected:
    void SetUp() override
    {
        char pattern[] = "/tmp/fastlio_pgo_map_io_XXXXXX";
        const char* directory = mkdtemp(pattern);
        ASSERT_NE(directory, nullptr);
        directory_ = directory;
    }

    void TearDown() override
    {
        if(!directory_.empty()) std::filesystem::remove_all(directory_);
    }

    PgoSnapshot snapshot() const
    {
        PgoSnapshot result;
        KeyFrameData frame;
        frame.cloud_lidar.reset(new pcl::PointCloud<PointType>());
        PointType point{};
        point.x = 1.0f;
        point.intensity = 42.0f;
        frame.cloud_lidar -> push_back(point);
        frame.odom_pose_lidar.translation() = Eigen::Vector3d(100.0, 200.0, 300.0);
        result.keyframes.push_back(frame);
        Eigen::Isometry3d optimized = Eigen::Isometry3d::Identity();
        optimized.linear() = Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        optimized.translation() = Eigen::Vector3d(2.0, 3.0, 4.0);
        result.optimized_poses.push_back(optimized);
        return result;
    }

    std::filesystem::path directory_;
};

TEST_F(PgoMapIoTest, BinaryPcdUsesOptimizedPoseAndCreatesParentDirectories)
{
    auto graph = snapshot();
    // A null-cloud IMU-only node must not prevent saving usable nodes.
    graph.keyframes.emplace_back();
    graph.optimized_poses.push_back(Eigen::Isometry3d::Identity());
    const auto path = directory_ / "nested" / "pgo_map.pcd";
    ASSERT_EQ(pgo::saveGlobalMapPcd(graph, 0.0, path.string()), 1u);
    pcl::PointCloud<PointType> loaded;
    ASSERT_EQ(pcl::io::loadPCDFile(path.string(), loaded), 0);
    ASSERT_EQ(loaded.size(), 1u);
    EXPECT_NEAR(loaded[0].x, 2.0, 1e-6);
    EXPECT_NEAR(loaded[0].y, 4.0, 1e-6);
    EXPECT_NEAR(loaded[0].z, 4.0, 1e-6);
    EXPECT_FLOAT_EQ(loaded[0].intensity, 42.0f);
    std::ifstream input(path, std::ios::binary);
    std::string line;
    while(std::getline(input, line) && line.rfind("DATA ", 0) != 0) {}
    EXPECT_EQ(line, "DATA binary");
}

TEST_F(PgoMapIoTest, SharedMapBuilderFiltersNonfinitePointsAndDownsamples)
{
    auto graph = snapshot();
    graph.keyframes[0].cloud_lidar -> push_back(graph.keyframes[0].cloud_lidar -> front());
    PointType invalid{};
    invalid.x = std::numeric_limits<float>::quiet_NaN();
    graph.keyframes[0].cloud_lidar -> push_back(invalid);
    EXPECT_EQ(pgo::buildGlobalMap(graph, 0.0) -> size(), 2u);
    const auto cloud = pgo::buildGlobalMap(graph, 0.1);
    ASSERT_EQ(cloud -> size(), 1u);
    EXPECT_EQ(cloud -> header.frame_id, "map");
    EXPECT_TRUE(cloud -> is_dense);
    EXPECT_EQ(pgo::saveGlobalMapPcd(graph, 0.1, (directory_ / "downsampled.pcd").string()), 1u);
}

TEST_F(PgoMapIoTest, EmptyOrInconsistentGraphDoesNotWriteAFile)
{
    const auto path = directory_ / "absent.pcd";
    EXPECT_THROW(pgo::saveGlobalMapPcd(PgoSnapshot(), 0.1, path.string()), std::runtime_error);
    auto graph = snapshot();
    graph.optimized_poses.clear();
    EXPECT_THROW(pgo::saveGlobalMapPcd(graph, 0.1, path.string()), std::invalid_argument);
    EXPECT_FALSE(std::filesystem::exists(path));
}

TEST_F(PgoMapIoTest, InvalidDestinationAndWriteFailureAreReported)
{
    const auto graph = snapshot();
    EXPECT_THROW(pgo::saveGlobalMapPcd(graph, 0.1, "relative.pcd"), std::invalid_argument);
    EXPECT_THROW(pgo::saveGlobalMapPcd(graph, 0.1, ""), std::invalid_argument);
    const auto blocker = directory_ / "file";
    std::ofstream(blocker).put('x');
    EXPECT_THROW(pgo::saveGlobalMapPcd(graph, 0.1, (blocker / "map.pcd").string()), std::filesystem::filesystem_error);
}

TEST_F(PgoMapIoTest, BuildGlobalMapIncludesArchivedSessionsInActiveMapFrame)
{
    auto graph = snapshot();
    ArchivedSessionSnapshot archived;
    archived.world_from_session = Eigen::Isometry3d::Identity();
    archived.world_from_session.translation() = Eigen::Vector3d(10.0, 0.0, 0.0);
    auto arch_cloud = pcl::make_shared<pcl::PointCloud<PointType>>();
    PointType pt{};
    pt.x = 1.0f;
    arch_cloud->push_back(pt);
    archived.clouds.push_back(arch_cloud);
    archived.poses.push_back(Eigen::Isometry3d::Identity());
    graph.archived_sessions.push_back(archived);

    graph.world_from_session = Eigen::Isometry3d::Identity();
    graph.world_from_session.translation() = Eigen::Vector3d(10.0, 0.0, 0.0);

    const auto cloud = pgo::buildGlobalMap(graph, 0.0);
    ASSERT_EQ(cloud->size(), 2u);
    EXPECT_NEAR(cloud->points[0].x, 1.0, 1e-6);
    EXPECT_NEAR(cloud->points[1].x, 2.0, 1e-6);
}
} // namespace