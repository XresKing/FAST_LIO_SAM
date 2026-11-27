#include "laserMapping.hpp"

#include <exception>

int main(int argc, char** argv)
{
    ros::init(argc, argv, "laserMapping", ros::init_options::NoSigintHandler);
    ros::NodeHandle nh;
    try
    {
        // IKD-Tree owns a large fixed rebuild queue; keep the mapper off the stack.
        auto mapper = std::make_unique<LaserMapper>(nh);
        std::signal(SIGINT, LaserMapper::sigHandle);
        std::signal(SIGTERM, LaserMapper::sigHandle);
        mapper -> run();
    }
    catch(const std::exception& error)
    {
        ROS_FATAL_STREAM("LaserMapper failed: " << error.what());
        return 1;
    }
    return 0;
}