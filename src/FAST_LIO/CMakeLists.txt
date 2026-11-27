cmake_minimum_required(VERSION 2.8.3)
project(fast_lio)

SET(CMAKE_BUILD_TYPE "Debug")

ADD_COMPILE_OPTIONS(-std=c++17 )
ADD_COMPILE_OPTIONS(-std=c++17 )
set( CMAKE_CXX_FLAGS "-std=c++17 -O3" )

add_definitions(-DROOT_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/\")

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fexceptions" )
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17 -pthread -std=c++0x -std=c++17 -fexceptions")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread -fexceptions -O3")

message("Current CPU archtecture: ${CMAKE_SYSTEM_PROCESSOR}")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86)|(X86)|(amd64)|(AMD64)" )
  include(ProcessorCount)
  ProcessorCount(N)
  message("Processer number:  ${N}")
  if(N GREATER 4)
    add_definitions(-DMP_EN)
    add_definitions(-DMP_PROC_NUM=3)
    message("core for MP: 3")
  elseif(N GREATER 3)
    add_definitions(-DMP_EN)
    add_definitions(-DMP_PROC_NUM=2)
    message("core for MP: 2")
  else()
    add_definitions(-DMP_PROC_NUM=1)
  endif()
else()
  add_definitions(-DMP_PROC_NUM=1)
endif()

find_package(OpenMP QUIET)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}   ${OpenMP_C_FLAGS}")

find_package(PythonLibs REQUIRED)
find_path(MATPLOTLIB_CPP_INCLUDE_DIRS "matplotlibcpp.h")

find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  nav_msgs
  sensor_msgs
  roscpp
  rospy
  std_msgs
  pcl_ros
  tf
  livox_ros_driver2
  message_generation
  eigen_conversions
)

find_package(Eigen3 REQUIRED)
find_package(PCL 1.8 REQUIRED)
find_package(GTSAM REQUIRED)
find_package(small_gicp REQUIRED)

message(Eigen: ${EIGEN3_INCLUDE_DIR})

include_directories(
	${catkin_INCLUDE_DIRS} 
  ${EIGEN3_INCLUDE_DIR}
  ${PCL_INCLUDE_DIRS}
  ${PYTHON_INCLUDE_DIRS}
  ${GTSAM_INCLUDE_DIR}
  include
  src)

add_message_files(
  FILES
  Pose6D.msg
)

generate_messages(
 DEPENDENCIES
 geometry_msgs
)

catkin_package(
  CATKIN_DEPENDS geometry_msgs nav_msgs roscpp rospy std_msgs message_runtime
  DEPENDS EIGEN3 PCL
  INCLUDE_DIRS
)

add_executable(fastlio_mapping src/laserMapping_node.cpp src/laserMapping.cpp include/ikd-Tree/ikd_Tree.cpp src/preprocess.cpp
 src/degenerate_aware_module.cpp
 src/pose_graph.cpp)
add_dependencies(fastlio_mapping ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(fastlio_mapping ${catkin_LIBRARIES} ${PCL_LIBRARIES} ${PYTHON_LIBRARIES} gtsam small_gicp::small_gicp)
target_include_directories(fastlio_mapping PRIVATE ${PYTHON_INCLUDE_DIRS})

# Offline diagnostic executable: no mapper/backend, ROS node, or point clouds.
add_executable(offline_pgo_replay tools/offline_pgo/replay.cpp)
target_link_libraries(offline_pgo_replay gtsam)
add_executable(offline_pgo_modes tools/offline_pgo/weak_modes.cpp)
target_link_libraries(offline_pgo_modes gtsam)

if(CATKIN_ENABLE_TESTING)
  catkin_add_gtest(test_offline_spectrum test/test_offline_spectrum.cpp)
  if(TARGET test_offline_spectrum)
    target_include_directories(test_offline_spectrum PRIVATE tools/offline_pgo)
    if(TARGET gtest_main)
      target_link_libraries(test_offline_spectrum gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_offline_spectrum GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_pgo_measurements test/test_pgo_measurements.cpp src/pose_graph.cpp src/degenerate_aware_module.cpp)
  if(TARGET test_pgo_measurements)
    add_dependencies(test_pgo_measurements ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_pgo_measurements ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
    if(TARGET gtest_main)
      target_link_libraries(test_pgo_measurements gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_pgo_measurements GTest::Main)
    endif()
  endif()
endif()
