cmake_minimum_required(VERSION 2.8.3)
project(fast_lio)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

add_definitions(-DROOT_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/\")

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fexceptions")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread -fexceptions -O2")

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

add_executable(fastlio_mapping src/laserMapping_node.cpp src/laserMapping.cpp src/ikdtree_map_backend.cpp src/voxel_plane_map.cpp include/ikd-Tree/ikd_Tree.cpp src/preprocess.cpp
 src/degenerate_aware_module.cpp
 src/c1_keyframe.cpp
 src/dynamic_keyframe.cpp
 src/inertial_takeover.cpp
 src/structural_information.cpp
 src/plane_covariance.cpp
 src/relative_plane_factor.cpp
 src/plane_registration.cpp
 src/structural_priors.cpp
 src/pose_graph.cpp)
add_dependencies(fastlio_mapping ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(fastlio_mapping ${catkin_LIBRARIES} ${PCL_LIBRARIES} ${PYTHON_LIBRARIES} gtsam small_gicp::small_gicp)
target_include_directories(fastlio_mapping PRIVATE ${PYTHON_INCLUDE_DIRS})

if(CATKIN_ENABLE_TESTING)
  catkin_add_gtest(test_subspace_projection test/test_subspace_projection.cpp)
  if(TARGET test_subspace_projection)
    target_link_libraries(test_subspace_projection ${catkin_LIBRARIES})
  endif()
  catkin_add_gtest(test_dynamic_keyframe test/test_dynamic_keyframe.cpp src/dynamic_keyframe.cpp src/inertial_takeover.cpp src/structural_information.cpp src/plane_covariance.cpp src/relative_plane_factor.cpp src/plane_registration.cpp src/structural_priors.cpp src/pose_graph.cpp src/degenerate_aware_module.cpp)
  if(TARGET test_dynamic_keyframe)
    add_dependencies(test_dynamic_keyframe ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_dynamic_keyframe ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
  endif()
  catkin_add_gtest(test_pgo_measurements test/test_pgo_measurements.cpp src/structural_information.cpp src/plane_covariance.cpp src/relative_plane_factor.cpp src/plane_registration.cpp src/structural_priors.cpp src/pose_graph.cpp src/inertial_takeover.cpp src/dynamic_keyframe.cpp src/degenerate_aware_module.cpp)
  if(TARGET test_pgo_measurements)
    add_dependencies(test_pgo_measurements ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_pgo_measurements ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
    if(TARGET gtest_main)
      target_link_libraries(test_pgo_measurements gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_pgo_measurements GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_voxel_plane_map test/test_voxel_plane_map.cpp src/voxel_plane_map.cpp)
  if(TARGET test_voxel_plane_map)
    add_dependencies(test_voxel_plane_map ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_voxel_plane_map ${catkin_LIBRARIES} ${PCL_LIBRARIES})
    if(TARGET gtest_main)
      target_link_libraries(test_voxel_plane_map gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_voxel_plane_map GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_tro_structural test/test_tro_structural.cpp src/structural_information.cpp src/plane_covariance.cpp src/relative_plane_factor.cpp src/plane_registration.cpp src/structural_priors.cpp)
  if(TARGET test_tro_structural)
    add_dependencies(test_tro_structural ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_tro_structural ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam)
    if(TARGET gtest_main)
      target_link_libraries(test_tro_structural gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_tro_structural GTest::Main)
    endif()
  endif()
endif()
