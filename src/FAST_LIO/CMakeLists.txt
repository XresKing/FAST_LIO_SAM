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

add_library(fast_lio_structural_core STATIC
  src/plane_covariance.cpp
  src/relative_plane_factor.cpp
  src/plane_registration.cpp
  src/structural_priors.cpp
)
add_dependencies(fast_lio_structural_core ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(fast_lio_structural_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam)

add_library(fast_lio_pgo_core STATIC
  src/degenerate_aware_module.cpp
  src/dynamic_keyframe.cpp
  src/inertial_takeover.cpp
  src/relative_odom_propagator.cpp
  src/spatial_corr_info.cpp
  src/pose_graph.cpp
)
add_dependencies(fast_lio_pgo_core ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(fast_lio_pgo_core fast_lio_structural_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)

add_executable(fastlio_mapping
  src/laserMapping_node.cpp
  src/laserMapping.cpp
  src/ikdtree_map_backend.cpp
  src/voxel_plane_map.cpp
  include/ikd-Tree/ikd_Tree.cpp
  src/preprocess.cpp
  src/c1_keyframe.cpp
)
add_dependencies(fastlio_mapping ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(fastlio_mapping fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)

# Offline diagnostic executables: no mapper/backend, ROS node, or point clouds.
add_executable(offline_pgo_replay tools/offline_pgo/replay.cpp)
target_link_libraries(offline_pgo_replay gtsam)
add_executable(offline_pgo_modes tools/offline_pgo/weak_modes.cpp)
target_link_libraries(offline_pgo_modes gtsam)
add_executable(offline_recovery_candidate tools/offline_pgo/recovery_candidate.cpp)
target_link_libraries(offline_recovery_candidate pcl_io small_gicp::small_gicp)

if(CATKIN_ENABLE_TESTING)
  catkin_add_gtest(test_console_log test/test_console_log.cpp)
  if(TARGET test_console_log)
    target_link_libraries(test_console_log ${catkin_LIBRARIES})
    if(TARGET gtest_main)
      target_link_libraries(test_console_log gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_console_log GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_pgo_map_io test/test_pgo_map_io.cpp)
  if(TARGET test_pgo_map_io)
    add_dependencies(test_pgo_map_io ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_pgo_map_io ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam)
    if(TARGET gtest_main)
      target_link_libraries(test_pgo_map_io gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_pgo_map_io GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_subspace_projection test/test_subspace_projection.cpp)
  if(TARGET test_subspace_projection)
    target_link_libraries(test_subspace_projection ${catkin_LIBRARIES})
  endif()
  catkin_add_gtest(test_dynamic_keyframe test/test_dynamic_keyframe.cpp)
  if(TARGET test_dynamic_keyframe)
    add_dependencies(test_dynamic_keyframe ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_dynamic_keyframe fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
  endif()
  catkin_add_gtest(test_inertial_takeover test/test_inertial_takeover.cpp)
  if(TARGET test_inertial_takeover)
    add_dependencies(test_inertial_takeover ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_inertial_takeover fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
  endif()
  catkin_add_gtest(test_recovery_hot_reset test/test_recovery_hot_reset.cpp include/ikd-Tree/ikd_Tree.cpp)
  if(TARGET test_recovery_hot_reset)
    add_dependencies(test_recovery_hot_reset ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_recovery_hot_reset fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
  endif()
  catkin_add_gtest(test_c1_keyframe test/test_c1_keyframe.cpp src/c1_keyframe.cpp)
  catkin_add_gtest(test_c2_map_gate test/test_c2_map_gate.cpp)
  catkin_add_gtest(test_offline_recovery_factor test/test_offline_recovery_factor.cpp)
  if(TARGET test_offline_recovery_factor)
    target_include_directories(test_offline_recovery_factor PRIVATE tools/offline_pgo)
    target_link_libraries(test_offline_recovery_factor gtsam)
  endif()
  catkin_add_gtest(test_offline_spectrum test/test_offline_spectrum.cpp)
  if(TARGET test_offline_spectrum)
    target_include_directories(test_offline_spectrum PRIVATE tools/offline_pgo)
    if(TARGET gtest_main)
      target_link_libraries(test_offline_spectrum gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_offline_spectrum GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_pgo_measurements test/test_pgo_measurements.cpp)
  if(TARGET test_pgo_measurements)
    add_dependencies(test_pgo_measurements ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_pgo_measurements fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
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
  catkin_add_gtest(test_tro_structural test/test_tro_structural.cpp src/structural_information.cpp)
  if(TARGET test_tro_structural)
    add_dependencies(test_tro_structural ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_tro_structural fast_lio_structural_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam)
    if(TARGET gtest_main)
      target_link_libraries(test_tro_structural gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_tro_structural GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_p0_stop_bleeding test/test_p0_stop_bleeding.cpp src/preprocess.cpp)
  if(TARGET test_p0_stop_bleeding)
    add_dependencies(test_p0_stop_bleeding ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_p0_stop_bleeding fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
    if(TARGET gtest_main)
      target_link_libraries(test_p0_stop_bleeding gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_p0_stop_bleeding GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_p1_supervision_and_bridges test/test_p1_supervision_and_bridges.cpp)
  if(TARGET test_p1_supervision_and_bridges)
    add_dependencies(test_p1_supervision_and_bridges ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_p1_supervision_and_bridges fast_lio_pgo_core fast_lio_structural_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
    if(TARGET gtest_main)
      target_link_libraries(test_p1_supervision_and_bridges gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_p1_supervision_and_bridges GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_p1_gravity_models test/test_p1_gravity_models.cpp)
  if(TARGET test_p1_gravity_models)
    add_dependencies(test_p1_gravity_models ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_p1_gravity_models fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
    if(TARGET gtest_main)
      target_link_libraries(test_p1_gravity_models gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_p1_gravity_models GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_p1_covariance_and_loops test/test_p1_covariance_and_loops.cpp)
  if(TARGET test_p1_covariance_and_loops)
    add_dependencies(test_p1_covariance_and_loops ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_p1_covariance_and_loops fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
    if(TARGET gtest_main)
      target_link_libraries(test_p1_covariance_and_loops gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_p1_covariance_and_loops GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_p1_consistency_and_determinism test/test_p1_consistency_and_determinism.cpp include/ikd-Tree/ikd_Tree.cpp)
  if(TARGET test_p1_consistency_and_determinism)
    add_dependencies(test_p1_consistency_and_determinism ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_p1_consistency_and_determinism fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
    if(TARGET gtest_main)
      target_link_libraries(test_p1_consistency_and_determinism gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_p1_consistency_and_determinism GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_p2_fidelity_gating test/test_p2_fidelity_gating.cpp)
  if(TARGET test_p2_fidelity_gating)
    add_dependencies(test_p2_fidelity_gating ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_p2_fidelity_gating fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
    if(TARGET gtest_main)
      target_link_libraries(test_p2_fidelity_gating gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_p2_fidelity_gating GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_relative_odom_propagator test/test_relative_odom_propagator.cpp)
  if(TARGET test_relative_odom_propagator)
    add_dependencies(test_relative_odom_propagator ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_relative_odom_propagator fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
    if(TARGET gtest_main)
      target_link_libraries(test_relative_odom_propagator gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_relative_odom_propagator GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_bias_decoupled_gravity test/test_bias_decoupled_gravity.cpp)
  if(TARGET test_bias_decoupled_gravity)
    add_dependencies(test_bias_decoupled_gravity ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_bias_decoupled_gravity fast_lio_structural_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam)
    if(TARGET gtest_main)
      target_link_libraries(test_bias_decoupled_gravity gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_bias_decoupled_gravity GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_m3_long_horizon_plane test/test_m3_long_horizon_plane.cpp)
  if(TARGET test_m3_long_horizon_plane)
    add_dependencies(test_m3_long_horizon_plane ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_m3_long_horizon_plane fast_lio_structural_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam)
    if(TARGET gtest_main)
      target_link_libraries(test_m3_long_horizon_plane gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_m3_long_horizon_plane GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_v0617_loop_perf_and_cov test/test_v0617_loop_perf_and_cov.cpp)
  if(TARGET test_v0617_loop_perf_and_cov)
    add_dependencies(test_v0617_loop_perf_and_cov ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_v0617_loop_perf_and_cov fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
    if(TARGET gtest_main)
      target_link_libraries(test_v0617_loop_perf_and_cov gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_v0617_loop_perf_and_cov GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_v070_correlated_odom_propagation test/test_v070_correlated_odom_propagation.cpp)
  if(TARGET test_v070_correlated_odom_propagation)
    add_dependencies(test_v070_correlated_odom_propagation ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_v070_correlated_odom_propagation fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
    if(TARGET gtest_main)
      target_link_libraries(test_v070_correlated_odom_propagation gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_v070_correlated_odom_propagation GTest::Main)
    endif()
  endif()
  catkin_add_gtest(test_v071_spatial_corr_info test/test_v071_spatial_corr_info.cpp)
  if(TARGET test_v071_spatial_corr_info)
    add_dependencies(test_v071_spatial_corr_info ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
    target_link_libraries(test_v071_spatial_corr_info fast_lio_pgo_core ${catkin_LIBRARIES} ${PCL_LIBRARIES} gtsam small_gicp::small_gicp)
    if(TARGET gtest_main)
      target_link_libraries(test_v071_spatial_corr_info gtest_main)
    elseif(TARGET GTest::Main)
      target_link_libraries(test_v071_spatial_corr_info GTest::Main)
    endif()
  endif()
endif()
