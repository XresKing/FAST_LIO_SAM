# FAST_LIO_SAM (v0.3.0)

Degeneracy-aware LiDAR-Inertial SLAM supervision built on FAST-LIO2 and GTSAM iSAM2, featuring $\mu$-unified relative observability gating across odometry covariance, directional gravity admission, loop Hessian covariance, dynamic keyframes, and subspace NIS inertial takeover/recovery.

## Dependencies

- ROS 1 Noetic (`roscpp`, `pcl_ros`, `tf`, `livox_ros_driver2` underlay)
- Eigen3, PCL >= 1.8, GTSAM >= 4.2, `small_gicp`, OpenMP

## Build

```bash
cd /home/sd-ub/SLAM/fastlio_ws
source /opt/ros/noetic/setup.bash
source ~/SLAM/livox_ws/devel/setup.bash
cb fast_lio -j2 --no-status
source devel/setup.bash
```

## Run

```bash
roslaunch fast_lio mapping_hesai_XT32.launch
# or for GEODE (alpha / gamma):
roslaunch fast_lio mapping_geode.launch platform:=alpha
```

## Configuration Defaults (`PgoConfig` vs YAML)

C++ configuration structs (`PgoConfig`, `CovarianceConfig`, `DynamicKeyframeConfig`, `TakeoverConfig`) keep conservative baseline defaults (`false` / original mode) so programmatic callers and unit tests preserve backward compatibility. Runtime launch YAML files (`config/hesai.yaml`, `config/mid360.yaml`, `config/geode_alpha.yaml`, `config/geode_gamma.yaml`, etc.) explicitly enable the v0.3.0 $\mu$-unified pipeline:

- `enable_mu_coupled_covariance`: full 6x6 coupled odometry covariance envelope along generalized $(\mathbf{A}_{\text{meas}}, \mathbf{A}_{\text{prior}})$ eigenmodes
- `enable_mu_gravity_gating` & `gravity_consensus_frames`: multi-frame quiet consensus gravity lock + directional $\mu_d$ softening/gating
- `enable_mu_loop_covariance`: $\mu_{\text{loop}}$ admission + anisotropic `small_gicp` Hessian covariance + Cauchy robust kernel
- `normalize_by_effective_points` & `use_mu_dynamic_keyframe`: point-density-invariant dynamic keyframe selection + $\mu$-driven anchors
- `takeover_use_mu_subspace` & `takeover_enable_mu_starvation_guard`: $\mu$ weak-subspace NIS + feature-starvation early warning + bounded reset fallback

## Tests

```bash
cb fast_lio -j2 --no-status --catkin-make-args run_tests
catkin_test_results build/fast_lio
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s src/FAST_LIO/test -p 'test_*.py' -v
```
