# GEODE replay and trajectory evaluation

## Replay

Build and source the workspace, then start one mapper per bag:

```bash
cd /home/sd-ub/SLAM/fastlio_ws
catkin build fast_lio -j2
source devel/setup.bash

roslaunch fast_lio mapping_geode.launch platform:=gamma rviz:=false
# For an Alpha / Velodyne bag use platform:=alpha.
```

In another terminal, play only the selected LiDAR and Xsens IMU streams. Start
slowly until the mapper keeps up, then increase the rate:

```bash
source /home/sd-ub/SLAM/fastlio_ws/devel/setup.bash
rosbag play --clock --pause -r 0.5 \
  /home/sd-ub/SLAM/bags/GEODE/flat_surfaces_smooth.bag \
  --topics /livox/lidar /imu/data
```

Press Space to start playback. For Alpha, replace the bag and topics with
`Offroad1_alpha.bag --topics /velodyne_points /imu/data`. After playback, wait
until processing has caught up, then run `rosnode kill /laserMapping` while the
ROS master is still up. Wait for the mapper process to exit and confirm that its
run directory contains `pgo_final.csv` before stopping roslaunch. With the
current ROS-time loop, Ctrl-C after `/clock` stops can leave the mapper asleep
until roslaunch force-kills it. Each bag needs a fresh mapper process.

Alpha point times in these bags are seconds relative to the cloud header but
mostly negative. `geode_negative_point_time_en` shifts the header by the minimum
point offset and subtracts that same value from every point time. Therefore
`new_header + new_offset == original_header + original_offset`; absolute point
sampling times are preserved while FAST-LIO receives nonnegative offsets.

## Export paired frontend and final PGO paths

Find the run directory printed by the mapper (`FAST_LIO/Log/run_...`):

```bash
python3 /home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/geode/export_trajectories.py \
  /home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/Log/run_<run-id>
```

The exporter writes `fastlio_frontend_lidar.tum` from `keyframes.csv` and
`pgo_final_lidar.tum` from only the last successful batch in `optimized_poses.csv`.
Both are LiDAR-origin poses with the same timestamps and keyframe IDs. The CSV
contains every historical graph state at every batch, so do not concatenate its
batches into one trajectory. `/Odometry` is IMU-origin and must not be directly
compared to the backend LiDAR-origin path.

## Position error against GEODE truth

Extract the official trajectory archive if it is not already extracted:

```bash
unzip -n /home/sd-ub/SLAM/bags/GEODE/traj-20261118T020737Z-1-001.zip \
  -d /home/sd-ub/SLAM/bags/GEODE
```

Example for the flat-surface sequence (verify the GT file origin against the
chosen LiDAR trajectory before interpreting absolute error):

```bash
python3 /home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/geode/evaluate_trajectories.py \
  /home/sd-ub/SLAM/bags/GEODE/traj/Flat_Surfaces/flat_surfaces_smooth.txt \
  /home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/Log/run_<run-id>/geode_trajectories/fastlio_frontend_lidar.tum \
  /home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/Log/run_<run-id>/geode_trajectories/pgo_final_lidar.tum \
  --max-gap 0.1 --align se3
```

This reports position RMSE, median, p95, match coverage, and writes matched
position errors to CSV. SE(3) alignment rotates/translates positions without
scale fitting. `--align none` reports errors in the existing common frame.
Interpolation never crosses a truth sampling gap greater than `--max-gap`.
Bridge/Urban truth is sorted and duplicate timestamps are removed; long gaps
are excluded rather than filled. For Leica tunnel truth, quaternions are all
zero, so only position is evaluated. Never interpret those zeros as valid
orientation truth.

For Offroad/Inland Alpha and Gamma, GEODE specifies the platform-to-reference
conversion scripts `alpha2GT_gnss.py`, `gamma2GT_gnss.py`, and
`gamma2GT_leica.py` in the official repository. The evaluator implements the
official right-multiplied inverse rigid transform options `alpha-gnss`,
`gamma-gnss`, and `gamma-leica`; choose the one matching the sequence/platform:

```bash
python3 /home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/geode/evaluate_trajectories.py \
  /path/to/reference_truth.txt frontend.tum backend.tum \
  --geode-transform alpha-gnss --max-gap 0.1 --align se3
```

The fixed platform transform is applied to both estimates, then one shared
world-frame SE(3) alignment is fitted from the first estimate (frontend) and
reused for the backend. Scale is never optimized. Check the source sensor frame
assumption before using these transforms with LiDAR-origin rather than the
device reference frame. Keep the shared alignment for comparisons in the same
map frame; use a separate rigid fit only when comparing trajectory geometry.

Run focused tool tests with:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 \
  /home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/test/test_geode_trajectory_tools.py -v
```

## Local GEODE and Hilti batch

The manifest in `replay_batch.py` lists the nine local GEODE and two Hilti
bags. The runner loads a per-sequence copy of the platform configuration on a
private ROS master, records the effective parameters, and exports paired poses
after a clean mapper shutdown. It skips existing sequence directories so that
logs are not overwritten. To repeat a failed sequence, retain its old directory
under a different name and rerun with `--only SEQUENCE --rate 0.5` as needed.

Prepare the repaired `bridge02` copy before starting a new batch. Keep the
source untouched; reindexing cannot recover data missing from the download.
The local benchmark uses the extracted GEODE truth directory shown below and
the official Hilti position-checkpoint TXT files beside their bags.

```bash
source /home/sd-ub/SLAM/fastlio_ws/devel/setup.bash
package=/home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO
out="$package/Log/batch_eval_$(date +%Y%m%d_%H%M%S)"
data=/home/sd-ub/SLAM/bags/GEODE
unzip -n "$data/traj-20261118T020737Z-1-001.zip" -d "$data/traj-20261118T020737Z-1-001"
mkdir -p "$out/repair"
cp --reflink=auto "$data/bridge02.bag" "$out/repair/bridge02.bag"
rosbag reindex "$out/repair/bridge02.bag" > "$out/repair/reindex.log" 2>&1
/usr/bin/python3 -B "$package/tools/geode/replay_batch.py" "$out" > "$out/replay.log" 2>&1
/usr/bin/python3 -B "$package/tools/geode/batch_report.py" "$out"
/usr/bin/python3 -B "$package/tools/geode/verify_batch.py" "$out"
```

While replay is active, `batch_report.py --watch` updates the report, metrics
CSV and plots as each run becomes available. The main metrics and plots use a
frontend SE(3) alignment shared with PGO. The batch also reports
`back_independent_rmse_m`: PGO fitted separately on exactly the same matched
positions, with neither scale nor time shift fitted. Compare it to `front_rmse_m`
to assess position geometry after removing a global rigid transform. A completed
batch can be updated by running only `batch_report.py` and `verify_batch.py` on
its existing output directory; no ROS replay is needed. Hilti errors are sampled only at the surveyed
timestamps, after converting each trajectory to the IMU origin. Results and
coverage for the two protocols are reported separately in `REPORT.md`.
`verify_batch.py --in-progress` checks published results without requiring the
remaining sequences to finish; omit the flag for final verification.

## Frontend update diagnostics

Add `--frontend-update-trace` to `replay_batch.py` to enable the opt-in
`degeneracy_aware_feature/frontend_update_trace_en` ROS parameter. This parameter
requires `diagnostics_en` and is off by default. `raw_logs/frontend_update.csv`
has one row per attempted frontend update, keyed by scan end time and frontend
frame ID. Initialization and scans skipped before the update are not logged;
use the time difference between records, not a fixed scan period.

`pred_` is the state after IMU propagation and before the LiDAR update; `post_`
is the state after the update. Both poses are IMU-origin in the odometry frame,
with quaternion components in `xyzw` order. Velocity is in odometry axes in m/s,
and `bg` and `ba` are IMU-frame biases in rad/s and m/s^2. `last_match_points`
is the point count on the last linearization, not the accepted-observation count
over all iterations. Interpret geometry and `mu` only when their validity flags
are set; invalid geometry alone does not imply a zero LiDAR update.

After a flat-surface replay, run the following with `out` set to the new batch
directory and `data` and `package` set as in the batch example above:

```bash
/usr/bin/python3 -B "$package/tools/geode/analyze_frontend_update.py" \
  "$out/flat_surfaces_aggressive/raw_logs/frontend_update.csv" \
  "$data/traj-20261118T020737Z-1-001/traj/Flat_Surfaces/flat_surfaces_aggressive.txt" \
  "$out/flat_surfaces_aggressive/update_attribution.csv" --max-gap 0.12
```

Compare the position increments `pred[i] - post[i-1]`, `post[i] - pred[i]`,
and `post[i] - post[i-1]` with the length of the truth increment. Step lengths
do not need global alignment. They are not vector errors, and for truth that
tracks a different body origin (e.g. Leica), apply the tracked-origin transform
first before interpreting small differences. A large propagated increment
identifies where the current displacement entered the estimator, not why an
earlier posterior velocity, attitude, or bias became inaccurate.