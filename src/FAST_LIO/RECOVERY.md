# Degeneracy and recovery switches

These are separate controls. Sensor calibration and the frozen GEODE configurations are independent of the online recovery controls.

| Control | Parameter or option |
| --- | --- |
| Diagnostics and frame trace | `degeneracy_aware_feature/diagnostics_en`, `degeneracy_aware_feature/frontend_update_trace_en` |
| Historical projection flags | Retained for compatibility/diagnostics; neither flag attenuates the frontend measurement Jacobian |
| C1 weak-direction keyframes | `pgo_backend/weak_direction_keyframes: false` (default); requires the PGO backend |
| C2 write protection | `mapping/map_write_protection: off` (default), `audit` (requires diagnostics), `enforce` |
| C2 return to writing | `mapping/map_write_recovery_en: false` (default) |
| Existing PGO backend and factors | `pgo_backend/enable`, `pgo_backend/enable_loop_factors`, `pgo_backend/enable_gravity_factors`, `pgo_backend/enable_adaptive_covariance` |
| D weak-axis recovery edge | Offline `--recovery-edges off\|on`; off by default, independent of online loop factors |

## Online dynamic keyframes and inertial takeover

`pgo_backend/dynamic_keyframe_en` selects nodes using a noise-independent geometric
distance. The local information score still uses the noise-weighted Hessian once;
its thresholds are heuristic, not global factor-graph entropy. All dynamic node
insertions, including anchors and auxiliary nodes, obey `keyframe_min_interval`
(default 0.3 seconds). The existing time/distance/covariance fallback gates remain.
`enable_robust_odom` is independently opt-in (default false): geometry flags and
dynamic node selection must not silently replace the baseline odometry loss with
a redescending Cauchy loss. When explicitly enabled, its scale is
`takeover_cauchy_kernel_c`; validate its interaction with gravity and loop factors.

Additional short-range GICP factors are independently controlled by
`enable_covisibility_factors` (default false), `covisibility_min_interval` (2 seconds),
and `covisibility_max_registrations` (1 per eligible node). Normal historical loop
candidate search is unaffected. `candidate_id` in a GICP message is a node ID, not
the number of candidates. Enabling cross-frame factors requires separate checking
of overlap, corridor ambiguity and correlation with the existing odometry edges.
Historical loop registration uses the target KD-tree so correspondence search
honors the configured distance rather than an implicit voxel-neighborhood limit.
If a graph-corrected seed fails verification and differs substantially from frontend
relative odometry, at most one frontend-seeded retry is made for that candidate.
Both attempts must pass the same convergence, inlier and fitness checks.

`inertial_takeover_en` retains a right IMU bracket beyond scan end without changing
the FAST-LIO deskew input. Only initialized frontend states with an accepted anchor
are eligible for NIS. Statistical alarms need three consecutive scans; match collapse
is immediate. The rolling NIS anchor expires after one second so cache eviction is
not mistaken for a sensor outage. The NIS covariance still omits the complete joint
LiDAR/IMU estimate correlation; these are engineering gates, not calibrated statistical guarantees.

Only backend acceptance advances the frontend keyframe reference. Invalid IMU
intervals are rejected before node allocation or graph mutation. Recovery requires
`takeover_recovery_healthy_streak` consecutive healthy IMU nodes (default 3), followed
by the existing registration checks for Branch A. Branch B remains a new coordinate
session, not evidence that registration succeeded. Reset commands remain pending
until the frontend acknowledges successful application.

Frontend reads use completed immutable graph snapshots and a short publication
mutex, so GICP does not hold the frontend's read lock. `map_publish_interval`
(default 1 second of sensor time) limits full map/path reconstruction.
`diagnostic_full_graph_interval` (default 50 batches; 1 restores per-batch dumps)
limits full residual and pose-history dumps; factor measurements and batch summaries
are still recorded. Pose-history files therefore need not contain every graph batch.
An additional complete final pose snapshot is written after the backend queue drains.
Use that final batch to inspect the optimized map trajectory; the time series from
`/pgo/odometry` contains online estimates before later loop corrections and cannot
be treated as the final smoothed trajectory.

The frontend `/Odometry` covariance follows ROS `[position, orientation]` ordering
and is filled before publication. RViz's yellow orientation covariance display is
not a takeover status indicator. The PGO odometry currently does not publish a full
covariance; do not interpret its zero-filled covariance as certainty.

## Console logging

All mapper-owned console messages use ROS severity/timestamps and a single-line
`[FASTLIO][MODULE] event=name key=value ...` message. Configuration:

```yaml
logging:
    color_en: true
    verbose_en: false
    keyframe_en: true
    status_interval_sec: 1.0
```

Colors: green for lifecycle/configuration/save success, cyan for keyframes/status,
blue for registration/performance details, magenta for loops/recovery. Warnings
are yellow and errors/fatal messages red regardless of module. Each colored message
ends with a reset. `color_en` controls the message body; ROS/roslaunch may separately
color its own severity prefix (use `NO_COLOR=1` for a completely plain ROS prefix).

`KEYFRAME event=accepted` is emitted only after backend processing succeeds and
shows `session`, `kf` (graph ID), `frame` (frontend scan ID), `action`, `nodes`,
`points`, `dt_s` and sensor `stamp`. IDs are zero-based and may restart in a new
session. Cloud merge is `event=merged` with the existing target `kf`; it creates no
node. Rejection/failure remains visible even with `keyframe_en=false`.
The default keyframe log is one event per accepted node/merge, not every scan.

GICP attempt summaries and performance details require `verbose_en=true`; full
transform matrices are not dumped to the console. Verified loops, recovery state
changes, save results, warnings and errors remain visible by default. Existing
CSV factor/registration diagnostics are unchanged and should be used for numeric
analysis rather than parsing console wording.

Geometry/gravity/trajectory output is one rate-limited `STATUS event=summary`,
still controlled by `degeneracy_aware_feature/debug_en` and diagnostics. Geometry
transitions are reported immediately and persistent degradation reminded every
five wall-time seconds; summary frequency uses `status_interval_sec` in wall time,
so pausing simulated `/clock` does not distort the throttle. Third-party ROS/PCL/
small_gicp infrastructure output is outside this message formatter.

## Saving the final PGO point cloud

The final backend map has an independent save switch, separate from frontend
`pcd_save_en` and online `pgo_backend/publish_global_map`:

```yaml
pcd_save:
    pcd_save_en: false
    pgo_pcd_save_en: true
    pgo_pcd_save_path: "/home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/PCD/pgo_map.pcd"
```

On normal mapper exit (Ctrl+C/SIGINT or SIGTERM), the backend drains its queued
keyframes before the mapper reads its final snapshot and writes a binary PCD.
Points are transformed by final optimized LiDAR poses into the `map` frame and
downsampled using `pgo_backend/global_map_voxel_lear`, exactly as for `/pgo/map`.
Only the active map, including successfully stitched sessions, is exported;
unstitched archived sessions are not concatenated into an unrelated coordinate frame.
The result contains backend keyframe clouds, not every full-resolution raw scan.

The destination must be an absolute file path. Missing parent directories are
created; an existing file at that path is overwritten. Saving logs the full path,
batch, keyframe and point counts. A disabled backend, missing/empty map or write
failure produces an explicit warning/error rather than a success message.

Ordinary `rosbag play` ending does not stop the mapper. After playback finishes,
stop the mapper normally to trigger saving; SIGKILL cannot save. The hallway replay
tool stops the mapper after each playback and therefore triggers saving automatically.
Use a different destination per run to retain multiple maps.

## Repeatable hallway replay

With the ROS underlay and this workspace sourced, run:

```bash
python3 /home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/replay_hallway_regression.py \
  /home/sd-ub/SLAM/bags/hallway.bag /tmp/hallway_comparison_new \
  --duration 545 --rate 1
```

The destination must not exist. Cases `00`, `10`, `01`, `11` mean dynamic-keyframe
and takeover flags respectively. The tool owns an isolated master on port 11325
(override with `--port`), records odometry/covariance, console output and process
exit codes, and leaves normal mapper CSVs in the mapper's unique `Log/run_*` directory.
Use the mapper PID/run metadata to associate CSVs with a case. It does not start RViz
or consume camera images. Use identical rate/configuration for comparisons and check
received frame counts; a successful process exit alone is not a mapping-quality test.
There is no ground truth in this regression, so closure and paired trajectory
agreement are stability evidence, not absolute accuracy measurements.

## C2: Independent pose input

Enabling `mapping/map_write_recovery_en` requires `map_write_protection: enforce`, an explicitly configured
`mapping/map_write_recovery_pose_topic`, and positive `mapping/map_write_recovery_max_position_error_m` and
`mapping/map_write_recovery_max_angle_error_deg` (strictly below 180 degrees). Choose the tolerances from the
qualified source and the map accuracy budget, not from the current matched-point count.

The topic must be a dedicated, trusted `nav_msgs/Odometry` source that does not depend on this mapper, its tree,
or PGO. The provider is responsible for uncertainty and quality screening, physical time synchronization,
external-to-LiDAR calibration, and alignment to the pre-isolation `camera_init` frame. It must publish only
qualified current LiDAR poses (`header.frame_id=camera_init`, `child_frame_id=lidar`), stamped at the mapper's
scan-end time and delivered before the write. Coordinate and timestamp checks cannot establish independence.

A recovery candidate consumes a matching observation once. A missing or disagreeing pose leaves the map held.
An accepted pose releases the current scan only without a crop on that scan; normal gating continues on later
scans. No isolated scans are backfilled, and no filter reset or PGO correction is performed. The acceptance
timestamp and pose deltas are reported in the mapper log; actual insert counts are reported in `map_write.csv`
when diagnostics are enabled. Real runtime re-entry remains unverified with the current bags.

## D: Fixed-graph recovery-edge comparison

```text
offline_pgo_replay RUN NEW_OUTPUT --recovery-edges off|on [--measurements CSV] [--reference CSV]
```

Without these flags the original gravity diagnostic runs with recovery off. D mode reproduces the logged
graph first. Both batch arms share the same graph and baseline seed; ON may add one scalar translation
measurement per query along a unit axis in the historical LiDAR frame. The CLI checks frozen endpoint IDs
and exact timestamps. It consumes externally reviewed measurements; it does not run point-cloud registration.

Measurement CSV (ON only):

```text
from_id,from_frame_id,from_t,to_id,to_frame_id,to_t,axis_x,axis_y,axis_z,displacement_m,sigma_m,label,source,review,evidence_sha256
```

Use `covisible,historical_registration,accepted` only after independent overlap, weak-axis identifiability,
ambiguity and provenance checks. The lowercase SHA-256 identifies the external review artifact; the CLI checks
its syntax, not its contents. Keep that artifact with the experiment and use a conservative sigma for shared
inputs. Never use odometry `between()`, scoring truth or a test fixture to supply a restoration measurement.
Missing measurements add no edges. Malformed or unapproved rows are rejected before optimization.

Optional scoring reference CSV:

```text
metric,from_id,from_frame_id,from_t,to_id,to_frame_id,to_t,axis_x,axis_y,axis_z,displacement_m,map_lidar_x,map_lidar_y,map_lidar_z,review,reference_id
```

Provide at most one row for each of `weak_axis_displacement_error` and `exit_position_error`, marked
`independent_verified` with a reference artifact ID. The first row uses a signed displacement along the unit
axis in the independently referenced historical LiDAR frame. The exit row uses the `to_*` endpoint and
reference LiDAR position in the frozen graph frame; unused fields may be blank. Freeze both checkpoints
before opening the arms. The tool does not interpolate or fit either trajectory. `recovery_metrics.csv`
reports only these two errors in meters; unavailable references are `N/A`. `replay_info.txt` distinguishes
disabled recovery from ON without an approved edge. No D code is linked into the online mapper.

## D: Standalone registration candidate

```text
offline_recovery_candidate HISTORICAL.pcd QUERY.pcd AX AY AZ TX TY TZ QX QY QZ QW GATE_M STEP_M STEPS_EACH_SIDE SEPARATION_M
```

Use local PCDs with 20 to 200,000 finite float32 XYZ points each, in meters. Express the target submap in
the historical LiDAR frame and the source scan in its own query LiDAR frame. The unit axis `(AX, AY, AZ)`
is in the historical frame. The translation and unit quaternion specify the initial `T_historical_query`,
which maps query points into the historical frame. The initial pose seeds registration; it is not a measurement.

The tool makes one single-threaded `small_gicp` fit per supported seed along the axis, at integer multiples
of `STEP_M` from `-STEPS_EACH_SIDE` to `+STEPS_EACH_SIDE` (1 to 20 steps on each side). It scores each fit
by the fraction of query points with a target neighbor within `GATE_M` and the Euclidean RMSE with unmatched
query points charged the gate distance. A fit must converge with at least 65% query overlap and inlier RMSE at
most half the gate. Fits separated by at least `SEPARATION_M` (no larger than the step), and axial probes
at `±SEPARATION_M` from the best fit, are checked for ambiguity. A supported alternative within 10% of
`GATE_M` of the best truncated RMSE, or a best fit too close to the search boundary, prevents a candidate.

The output is `key=value` diagnostics. A successful diagnostic run exits 0 for either
`status=candidate_unreviewed` or `status=rejected`; invalid inputs exit nonzero. Only an unreviewed candidate
has `candidate_displacement_m`, the signed projection of the fitted translation. Finite search and one-way
nearest-neighbor overlap do not establish uniqueness or trusted covisibility; the screening constants have
only been exercised with synthetic fixtures. Freeze search settings before a comparison. This tool does not
emit replay measurement CSVs, uncertainty, review labels or graph edges. The fixed-graph comparison still
requires separately reviewed inputs and independent scoring references.

## Targeted checks

Run from the workspace with the Livox underlay sourced (`-g0` is useful on memory-limited hosts):

```bash
ws=/home/sd-ub/SLAM/fastlio_ws
cd /tmp
cb -w "$ws" fast_lio -j1 --no-status --make-args offline_pgo_replay \
  run_tests_fast_lio_gtest_test_c2_map_gate fastlio_mapping --cmake-args -DCMAKE_CXX_FLAGS_DEBUG=-g0
python3 -B "$ws/src/FAST_LIO/test/test_offline_recovery.py" "$ws/devel/lib/fast_lio/offline_pgo_replay"
```

The synthetic CLI test checks switch behavior and does not provide real recovery evidence. The local
`test/check_c2_healthy_crop.py` check takes a new output directory and uses the existing frozen GEODE
configuration and the first 70 s of the local tunnel bag. A missing deletion is reported as not covered.

To check only the candidate CLI, with the same underlay loaded and `ws` set as above:

```bash
cd /tmp
cb -w "$ws" fast_lio -j1 --no-status --make-args offline_recovery_candidate --cmake-args -DCMAKE_CXX_FLAGS_DEBUG=-g0
source "$ws/devel/setup.bash"
python3 -B "$ws/src/FAST_LIO/test/test_offline_recovery_candidate.py" "$ws/devel/lib/fast_lio/offline_recovery_candidate"
```