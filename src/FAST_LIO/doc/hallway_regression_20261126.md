# Hallway dynamic-keyframe / takeover regression

## Scope and outcome

The observed registration storm and startup takeover regression have concrete
implementation causes and are repaired. The healthy hallway replays no longer
trigger quarantine, repeatedly reject IMU frames, or reset the frontend. Dynamic
keyframes are rate bounded and no longer implicitly enable dense GICP or change
the odometry loss. Long-corridor vertical bending is **not proven resolved**.

## Reproduced causes

- The synchronized FAST-LIO IMU packet stops before scan end, while the new
  coverage check required a sample beyond scan end. Populating the independent
  cache only from that packet caused false missing-history alarms. The original
  runs logged hundreds of rejected frames and only one successful graph batch.
- A frozen NIS anchor could exceed the 15-second cache lifetime in degenerate
  geometry, causing a second false missing-history alarm even after fixing the
  immediate scan-end boundary.
- Dynamic motion distance used a noise-weighted Hessian as a geometric metric.
  High-leverage auxiliary densification could create nodes nearly every scan.
  The extra k-2/k-3 registration path bypassed historical-loop time gates.
  One original run created 701 nodes and 1,357 covisibility edges in about 91 seconds;
  the console logged 2,385 GICP attempts in that run.
- Long graph-lock ownership covered registration, optimization and diagnostics;
  frontend getters acquired that lock. Full-graph logging and map reconstruction
  amplified load.
- Dynamic degeneracy flags silently enabled a redescending Cauchy odometry loss.
  Changing node selection therefore changed the graph estimator as well.
- Graph-corrected loop seeds could leave the registration basin while frontend
  relative odometry remained usable. Implicit voxel-neighborhood search did not
  provide the configured KD correspondence search.
- Frontend ROS covariance blocks were swapped and filled after publication.
  RViz's yellow orientation-covariance display therefore was not a reliable
  orientation uncertainty or takeover indicator.

## Changes

- Preserve a right IMU bracket separately from the original deskew packet; cache
  normalized acceleration only after IMU initialization.
- Require an accepted anchor before NIS, expire the rolling anchor after one
  second, and confirm statistical anomalies over three scans. Match collapse
  remains immediate.
- Reject invalid quarantine intervals before graph mutation or ID allocation;
  advance frontend references only after backend acceptance. Retain reset commands
  until acknowledged and require three consecutive healthy recovery nodes.
- Separate noise-independent geometric distance from local information scoring;
  impose a 0.3-second minimum dynamic-node interval.
- Make short-range GICP and robust odometry independently opt-in; bound optional
  covisibility registration frequency/count. Normal historical loops remain enabled.
- Publish completed graph snapshots through a separate short mutex; throttle full
  map publication and full-graph diagnostics. Always save a final pose-history batch.
- Use target KD-tree loop registration and at most one frontend-seeded retry when
  the graph seed fails and substantially differs. Acceptance thresholds are unchanged.
- Correct frontend covariance ordering/publication and use wall-time waiting so
  shutdown does not hang after rosbag stops `/clock`.

## Validation

Commands were executed with the ROS Noetic and Livox underlay sourced in
`/home/sd-ub/SLAM/fastlio_ws`:

```bash
cb fast_lio -j1 --no-status
cb fast_lio -j1 --no-status --catkin-make-args tests
python3 -m unittest discover -s /home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/test -p 'test_*.py'
```

All **48 C++ GTest cases** (at the time of that regression; expanded to **64 C++ GTest cases** in v0.3.0) and **36 Python tests** passed on the final sources.
The relevant regressions cover bracketed scan-end integration, rejected-frame retry
without graph pollution, consecutive recovery observations, anchor expiry/debounce,
noise-independent geometric distance, minimum node interval, nonzero loop seeds,
immutable snapshots, and loss-function independence from degeneracy flags.

The local bag is `/home/sd-ub/SLAM/bags/hallway.bag` (544.81 seconds, 10 Hz LiDAR,
200 Hz IMU). Replays used an isolated master, no RViz, only LiDAR/IMU topics and
the existing MID360 calibration. Full comparisons used **2x playback**. There were
also 1x 75/100-second checks over the original failure interval.

The final comparison combines the full four-case KD-tree runs with the final
dynamic-arm reruns after robust-loss decoupling. Baseline arms do not take that
loss branch, but were not rerun on the final binary. This is not an exact same-binary
four-arm experiment; per-run scheduling also differs.

| Dynamic | Takeover | Received frontend/backend poses | Nodes | GICP attempts | Verified loop edges | Quarantine / reset / rejected frames |
|---|---|---:|---:|---:|---:|---|
| off | off | 5,446 / 5,446 | 504 | 270 | 29 | 0 / 0 / 0 |
| on | off | 5,446 / 5,446 | 688 | 209 | 27 | 0 / 0 / 0 |
| off | on | 5,446 / 5,446 | 498 | 230 | 25 | 0 / 0 / 0 |
| on | on | 5,446 / 5,446 | 693 | 254 | 25 | 0 / 0 / 0 |

Every mapper/player exited 0. Dynamic-node median intervals were about 0.5 seconds
and minima about 0.300 seconds. GICP counts include bounded retries. These counts
are load evidence, not a precision ranking or timing benchmark; tests compiled in
parallel with some replays. No injected actual outage or long real blind-flight
recovery was exercised by these healthy replays.

## Vertical trajectory limitation

Online `/pgo/odometry` is a time series of estimates before subsequent loop
corrections. It is not the final smoothed map. Map Z is also not gravity-aligned:
the estimated initial up vector is approximately `(0.01686, -0.00708, 0.99983)`.
A one-degree tilt over a 180-metre corridor produces metres of apparent Z change.

After disabling implicit robust odometry, dynamic-only online Z ranged from
approximately -3.95 to +1.63 m; the both-enabled run ranged from -4.66 to +1.63 m.
Both still closed near their start after loops. These values are not absolute errors.

The final saved graph, projected onto estimated gravity up and relative to its
first node, ranged approximately:

- dynamic only: **-1.68 to +0.82 m**;
- both enabled: **-0.41 to +1.31 m**.

The baseline saved snapshots are periodic batches, not the final batches, so their
height ranges cannot establish a fair final-map ranking. The newly added shutdown
snapshot fixes this for future runs. The remaining metre-scale height variation
requires independent geometry/truth and examination of edge covariance, gravity
observations and node-density dependence. The current replay establishes removal
of the reported catastrophic regression, not elimination of all map bending or
an improvement in absolute mapping accuracy. NIS still omits the complete joint
frontend/IMU correlation and is an engineering heuristic.

## Local artifacts

- Final manifest, copied console/odometry logs, final/periodic graph histories and
  comparison plot: `/home/sd-ub/SLAM/fastlio_ws/.codex-local/hallway_regression_20261126_accepted/`.
- Manifest: `comparison.json` includes source hashes, exact diagnostic directories
  and the periodic/final status of each saved graph.
- Plot: `trajectory_comparison.png` separates online XY, online map Z and saved
  graph height along gravity up.
- Earlier four-arm artifacts remain in
  `/home/sd-ub/SLAM/fastlio_ws/.codex-local/hallway_regression_20261126_final/`
  and are explicitly labeled as the intermediate Cauchy-coupled version.
- Reproduction tool: `/home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/replay_hallway_regression.py`.

Artifacts are local and are not included in the source commit.