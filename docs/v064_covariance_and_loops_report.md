# `v0.6.4` (P1.4 `Adjoint` Path Covariance, $D_L$-Normalized Loop Covariance & Consistency/Degeneracy Gates) Report

> Status: **VERIFICATION COMPLETE — NOT COMMITTED / NOT TAGGED** (pending planner review of `Offroad1` / `exp06` `loop_min_norm_eig_ratio` threshold before committing `v0.6.4` and proceeding to `v0.6.5`).
> Environment: Branch `refactor/v0.6-fidelity` (based on `v0.6.3` / `915f470`), `1.0×` replay, `/tmp/tim_v064/core`, `20G` free on `/dev/nvme0n1p10` (`91%` used).

## 1. Summary of `v0.6.4` Changes
- **Unified right-perturbation SE(3) propagation & $D_L$-normalized loop covariance** ([pgo_measurements.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pgo_measurements.hpp), [dynamic_keyframe.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/dynamic_keyframe.cpp)):
  - Added `se3AdjointRight()` (and delegated `dynamic_keyframe.cpp::se3Adjoint()` to it — single unified convention matching `gtsam::Pose3::AdjointMap()` in `[rot, trans]` order).
  - Added `propagateChainCovariance()`: propagates step covariances through $\mathbf{\Sigma}_{0:k} = \operatorname{Ad}(\Delta\mathbf{T}_k^{-1})\mathbf{\Sigma}_{0:k-1}\operatorname{Ad}(\Delta\mathbf{T}_k^{-1})^\top + \mathbf{\Sigma}_k$, preserving rotation-to-translation lever-arm coupling.
  - Added `computeNormalizedLoopCovariance()`: applies characteristic-length normalization $\tilde{\mathbf{H}} = \mathbf{D}_L^{-1}\mathbf{H}\mathbf{D}_L^{-1}$ with $\mathbf{D}_L = \operatorname{diag}(L, L, L, 1, 1, 1)$, clamps eigenvalues in meter space with `loop_cosource_sigma_scale = 2.0`, preserves all rot-trans cross-blocks, transforms back via $\mathbf{D}_L^{-1}\tilde{\mathbf{\Sigma}}\mathbf{D}_L^{-1}$, and outputs `min_eig_ratio = \tilde{\lambda}_0 / \tilde{\lambda}_5`.
  - Added `evaluateLoopAdmission()`: computes dimensionless `mu_loop_min = lambda_min(path_cov, loop_cov)`, differential entropy `info_gain`, and true pre-update 6-DoF `loop_nis = nu^T (path_cov + loop_cov)^{-1} nu`.
- **Backend wiring & diagnostics** ([pose_graph.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.hpp), [pose_graph.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.cpp)):
  - Computes RMS `char_length_m` (clamped `[1.0, 50.0] m`) from `source_gicp` in `verifyLoopInFrames()`.
  - Wired `enable_adjoint_loop_covariance`, degenerate-Hessian gate (`loop_min_norm_eig_ratio = 0.01`), `mu_loop_min` / `info_gain`, and pre-update Loop NIS consistency gate (`loop_max_chi2 = 25.0`), keeping legacy path behind `enable_adjoint_loop_covariance=false` for controlled ablation.
  - Appended 3 trailing counters to `pgo_timing_summary.csv`: `loop_rejected_low_mu,loop_rejected_consistency,loop_rejected_degenerate` (leaving `pgo_final.csv` columns intact).
- **ROS params, YAMLs & eval script**: wired 6 new params in [laserMapping.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/laserMapping.cpp), enabled unified defaults in all 4 active YAMLs (`hesai.yaml`, `geode_gamma.yaml`, `geode_alpha.yaml`, `mid360.yaml`), and added `p1_v064_core` (13 runs @ `1.0×`) to [eval_strict_campaign.py](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/eval_strict_campaign.py).

## 2. Build & Unit Tests
- `catkin build fast_lio -j2` + `--catkin-make-args tests`: **PASS** (zero compiler warnings in modified files).
- **17 / 17 gtest binaries, 152 / 152 tests PASSED (0 failures)**:
  - New suite [test_p1_covariance_and_loops.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/test/test_p1_covariance_and_loops.cpp): **6/6** covering all 5 `gpt6.md` §P1.4 synthetic checks (`UnitScalingInvariance`, `WorldSO3RotationInvariance`, `LeverArmJacobianExactness`, `AdjointCouplesRotationUncertaintyIntoTranslationInCurvedMotion`, `UnobservableTunnelAxisGetsZeroFalseInformationAndDegenerateRejection`, `PreUpdateLoopNisRejectsRepetitiveTunnelSlipAndAcceptsConsistentLoop` — end-to-end accept + 8σ jump reject `nis=41.855 > 25.0`).
  - Remaining 16 suites: **146/146**.

## 3. Global Sanity Checks (`p1_v064_core`, `1.0×`)
- **`13 / 13` runs `valid=True, fail=0`** (`fail_total=0`).
- **`0` `mu_att > 50` gravity violations** (`viol_total=0`).
- **`0` dropped loop jobs** (`drop_total=0`).
- Disk free: `20G` on `/dev/nvme0n1p10` (`91%` used).

## 4. Full 7-Sequence Side-by-Side Comparison (`1.0×`)

| Sequence | `v0.6.1 default` | `v0.6.3 noloop (G-static)` | `v0.6.4 legacy_loop` | **`v0.6.4 default`** | `tilt (°)` (`leg → def`) | `loops` (`leg → def`) | `rej (mu,nis,deg)` (`def`) | `gicp` (`def`) | `kf_p50 ms` (`leg → def`) | `NEES` (`leg → def`) | `no` (`def`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: | ---: |
| `Offroad1_alpha` | 0.1159 | 0.1200 | **0.1160** | 0.1250 | 0.17 → 0.28 | 599 → 41 | `(0, 0, 560)` | 2918 | 8.62 → **5.99** | 0.0842 → **0.0638** | 43 |
| `exp01` | 0.0733 | **0.0583** | 0.0733 | **0.0690** | 0.13 → **0.07** | 423 → 380 | `(0, 0, 43)` | 1866 | 4.61 → **4.11** | 0.0861 → **0.0818** | 402 |
| `exp06` | 0.0723 | 0.0789 | **0.0694** | 0.0706 | 0.43 → **0.34** | 218 → 63 | `(0, 0, 157)` | 1274 | 4.66 → **4.02** | 0.0913 → **0.0799** | 225 |
| `exp07` | 0.1104 | **0.0697** | — | **0.0697** | — → 0.20 | — → 0 | `(0, 0, 0)` | 0 | — → 4.39 | — → 0.4311 | 291 |
| `Tunneling4` | 0.6392 | **0.2023** | 0.6250 | **0.2023** | 5.00 → 7.12 | 129 → **0** | `(0, 0, 138)` | 1204 | 5.16 → **4.44** | 2.4622 → **0.0846** | 467 |
| `Tunneling5` | 0.3408 | **0.3105** | 0.3327 | **0.3105** | 1.71 → 2.09 | 106 → **0** | `(0, 0, 111)` | 1451 | 5.03 → **4.44** | 0.5817 → 0.6640 | 442 |
| `hallway` *(bend m)* | **0.75** | 3.24 | **1.07** | **1.08** | — | 61 → 61 | `(0, 0, 0)` | 559 | 5.98 → 6.10 | — | 584 |

\* `hallway` reports `hallway_outbound_bend_pp_m` (m). Additional `hallway` diagnostics:
- `v0.6.4 legacy_loop`: outbound bend `1.07 m`, return bend `0.71 m`, slope `+0.17°`.
- `v0.6.4 default`: outbound bend `1.08 m`, return bend `0.70 m`, slope `+0.20°`.

## 5. Exact Delta Breakdown (`NO 1% tie rule`)

| Sequence | `v0.6.4 default` vs `v0.6.4 legacy_loop` | `v0.6.4 default` vs `v0.6.3 noloop` | `v0.6.4 default` vs `v0.6.1 default` | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| `Offroad1_alpha` | +0.0090 m (+7.8%) | +0.0050 m (+4.2%) | +0.0091 m (+7.9%) | **Watch**: `560/601` outdoor loops rejected (`deg`); `NEES` improved (`0.0842 → 0.0638`) |
| `exp01` | **−0.0043 m (−5.9%)** | +0.0107 m (+18.4%) | **−0.0043 m (−5.9%)** | Improved vs both `legacy_loop` & `v0.6.1 default` |
| `exp06` | +0.0012 m (+1.7%) | **−0.0083 m (−10.5%)** | **−0.0017 m (−2.4%)** | Improved vs `noloop` & `v0.6.1 default`; tighter tilt/NEES |
| `exp07` | — | 0.0000 m (0.0%) | **−0.0407 m (−36.9%)** | Beats `B0 = 0.0710 m` |
| `Tunneling4` | **−0.4227 m (−67.6%)** | 0.0000 m (0.0%) | **−0.4369 m (−68.4%)** | **Fixed**: all `138` degenerate tunnel loops rejected |
| `Tunneling5` | **−0.0222 m (−6.7%)** | 0.0000 m (0.0%) | **−0.0303 m (−8.9%)** | **Fixed**: all `111` degenerate tunnel loops rejected |
| `hallway` *(bend m)* | +0.01 m (+0.9%) | **−2.16 m (−66.7%)** | +0.33 m (+44.0%) | **Fixed vs `G-static noloop`**: all `61/61` genuine loops retained |

## 6. Key Findings for Planner
1. **Repetitive-tunnel loop regressions are completely eliminated** with zero hand-tuned per-bag rules: the dimensionless $D_L$-normalized Hessian condition gate (`loop_min_norm_eig_ratio = 0.01`) rejected `138/138` degenerate loops on `Tunneling4` (**`0.6250 → 0.2023 m`, −67.6%**, `NEES 2.4622 → 0.0846`) and `111/111` on `Tunneling5` (**`0.3327 → 0.3105 m`, −6.7%**), while retaining **`61/61`** genuine loops on `hallway` (**`3.24 → 1.08 m`, −66.7%**) and **`380/423`** on `exp01` (**`0.0733 → 0.0690 m`, −5.9%**).
2. **Backend runtime actually got faster**: removing bogus loop edges cut `kf_p50_ms` by 10–30% (`Offroad1 8.62 → 5.99 ms`, `exp01 4.61 → 4.11 ms`, `exp06 4.66 → 4.02 ms`, `T4 5.16 → 4.44 ms`, `T5 5.03 → 4.44 ms`).
3. **Only nuance to decide**: on `Offroad1_alpha`, `loop_min_norm_eig_ratio = 0.01` rejected `560/601` outdoor loops (`41` retained), shifting RMSE from `0.1160 → 0.1250 m` (+7.8%, while `NEES` improved `0.0842 → 0.0638`). Should `v0.6.4` ship with `0.01` as-is (clean, conservative, zero tunnel failures), or test `0.005`?
4. **Observation on `exp01` (`0.0583 noloop` vs `0.0690 default`)**: even with `Adjoint + D_L + 2× co-source`, adding `380` co-source loop edges to an already sub-6cm construction sequence adds `+0.0107 m` relative to `noloop` (though down from `0.0733 m`). That belongs naturally to `v0.6.5`/`v0.6.6` (loop co-source scaling / redundancy throttling).

## 7. Git State
- **Uncommitted** on `refactor/v0.6-fidelity` (HEAD = `v0.6.3` / `915f470`).
- New files requiring `git add -f` when committing: `src/FAST_LIO/test/test_p1_covariance_and_loops.cpp`, `docs/v064_covariance_and_loops_report.md`.
