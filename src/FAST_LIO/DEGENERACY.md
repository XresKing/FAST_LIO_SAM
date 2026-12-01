# 退化诊断模块说明

针对**狭长走廊里点云缓慢上/下漂、整体呈弓形**的问题。本模块**只诊断，不改估计器行为**（`degeneracy_aware_subspace_projection: false` 时零侵入），目标是先用数据回答两个问题：

1. 走廊里塌陷的到底是哪几个自由度？沿走廊的平移，还是 pitch？
2. 弓形的成因是不是 `grav`/pitch 的单调漂移？漂了多少？

## 根因假设

看 [include/use-ikfom.hpp](include/use-ikfom.hpp) 的 `get_f()`：**加速度计是输入量（input），不是观测量**。`grav` 作为 S2 状态在 [src/IMU_Processing.hpp](src/IMU_Processing.hpp) 里由静止初始化一次之后，**再没有任何绝对基准约束它**；`df_dw()` 也没给 `grav` 分配过程噪声。

也就是说整个系统的 roll/pitch 绝对基准只来自开机那一刻，之后唯一能修正它的只有 LiDAR。走廊里 pitch 的几何约束很弱 → pitch/`grav` 缓慢偏转 → 沿前进方向积分成 Z 方向的弓形。**0.5° 的 pitch 偏差在 100 m 上就是 0.9 m。**

本模块就是用来证实或证伪这条假设的。

---

## 一、文件

| 文件 | 作用 |
|---|---|
| [src/degenerate_aware_module.hpp](src/degenerate_aware_module.hpp) | `Params` / `GeometryMetrics` / `GravityMetrics` / `TrajMetrics` / `Logger` |
| [src/degenerate_aware_module.cpp](src/degenerate_aware_module.cpp) | `analyzeGravity()`、CSV 写入、终端彩色打印 |
| [src/laserMapping.cpp](src/laserMapping.cpp) | 三处 hook：`h_share_model()` 末尾几何分析；主循环重力见证 + 弧长累计 + 落盘 |
| [config/mid360.yaml](config/mid360.yaml) | `degeneracy_aware_feature` 段 |
| [tools/analyze_degeneracy.py](tools/analyze_degeneracy.py) | 离线分析 CSV |
| `Log/degeneracy_log.csv` | 运行时输出，54 列 |

> **注意**：`common_lib.h` 和 `use-ikfom.hpp` 里若干头文件内定义（`Eye3d`/`Zero3d`/`calc_dist`/`get_f`/`df_dx`/`df_dw`/`SO3ToEuler`/`process_noise_cov`）已加 `inline`。原版只有一个编译单元所以不暴露，加了 `degenerate_aware_module.cpp` 之后不加 `inline` 必然链接期 `multiple definition`。纯链接属性修改，不影响数值。

---

## 二、终端打印

`debug_en: true` 时输出，**全部 1 Hz 限流**（`h_share_model` 每帧被 IEKF 迭代调用多次，不限流会刷屏）。

### `[GEO ]` 青色 —— 几何观测度

```
[GEO ] n= 342 L=11.83 res=0.031 | lam_t=0.0118 lam_r=0.2140 cond= 62.4 | diag xyz=0.012/0.351/0.298 rpy=0.279/0.051/0.312
```

| 字段 | 含义 | 怎么看 |
|---|---|---|
| `n` | `effct_feat_num`，本帧参与匹配的有效点数 | 走廊里骤降说明是关联问题，不是退化问题 |
| `L` | `L_char`，本帧匹配点距离的 RMS（米） | 用于统一旋转列与平移列的量纲 |
| `res` | 平均 \|pd2\| 点面残差 | **> 0.2 先查平面拟合/关联质量，别急着归咎退化** |
| `lam_t` | 平移块 Schur 约简后的**最小**特征值 | 走廊里应当显著偏小 |
| `lam_r` | 旋转块 Schur 约简后的**最小**特征值 | pitch 退化时偏小 |
| `cond` | 归一化 6×6 的条件数 | 几百以上说明各轴信息量严重不均 |
| `diag xyz/rpy` | `A_geom` 对角线，即体系 x/y/z/roll/pitch/yaw 的**边际信息量** | **最直观的一行**，哪个数小哪个自由度弱 |

三个必须理解的归一化（否则这些数没有跨场景可比性）：

- **点数归一** `A_geom = HᵀH / effct_feat_num`。不除点数，特征值随点数线性增长，改一下 `filter_size_surf` 阈值所有标定全废。归一后每个对角元 ∈ [0,1]，表示"平均每个点在该自由度上贡献多少信息"。
- **量纲统一** `h_x` 的 0–2 列是单位法向量（无量纲），3–5 列是 `[p]ₓRᵀn`（量纲为米）。旋转块特征值约是平移块的 `r²` 倍（走廊里 r = 5~30 m）。旋转三列整体除以 `L_char` 后两者才可比。
- **坐标系统一** 0–2 列对应世界系 `pos`，3–5 列对应 IMU 体系的 `rot` 切空间。平移列右乘 `R_wi` 转到体系后，6 个轴才是干净的体系 `[x,y,z,roll,pitch,yaw]`，走廊里 x=前进方向、pitch=弓形方向，可以直接读懂。

**为什么要分块 Schur 约简**：直接对混合 6×6 做特征分解，得到的特征向量横跨平移和旋转两个子空间，物理上无法解释（原来的箭头取混合特征向量前 3 维就是错的）。`A_tt_red = A_tt − A_tr A_rr⁻¹ A_rt` 才是**扣除旋转耦合之后的纯平移**信息矩阵，它的最弱轴才是真正的"平移退化方向"。

### `[DEGEN]` 红色加粗 —— 退化命中

```
[DEGEN] trans=1(v_t=[0.99 0.05 0.01]) rot=0(v_r=[0.02 0.98 0.03])
```

判据（[src/laserMapping.cpp](src/laserMapping.cpp) `h_share_model()`）：

```
degenrate_trans = lam_t_min < lambda_thresh && |v_t_min.x| > 0.85   // 最弱轴基本沿体系 x（前进方向）
degenrate_rot   = lam_r_min < lambda_thresh && |v_r_min.y| > 0.85   // 最弱轴基本沿体系 y（pitch）
```

`v_t_min` / `v_r_min` 存的是 **IMU 体系**方向。RViz 的 `/fast_lio/degeneracy_direction` 里 `id=0` 是平移最弱轴、`id=1` 是旋转最弱轴，发布时已左乘 `R_wi` 转回世界系。

### `[GRAV]` 洋红（静止）/ 黄色（运动） —— 重力见证

**这是判定弓形成因的决定性指标，而且完全与场景坡度无关**：它约束的是"传感器相对重力的姿态"，不是"地面是否水平"。所以真实斜坡和圆柱管道里同样成立，不会把有坡度的场景掰直。

```
[GRAV] QUIET att=0.412deg (roll=0.031 pitch=0.398) tilt=0.405deg@87 | ba=[0.012 0.003 -0.001] bg=[0.0001 0.0002 0.0000]
[GRAV] move  tilt=0.405deg@87 | acc=9.83+-0.31 gyr=0.204
```

| 字段 | 含义 |
|---|---|
| `QUIET` / `move` | 本帧是否落在低动态窗口 |
| `att` | 实测体系重力方向与滤波器预测方向的夹角（度） |
| `roll` / `pitch` | 上述残差分解到体系 roll/pitch 两个分量 |
| `tilt@dir` | `s.grav` 相对**首帧锁存值**的夹角，以及在世界 XY 上的投影方向 |
| `ba` / `bg` | 加计/陀螺偏置当前值 |
| `acc=x±y gyr=z` | 仅运动时打印，本帧 IMU 的实测统计，**用来回调阈值** |

判据：`att` 与 `tilt` 在长走廊行进中**单调增长** → 弓形 = pitch/`grav` 漂移，根因假设成立。`grav` 在世界系转了多少度，整张图就弓了多少度。

### `[TRAJ]` 蓝色 —— 弓形本体

```
[TRAJ] arc=  128.43m z=  0.912 dz/darc=+0.00712 z_pred=  0.874
```

| 字段 | 含义 |
|---|---|
| `arc` | 累计**水平**弧长 |
| `z` | 当前高度 |
| `dz/darc` | 10 m 滑窗内 z 对弧长的最小二乘斜率，**这就是"弓"的斜率** |
| `z_pred` | 由 `att_res_pitch` 积分预测的高度：`z_pred += sin(pitch_hold) · d_arc` |
| `z_grav` | 由重力估计的航向投影积分的高度：`z_grav += (d.x·g.x + d.y·g.y) / (−g.z)` |

**`z` 与 `z_grav` 吻合 = 闭环证明**，说明弓形完全由重力估计的倾斜解释。

> `z_pred` 是早期的见证量，已知不可靠：低动态窗口只占 ~11%，非静止帧沿用 hold 住的陈旧 `pitch_hold` 继续积分，走廊数据上累成单调 +17.17 m（实测仅 +2.83 m），判据失效。保留该列只为向后兼容，判读一律看 `z_grav` —— 它不依赖静止窗口，每帧都有效。
>
> 量级不吻合但相关性高（走廊数据：10 m 分箱 corr 0.83，总量 +7.35 vs +2.83）说明重力估计**中途发生过重分配**，是 `ba` ↔ 重力耦合的特征，不是判据失败。

---

## 三、参数怎么调

`config/mid360.yaml` → `degeneracy_aware_feature`：

```yaml
degeneracy_aware_feature:
    degeneracy_aware_subspace_projection: false
    diagnostics_en: true
    lambda_thresh: 0.015
    lambda_thresh_trans: 0.075
    lambda_thresh_rot: 0.046
    lambda_safe_norm: 0.05
    debug_en: true
    path_to_logs: ""
    acc_quiet_thresh: 0.35
    acc_std_thresh: 0.25
    gyr_quiet_thresh: 0.15
```

### `diagnostics_en` / `debug_en`

`diagnostics_en` 开诊断计算 + CSV，`debug_en` 只管终端打印。两者独立：跑长 bag 时可以 `diagnostics_en: true` + `debug_en: false`，只要 CSV 不要刷屏。

`diagnostics_en: false` 时诊断代码整块短路，零开销。

### `acc_quiet_thresh` / `acc_std_thresh` / `gyr_quiet_thresh` —— **第一个要调的**

低动态窗口判据（[src/degenerate_aware_module.cpp](src/degenerate_aware_module.cpp) `analyzeGravity()`）：

```
quiet = |acc_norm_mean − G| < acc_quiet_thresh
     && acc_norm_std        < acc_std_thresh
     && gyr_norm_max        < gyr_quiet_thresh
```

三者全满足才算。判据里的加速度**已扣除 `ba`**（`a = a·acc_scale − ba`）—— 走廊实测 `|ba|` 峰值 0.465 m/s²，本身就超过 `acc_quiet_thresh = 0.35`，不扣的话最需要静止窗口的时候它恰好失效。**手持平台不会有严格静止（ZUPT）时刻，所以这是软窗口，必须按实测标定**：

1. 先跑一遍，看黄色 `[GRAV] move` 行里的 `acc=x.xx+-y.yy gyr=z.zzz`
2. 把三个阈值调到**大约放进 10~30% 的帧**。占比看分析脚本的 `[3] 低动态窗口占比`
3. 太严（< 5%）：`att_res` 几乎不更新，闭环少一个交叉验证量（`z_grav` 不受影响）
4. 太松（> 50%）：动态加速度混进"重力"里，`att_res` 变成噪声

无人机振动更大，三个值都要往上放（`acc_quiet_thresh` 可到 0.8）。

> `acc_scale = G_m_s2 / p_imu->get_mean_acc().norm()` 必须与 `IMU_Processing.hpp` 初始化时用的尺度因子一致，否则会引入常值偏差。这正是给 `ImuProcess` 加 `get_mean_acc()` getter 的原因。

### `lambda_thresh_trans` / `lambda_thresh_rot` —— 退化判定阈值，**必须用数据标定，不能拍脑袋**

量级是 0~1（归一化之后）。**平移和旋转的最小特征值量纲不可比，必须分开标定** —— 用一个 `lambda_thresh` 卡两者，必然有一边永不触发（走廊数据里 `lam_t0` 全程最小 0.035，远高于原来的 0.015）。`lambda_thresh` 保留为二者未单独配置时的回退值。

标定方法：

1. 跑一段**走廊** bag，记 `lam_t` / `lam_r` 的 **p75**
2. 跑一段**开阔场景** bag，记 `lam_t` / `lam_r` 的 **p10**
3. 阈值取两者之间

分析脚本的 `[2]` 节不需要两个 bag —— 它按 `|v_r_min.x| > 0.85` 把单段数据自己劈成「走廊型 / 开阔型」两个总体，直接给分位数、**分离度**和建议阈值（Youden's J）。判断标准：**分离度 < 2× 就说明该自由度根本没退化，不要开这个标志**。走廊实测 `lam_r0` 分离 6.2×（真退化），`lam_t0` 只有 1.8×（假退化）。

方向门控卡的是弱特征向量沿走廊轴，走廊轴 = 前进方向 = IMU 体系 **x**，`|v_min.x| > 0.85`。**平移和旋转都卡 x**（走廊实测弱轴分布：平移 x 88.8%，旋转 x 85.9%）；弱旋转轴是绕前进方向的 **roll**，早期代码卡 `.y()` 是错的，标志永不触发。`[2]` 节打印的弱轴直方图就是用来验证这一点的。

如果两个总体的分布都区分不开，说明退化不是主因，回头看 `[1]` 的最弱轴和 `[6]` 的 `mean_res`。

### `lambda_safe_norm` —— 子空间投影用，**标定完成前不要开**

只在 `degeneracy_aware_subspace_projection: true` 时生效，是投影用的特征值下限：

```
scale   = sqrt(max(λ_k, 1e-4) / LAMBDA_SAFE)          // λ_k < LAMBDA_SAFE 时
S_scale = I − Σ (1 − scale) · v_k v_kᵀ
h_x.leftCols<6>() = H_pose · (T · S_scale · T⁻¹)
```

两个坑：

- **量级**：`A_geom` 已归一化，特征值在 0~1。老代码里写死的 `80.0` 是未归一化时的量级，直接套用会把 6 个自由度全部压到接近 0，滤波器瞬间失去 LiDAR 观测而发散。
- **相似变换**：`S_scale` 定义在"统一基"下，写回 `h_x` 必须做 `T · S_scale · T⁻¹`。直接写 `h_x = H_u * S_scale` 会把体系的平移列和除过 `L_char` 的旋转列塞回去，坐标系和量纲双错位。

**但即使这两点都对，这条路本身也有局限**：残差 `h` 没变而 `H` 变小，退化方向的信息矩阵被进一步削弱，`P` 却没有相应正确地膨胀；同时 LiDAR 残差仍会通过 `P` 的互协方差泄漏进 `grav`/`ba`/`bg`，压 pose 列拦不住这条泄漏路径——而 `grav` 漂移正是弓形的直接成因。所以建议的方向是**导出各向异性协方差给 GTSAM 后端**，而不是在前端改 `H`。

### 需要一起对照的既有参数

- `mapping/acc_cov`（当前 0.5）：这是传播过程噪声，调大 = 更信 LiDAR。**退化场景下反而会放大 LiDAR 驱动的 pitch 漂移**。至少跑 0.1 / 0.5 两组做对照。
- `filter_size_surf` / `filter_size_map`：只影响点数，不影响归一化后的特征值量级——这正是做点数归一的目的。

---

## 四、分析脚本

只依赖 stdlib + numpy，matplotlib 可选（缺了自动退化为纯文本）。

```bash
cd src/FAST_LIO/tools
./analyze_degeneracy.py                          # 默认读 ../Log/degeneracy_log.csv
./analyze_degeneracy.py a.csv -o out.png         # 指定输入并出图
./analyze_degeneracy.py a.csv --arc 20 180       # 只看弧长 20~180 m（掐掉起步和收尾）
./analyze_degeneracy.py corridor.csv open.csv    # 两次实验并排对照
./analyze_degeneracy.py a.csv --no-plot          # 纯文本，适合 ssh
```

输出六节：

| 节 | 内容 | 用来干什么 |
|---|---|---|
| `[1]` | 六个自由度的 `diag_norm` 分位数 + 最弱轴 | **哪个自由度塌了** |
| `[2]` | 弱轴直方图 + 走廊型/开阔型两总体的 `lam_t`/`lam_r` 分位数、分离度、建议阈值 | **标定 `lambda_thresh_trans`/`_rot`，验证门控轴** |
| `[3]` | 低动态占比、`att_res` 对弧长的斜率、`grav_tilt` 斜率、`ba`/`bg` 漂移 | **标定三个 quiet 阈值；看倾角是否单调增长** |
| `[4]` | z 总变化、`dz/darc` 分布、**实测 dz vs 重力可解释的 dz_grav** | **闭环判据** |
| `[5]` | `ba`↔重力逐帧耦合、轨迹类 10 m 分箱相关、重力重分配事件 | 交叉验证 |
| `[6]` | `n_feat` / `mean_res` / `L_char` / `cond_norm` | 排除关联质量问题 |

出图六张（3×2）：`diag_norm`（含 `diag_roll`）vs 弧长、Schur 最小特征值 vs 弧长、`grav_tilt`+`att_res` vs 弧长、z / `z_grav` / `z_pred` 叠加、**`ba` 与重力水平分量双轴叠画**、`|v_t.x|`/`|v_r.x|` 与门控线。

`[4]` 的闭环判据分三档（`dz_grav / dz_real`，均在 10 m 分箱上算相关）：

- 相关性高 + 量级落在 0.5~2.0 且同号 → 弓形 = 重力倾斜漂移
- 相关性高但量级不吻合 → **重力估计中途发生过重分配**，去看 `[5]` 的 `ba` ↔ 重力耦合
- 相关性低 → 弓形另有来源

> 轨迹类相关一律在 **10 m 弧长分箱**上算。逐帧比较会被噪声淹没：同一对量逐帧 corr 0.366，分箱后 0.833。

---

## 单次运行诊断日志（前端与 PGO）

`degeneracy_aware_feature/diagnostics_en: true` 同时开启前端和 PGO 日志，不创建新日志类。
默认每次启动创建独立目录：
`/home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/Log/run_<wall_us>_<pid>_<suffix>/`。
启动终端会打印 `[diagnostics] Run directory:`。旧的顶层 `degeneracy_log.csv` 不会被默认覆盖。
如显式设置 `path_to_logs`，前端 CSV 仍写入指定路径并覆盖该文件，PGO 日志仍在独立目录；
`run_info.txt` 会记录前端 CSV 的实际路径。诊断关闭时不创建这些新文件。

| 文件 | 内容与关联方式 |
|---|---|
| `run_info.txt` | 单次运行标识、加载参数（含 launch 覆盖）、实际生效的关键参数及坐标/单位约定 |
| `degeneracy_log.csv` | 原列顺序保留，末尾追加 `frame_id`、有效标记、`odom_imu_*`、`odom_lidar_*`、`imu_T_lidar_*` 完整位姿 |
| `keyframes.csv` | 后端接受处理的关键帧 ID、前端 frame ID、扫描结束时间、原始 LiDAR 位姿、外参、区间协方差采样信息 |
| `pose_factors.csv` | 实际添加的先验、里程计、回环因子；批次、全局因子序号、相对测量、完整 6×6 协方差及噪声状态 |
| `loop_candidates.csv` | 每个实际尝试配准的候选，初值、结果、质量、首个失败门限、verified/selected/inserted 分开记录 |
| `gravity.csv` | 每关键帧重力门控结果、有效性和采样时间、统计量、校正后 LiDAR 加速度、观测/参考方向、sigma |
| `factor_residuals.csv` | 每批优化前后所有有效因子的原始残差和白化残差平方范数；以因子序号或重力因子的关键帧 ID 关联 |
| `optimization_batches.csv` | 每个成功批次的节点数、因子数、候选数、已验证回环数，以及 `map_T_odom` |
| `optimized_poses.csv` | 每个成功批次的**全部历史节点**优化位姿，按 batch/id/frame_id/t 关联 |
| `pgo_publications.csv` | 实际发布的历史路径/地图对应批次、ROS 时间戳、地图开关和点数；前端可能跳过中间批次发布 |
| `pgo_final.csv` | 正常 stop 排空队列后的最后成功批次和计数，最后历史轨迹取该批次 |
| `pgo_errors.txt` | 仅后端处理异常时生成；存在时先检查批次是否完整，不能只看最后节点计数 |

位姿一律为 `T_parent_child`，平移单位 m，四元数顺序 `qx,qy,qz,qw`。
`odom=camera_init`，前端 body 是 IMU，PGO 节点是 LiDAR，PGO 全局系为 map。
相对测量是 `T_from_to`；回环是 `T_target_source`，即把当前 source 点变换到历史 target 系。
因子协方差按行保存，切空间顺序 `[rx,ry,rz,tx,ty,tz]`，旋转 rad、平移 m。
`noise_status=adaptive` 表示自适应协方差路径成功，可能恰好等于基线；其他值说明关闭或回退。
重力因子为二维 Unit3 残差，未使用的 `e2..e5` 写 NaN；白化残差平方范数是 GTSAM 因子代价的两倍。
优化前残差使用上一批历史估计和本批新节点初值，优化后使用本批完整估计。
`verified` 仅表示通过配准门限，`selected` 表示本帧最佳候选，只有 `inserted=1` 才实际添加回环边。
候选日志不枚举被距离、时间或 ID 间隔预筛掉的全部历史节点；预筛门限保存于运行配置。

`att_res_valid=quiet`，非 quiet 帧的旧 `att_res_*` 不作为新观测。
`z_grav` 与前端位置/重力估计同源，仅用于相关诊断。弱旋转轴需结合记录的姿态转换后判断，
不能把 IMU x 轴最弱直接称为 pitch 退化。已知场景地面水平可作为离线判据，但本次日志不增加平地约束。

逐帧日志每 20 行 flush；PGO 每批 flush，关闭时补 flush。打开或写入失败会报错并停用对应输出，
不把日志 I/O 失败当作估计失败。历史位姿和因子残差的数据量随关键帧数平方增长，
它们用于这次诊断；仅在关键帧优化时处理，不额外保存点云，也不逐帧构建另一份地图。
实际实时开销仍需由手动跑包确认。强制 kill/断电可能缺少完成标记或最后一段缓冲数据。

跑包后保留整个运行目录。结束 bag 播放后，等 PGO 处理完，再正常停止 mapper，确认有 `pgo_final.csv`。
已有的前端地图输出为 `/home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/PCD/scans.pcd`，
它在 camera_init 系，下一次运行可能覆盖，需与本次日志一起归档。
优化地图继续复用 `/pgo/map`：如需分析墙面/顶面形变，在 mapper 还存活且最后地图已发布时保存该话题的最后一条消息，
或自行录制 `/pgo/map` 与 `/pgo/path`；不要为这次诊断在代码里重复保存所有地图快照。
用 `pgo_publications.csv` 的时间戳关联地图与批次；`/pgo/odometry` 是当前前端乘最新变换，不能替代历史优化结果。

离线读前端 CSV 的例子（将运行目录替换为实际输出）：

```bash
python3 /home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/analyze_degeneracy.py \
  /home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/Log/run_<wall_us>_<pid>_<suffix>/degeneracy_log.csv --no-plot
```

## 五、跑法

离线因子图对照单独放在 `tools/offline_pgo/`，使用方法见
[offline_pgo/README.md](tools/offline_pgo/README.md)。它只读取诊断 CSV，
先逐批复现，再比较继续优化、关闭重力和调整已有重力权重；
测试在 `test/test_offline_pgo_analysis.py`，实验结果放在对应运行目录的独立子目录。
这些工具不进入主体算法、不运行 bag，也不读写 PCD。

```bash
cd ~/SLAM/fastlio_ws && cb fast_lio
```

1. **基线一致性检查（必做）**：`diagnostics_en: false` 和 `true` 各跑一遍同一个 bag，对比 `Log/pos_log.txt` 和输出 PCD，**必须逐帧完全一致**，证明诊断零侵入。
2. 跑走廊 bag，`analyze_degeneracy.py` 看 `[3]` 的低动态占比，回调三个 quiet 阈值，重跑。
3. 跑开阔场景 bag 做对照，用 `[2]` 的分位数标定 `lambda_thresh_trans` / `lambda_thresh_rot`（单段走廊数据也够，`[2]` 会自己劈两个总体）。
4. 按下表判读。

## 六、判读与下一步

| CSV 签名 | 结论 | 下一步 |
|---|---|---|
| `att_res_deg` 与 `grav_tilt_deg` 单调增长，且 `[4]` 闭环成立 | 根因 = pitch/重力漂移（最可能） | 前端加低动态重力姿态观测；后端 GTSAM 用 `Pose3AttitudeFactor` 做全局绝对姿态约束（2 自由度 roll/pitch 锚，与坡度无关） |
| `lam_t` 最弱轴沿前进方向、但 `grav_tilt` 平稳，z 却在漂 | 根因 = 平移退化经互协方差污染其他状态 | 前端各向异性 R + 温和抑制；导出协方差给后端 odometry factor |
| `ba_x` 与 `att_res_pitch` 反向同步漂移（`[5]` 里 \|corr\| > 0.7） | 经典偏置-倾角互换，滤波器在不可观方向自由游走 | 后端 `CombinedImuFactor` 联合估计偏置，比前端滤波稳健得多 |
| `n_feat` 或 `mean_res` 在漂移段异常（`[6]`） | 关联/平面拟合质量问题，**不是退化问题** | 先查 `esti_plane` 阈值与 `point_selected_surf` 筛选 |

关于回环：单向长走廊**走不回起点，回环检测本身不产生任何约束**。因子图的价值不在回环，而在 `Pose3AttitudeFactor`（给 roll/pitch 一个绝对基准，正好补上 FAST-LIO 开机后就再没有的那个基准）、`CombinedImuFactor`（联合估计偏置），以及把前端的特征值分析结果做成**各向异性的 `BetweenFactor` 噪声**——让后端知道"沿走廊方向这个里程计不可信"，而不是在前端去改 `H`。
