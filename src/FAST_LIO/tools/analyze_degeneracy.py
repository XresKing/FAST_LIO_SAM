#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析 Log/degeneracy_log.csv，回答三个问题：
  1. 走廊里塌陷的是哪几个自由度？
  2. 弓形是不是重力/pitch 漂移造成的？
  3. lambda_thresh_trans / lambda_thresh_rot 该标在哪？

只依赖 stdlib + numpy；matplotlib 可选（缺了自动退化为纯文本）。

CSV 里没有 x/y，只有 z 和 arc_len，所以航向投影算不出来。若 CSV 没有 z_grav 列
（旧数据），脚本会去读同目录的 mat_pre.txt 补出位置，见 load_mat_pre()。

用法:
  ./analyze_degeneracy.py                         # 默认读 ../Log/degeneracy_log.csv
  ./analyze_degeneracy.py a.csv -o out.png        # 指定输入并出图
  ./analyze_degeneracy.py a.csv --arc 20 180      # 只看弧长 20~180 m 这一段
  ./analyze_degeneracy.py a.csv b.csv             # 两次实验对照（如 acc_cov 0.1 vs 0.5）
  ./analyze_degeneracy.py a.csv --no-plot         # 纯文本，适合 ssh
  ./analyze_degeneracy.py a.csv --mat-pre p.txt   # 显式指定 mat_pre.txt
"""

import argparse
import csv
import os
import sys

import numpy as np

C = {
    'r': '\033[31m', 'g': '\033[32m', 'y': '\033[33m',
    'b': '\033[34m', 'm': '\033[35m', 'c': '\033[36m',
    'B': '\033[1m',  '0': '\033[0m',
}
if not sys.stdout.isatty():
    C = {k: '' for k in C}


def load(path):
    """CSV -> {列名: np.ndarray}。空文件或只有表头时返回 None。"""
    with open(path, newline='') as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        print('%s[!] %s 没有数据行%s' % (C['r'], path, C['0']))
        return None
    head, body = rows[0], rows[1:]
    arr = np.array([[float(v) for v in r] for r in body if len(r) == len(head)])
    d = {name: arr[:, i] for i, name in enumerate(head)}
    d['_n'] = len(arr)
    d['_name'] = os.path.basename(path)
    return d


def clip_arc(d, lo, hi):
    m = (d['arc_len'] >= lo) & (d['arc_len'] <= hi)
    if m.sum() < 5:
        print('%s[!] arc 区间内只有 %d 帧，忽略该过滤%s' % (C['y'], m.sum(), C['0']))
        return d
    out = {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    out['_n'] = int(m.sum())
    out['_name'] = d['_name']
    return out


def fit_slope(x, y):
    """最小二乘斜率 + R^2。点数不足或 x 无变化时返回 (0, 0)。"""
    if len(x) < 3 or np.ptp(x) < 1e-9:
        return 0.0, 0.0
    k, b = np.polyfit(x, y, 1)
    resid = y - (k * x + b)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - np.sum(resid ** 2) / ss_tot if ss_tot > 1e-12 else 0.0
    return k, r2


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else 0.0


BIN_ARC = 10.0          # 轨迹类相关性一律在这个尺度上做，逐帧比较会被噪声淹没


def bin_mean(arc, y, width=BIN_ARC):
    """按弧长分箱取均值。返回 (箱左边界, 均值)。"""
    b = np.floor(arc / width).astype(int)
    ks = np.unique(b)
    return ks * width, np.array([y[b == k].mean() for k in ks])


def bin_delta(arc, cum, width=BIN_ARC):
    """按弧长分箱取累积量的增量（箱内末值 - 首值）。"""
    b = np.floor(arc / width).astype(int)
    ks = np.unique(b)
    out = []
    for k in ks:
        v = cum[b == k]
        out.append(v[-1] - v[0])
    return ks * width, np.array(out)


def corr(x, y):
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def weak_axis(d, kind):
    """弱特征向量的主导轴序号 (0/1/2 = x/y/z)。kind: 't' 或 'r'。"""
    v = np.abs(np.stack([d['v%s_%s' % (kind, c)] for c in ('x', 'y', 'z')], axis=1))
    return np.argmax(v, axis=1)


def split_thresh(deg, ok):
    """在「退化总体 deg」与「正常总体 ok」之间挑分界阈值。

    取使 (deg 被命中率 - ok 被误报率) 最大的那个候选值（Youden's J）。
    两个总体重叠严重时得分会很低，这本身就是「该自由度没退化」的信号，
    比硬套「p75 与 p10 的中点」靠谱。返回 (阈值, 可分性得分 0~1)。
    """
    cand = np.unique(np.percentile(np.concatenate([deg, ok]), np.arange(1, 100)))
    if not len(cand):
        return 0.0, 0.0
    j = np.array([(deg < c).mean() - (ok < c).mean() for c in cand])
    i = int(np.argmax(j))
    return float(cand[i]), float(j[i])


def load_mat_pre(path, d):
    """用 mat_pre.txt 补出 CSV 缺失的 x/y，算出重力倾角能解释的那部分 dz。

    机体在真实水平地面上移动时，位移 d 应当垂直于真重力，所以估计器里出现的
    dz 全部来自重力估计的倾斜：dz_grav = (dx*gx + dy*gy) / (-gz)。
    这个见证量每帧都有效，不像 z_pred 那样依赖低动态窗口。

    mat_pre 列（见 laserMapping.cpp 的 fout_pre）：
        [0] t-first_lidar_time  [4:7] pos  [19:22] ba  [22:25] grav
    成功时把 z_grav / dz_grav_darc / pos_x / pos_y 挂进 d，失败返回 False。
    """
    try:
        a = np.loadtxt(path)
    except Exception as e:                                   # 文件损坏/为空
        print('%s[!] mat_pre 读取失败 (%s)%s' % (C['y'], e, C['0']))
        return False
    if a.ndim != 2 or a.shape[1] < 25 or len(a) < 3:
        print('%s[!] mat_pre 格式不符 (需要 >=25 列)%s' % (C['y'], C['0']))
        return False

    pos, grav = a[:, 4:7], a[:, 22:25]
    dp = np.diff(pos, axis=0)
    gz = np.where(np.abs(grav[:-1, 2]) > 1e-6, -grav[:-1, 2], 1e-6)
    dz_grav = (dp[:, 0] * grav[:-1, 0] + dp[:, 1] * grav[:-1, 1]) / gz
    darc = np.hypot(dp[:, 0], dp[:, 1])
    z_grav = np.concatenate([[0.0], np.cumsum(dz_grav)])
    # 逐帧斜率；静止帧 d_arc≈0 会放大噪声，置 0 交给分箱处理
    slope = np.concatenate([[0.0], np.where(darc > 1e-3, dz_grav / np.maximum(darc, 1e-9), 0.0)])

    # 与 CSV 对齐：行数一致就按序号，否则按相对时间最近邻
    if len(a) == d['_n']:
        idx = np.arange(d['_n'])
    else:
        tm, tc = a[:, 0] - a[0, 0], d['t'] - d['t'][0]
        idx = np.clip(np.searchsorted(tm, tc), 0, len(a) - 1)
        print('%s[i] mat_pre %d 行 / CSV %d 行，按时间对齐%s'
              % (C['y'], len(a), d['_n'], C['0']))

    d['z_grav'] = z_grav[idx]
    d['dz_grav_darc'] = slope[idx]
    d['pos_x'], d['pos_y'] = pos[idx, 0], pos[idx, 1]
    return True


def report(d):
    n = d['_n']
    t = d['t'] - d['t'][0]
    gv = d['n_feat'] > 0            # 几何列有效的帧
    arc = d['arc_len']

    print('\n%s%s===== %s =====%s' % (C['B'], C['c'], d['_name'], C['0']))
    print('帧数 %d | 时长 %.1f s | 弧长 %.1f m | 几何有效帧 %.1f%%'
          % (n, t[-1] - t[0], arc[-1] - arc[0], 100.0 * gv.mean()))

    # ---------- 1. 几何：哪个自由度塌了 ----------
    print('\n%s[1] 几何观测度 (A_geom 对角线，越小越弱)%s' % (C['B'] + C['c'], C['0']))
    axes = [('x(前)', 'diag_x'), ('y(左)', 'diag_y'), ('z(上)', 'diag_z'),
            ('roll', 'diag_roll'), ('pitch', 'diag_pitch'), ('yaw', 'diag_yaw')]
    med = {}
    for label, col in axes:
        v = d[col][gv]
        med[label] = np.median(v)
        print('    %-7s 中位 %.4f   p10 %.4f   p90 %.4f' % (label, med[label], pct(v, 10), pct(v, 90)))
    weak = min(med, key=med.get)
    print('    -> 最弱轴: %s%s%s (中位 %.4f，为最强轴的 %.1f%%)'
          % (C['r'] + C['B'], weak, C['0'], med[weak], 100.0 * med[weak] / max(med.values())))

    # Schur 约简后的最小特征值：这才是标定 lambda_thresh 的依据
    lt, lr = d['lam_t0'][gv], d['lam_r0'][gv]
    print('\n%s[2] Schur 约简最小特征值 (标定 lambda_thresh 用)%s' % (C['B'] + C['c'], C['0']))
    print('    lam_t  p5 %.4f  p50 %.4f  p95 %.4f' % (pct(lt, 5), pct(lt, 50), pct(lt, 95)))
    print('    lam_r  p5 %.4f  p50 %.4f  p95 %.4f' % (pct(lr, 5), pct(lr, 50), pct(lr, 95)))
    print('    退化命中率: trans %.1f%%  rot %.1f%%'
          % (100.0 * d['degen_trans'][gv].mean(), 100.0 * d['degen_rot'][gv].mean()))

    # 弱轴分布：C++ 里的方向门控写死了某一个轴，选错就永远不触发
    ax_t, ax_r = weak_axis(d, 't')[gv], weak_axis(d, 'r')[gv]
    for nm, ax in (('弱平移轴', ax_t), ('弱旋转轴', ax_r)):
        frac = [100.0 * (ax == k).mean() for k in (0, 1, 2)]
        dom = int(np.argmax(frac))
        print('    %s分布  x %.1f%%  y %.1f%%  z %.1f%%  -> 主导 %s%s%s'
              % (nm, frac[0], frac[1], frac[2], C['B'] + C['r'], 'xyz'[dom], C['0']))
    print('    %s-> C++ 的方向门控应当卡在这两个主导轴上%s' % (C['y'], C['0']))

    # 走廊型 / 开阔型两个总体分开标定：混在一起的分位数没有意义
    corridor = gv & (np.abs(d['vr_x']) > 0.85)
    openish = gv & ~corridor
    if corridor.sum() >= 20 and openish.sum() >= 20:
        print('    %-10s %5s  %-24s %-24s' % ('', '帧数', 'lam_t p10/p50/p75', 'lam_r p10/p50/p75'))
        for nm, m in (('走廊型', corridor), ('开阔型', openish)):
            a_, b_ = d['lam_t0'][m], d['lam_r0'][m]
            print('    %-10s %5d  %6.4f %6.4f %6.4f      %6.4f %6.4f %6.4f'
                  % (nm, m.sum(), pct(a_, 10), pct(a_, 50), pct(a_, 75),
                     pct(b_, 10), pct(b_, 50), pct(b_, 75)))
        for nm, col, vcol, pname in (('平移', 'lam_t0', 'vt_x', 'lambda_thresh_trans'),
                                     ('旋转', 'lam_r0', 'vr_x', 'lambda_thresh_rot')):
            sep = (pct(d[col][openish], 50) / max(pct(d[col][corridor], 50), 1e-9))
            thr, sco = split_thresh(d[col][corridor], d[col][openish])
            gate = np.abs(d[vcol]) > 0.85
            hit = 100.0 * ((d[col] < thr) & gate)[gv].mean()
            if sep < 2.0:
                print('    %s 分离度仅 %.1fx -> %s该自由度没有明显退化，不建议开标志%s'
                      % (nm, sep, C['y'], C['0']))
            else:
                cons = pct(d[col][corridor], 75)
                hit_c = 100.0 * ((d[col] < cons) & gate)[gv].mean()
                print('    %s 分离度 %s%.1fx%s -> %s %.4f (可分性 %.2f，配 |v_x|>0.85 命中 %.1f%%)'
                      % (nm, C['B'] + C['r'], sep, C['0'], pname, thr, sco, hit))
                print('        保守取值 %.4f (走廊段 p75，命中 %.1f%%)，只想在最差的'
                      '那几段报警就用它' % (cons, hit_c))
    else:
        print('    %s[!] 走廊型/开阔型样本不足，无法分段标定（本段可能全程同一场景）%s'
              % (C['y'], C['0']))

    # ---------- 3. 重力见证 ----------
    q = d['quiet'] > 0
    print('\n%s[3] 重力/姿态见证%s' % (C['B'] + C['m'], C['0']))
    print('    低动态窗口占比 %.1f%% (%d 帧)' % (100.0 * q.mean(), q.sum()))
    if q.sum() < 5:
        print('    %s[!] 窗口太少，att_res 不可信。放宽 acc_quiet_thresh / acc_std_thresh / '
              'gyr_quiet_thresh 重跑%s' % (C['y'], C['0']))
        print('        实测 acc 均值 %.2f±%.2f，gyr 上界中位 %.3f'
              % (d['acc_mean'].mean(), d['acc_std'].mean(), np.median(d['gyr_max'])))
    else:
        k_att, r2_att = fit_slope(arc[q], d['att_res_deg'][q])
        print('    att_res_deg  起 %.3f  终 %.3f  对弧长斜率 %+.4f deg/m (R2=%.2f)'
              % (d['att_res_deg'][q][0], d['att_res_deg'][q][-1], k_att, r2_att))
        k_p, _ = fit_slope(arc[q], d['att_res_pitch'][q])
        print('    att_res_pitch 斜率 %+.4f deg/m -> 100 m 累计 %+.2f deg' % (k_p, 100 * k_p))

    # grav_tilt 每帧都有效，不依赖低动态窗口
    k_tilt, r2_tilt = fit_slope(arc, d['grav_tilt_deg'])
    print('    grav_tilt_deg 起 %.3f  终 %.3f  斜率 %+.5f deg/m (R2=%.2f)'
          % (d['grav_tilt_deg'][0], d['grav_tilt_deg'][-1], k_tilt, r2_tilt))

    print('    ba 漂移 [%+.4f %+.4f %+.4f] -> [%+.4f %+.4f %+.4f]'
          % (d['ba_x'][0], d['ba_y'][0], d['ba_z'][0],
             d['ba_x'][-1], d['ba_y'][-1], d['ba_z'][-1]))
    print('    bg 漂移 [%+.5f %+.5f %+.5f] -> [%+.5f %+.5f %+.5f]'
          % (d['bg_x'][0], d['bg_y'][0], d['bg_z'][0],
             d['bg_x'][-1], d['bg_y'][-1], d['bg_z'][-1]))

    # ---------- 4. 弓形本体 + 闭环验证 ----------
    print('\n%s[4] 轨迹弓形%s' % (C['B'] + C['b'], C['0']))
    k_z, r2_z = fit_slope(arc, d['z'])
    print('    z 总变化 %+.3f m / 弧长 %.1f m，整体斜率 %+.5f (R2=%.2f)'
          % (d['z'][-1] - d['z'][0], arc[-1] - arc[0], k_z, r2_z))
    print('    dz/darc 滑窗  最小 %+.5f  中位 %+.5f  最大 %+.5f'
          % (d['dz_darc'].min(), np.median(d['dz_darc']), d['dz_darc'].max()))

    # 闭环判据：重力倾角在航向上的投影积分 z_grav，与实测 z 对比
    dz_real = d['z'][-1] - d['z'][0]
    has_g = 'z_grav' in d
    if not has_g:
        print('    %s[!] 无 z_grav（CSV 缺列且 mat_pre.txt 不可用），闭环判据跳过%s'
              % (C['y'], C['0']))
        print('        旧的 pitch 积分 z_pred %+.3f m 仅作参考，它在非静止帧 hold 住'
              '陈旧残差继续积分，量级不可信' % (d['z_pred'][-1] - d['z_pred'][0]))
    else:
        dz_grav = d['z_grav'][-1] - d['z_grav'][0]
        _, bz = bin_delta(arc, d['z'])
        _, bg_ = bin_delta(arc, d['z_grav'])
        c_bin = corr(bz, bg_)
        print('    实测 dz %+.3f m   重力倾角可解释 dz_grav %+.3f m' % (dz_real, dz_grav))
        print('    %.0f m 分箱相关性 corr(dz, dz_grav) = %s%+.3f%s'
              % (BIN_ARC, C['B'] if c_bin and abs(c_bin) > 0.7 else '',
                 c_bin if c_bin is not None else float('nan'), C['0']))
        ratio = dz_grav / dz_real if abs(dz_real) > 1e-6 else float('inf')
        if abs(dz_real) < 0.05:
            verdict = '%s没有明显弓形，这段数据不适合做判据%s' % (C['g'], C['0'])
        elif c_bin is None or abs(c_bin) < 0.5:
            verdict = ('%s相关性低 (%.2f)：弓形不是重力倾斜造成的，看 [1] 的最弱轴%s'
                       % (C['y'], c_bin if c_bin is not None else 0.0, C['0']))
        elif 0.5 <= ratio <= 2.0:
            verdict = ('%s%s闭环成立 (可解释/实测 = %.2f)：弓形 = 重力倾斜%s'
                       % (C['B'], C['r'], ratio, C['0']))
        else:
            # 形状对得上但总量对不上 = 重力估计中途被重新分配过
            verdict = ('%s%s相关性高 (%.2f) 但量级不吻合 (可解释/实测 = %.2f)：'
                       '重力估计中途发生过重分配，去看 [5] 的 ba<->grav 耦合%s'
                       % (C['B'], C['r'], c_bin, ratio, C['0']))
        print('    -> %s' % verdict)

    # ---------- 5. 关联度 ----------
    print('\n%s[5] 关联度 (|corr|>0.7 才有参考价值)%s' % (C['B'] + C['c'], C['0']))
    print('    %s-- ba <-> 重力耦合 (逐帧) --%s' % (C['m'], C['0']))
    ba_h = np.hypot(d['ba_x'], d['ba_y'])
    pairs = [('ba_x', d['ba_x'], 'grav_x', d['grav_x']),
             ('ba_y', d['ba_y'], 'grav_y', d['grav_y']),
             ('|ba_h|', ba_h, 'grav_tilt_deg', d['grav_tilt_deg'])]
    if has_g:
        # 轨迹类一律分箱：同一对量逐帧会被噪声淹没（实测 0.37 vs 分箱 0.83）
        _, b_dz = bin_delta(arc, d['z'])
        _, b_dzg = bin_delta(arc, d['z_grav'])
        _, b_arc = bin_delta(arc, arc)
        # 与 C++ 的 dz_darc（10 m 滑窗 OLS 斜率）同尺度，才比得出相关性
        b_slope = b_dzg / np.maximum(b_arc, 1e-6)
        _, b_dzdarc = bin_mean(arc, d['dz_darc'])
        _, b_lamr = bin_mean(arc, d['lam_r0'])
        traj = [('dz', b_dz, 'dz_grav', b_dzg),
                ('dz_darc', b_dzdarc, '倾角航向投影斜率', b_slope),
                ('lam_r0', b_lamr, '|dz_darc|', np.abs(b_dzdarc))]
    else:
        traj = []

    for na, x, nb, y in pairs:
        c = corr(x, y)
        mark = C['r'] + C['B'] if c is not None and abs(c) > 0.7 else ''
        print('    %-14s vs %-16s %s%s%s'
              % (na, nb, mark, '%+.3f' % c if c is not None else 'n/a (无变化)', C['0']))
    if traj:
        print('    %s-- 轨迹 (%.0f m 分箱) --%s' % (C['m'], BIN_ARC, C['0']))
        for na, x, nb, y in traj:
            c = corr(x, y)
            mark = C['r'] + C['B'] if c is not None and abs(c) > 0.7 else ''
            print('    %-14s vs %-16s %s%s%s'
                  % (na, nb, mark, '%+.3f' % c if c is not None else 'n/a (无变化)', C['0']))

    # 重力重分配事件：掉头/转弯让 ba<->倾角 重新可观，滤波器会一次性把误差倒过去。
    # 这个过程跨几十米，逐箱差分看不出来，要在滑窗上找最大净变化。
    bx, bt = bin_mean(arc, d['grav_tilt_deg'])
    W = int(round(50.0 / BIN_ARC))
    if len(bt) > W:
        net = bt[W:] - bt[:-W]
        i = int(np.argmax(np.abs(net)))
        if abs(net[i]) > 0.2:
            lo, hi = bx[i], bx[i + W] + BIN_ARC
            m0 = (arc >= lo) & (arc < lo + BIN_ARC)
            m1 = (arc >= bx[i + W]) & (arc < hi)
            print('    %s最大重力重分配%s: 弧长 %.0f~%.0f m，倾角 %.2f -> %.2f deg (%+.2f)'
                  % (C['B'] + C['r'], C['0'], lo, hi, bt[i], bt[i + W], net[i]))
            if m0.any() and m1.any():
                print('        同期 ba [%+.3f %+.3f %+.3f] -> [%+.3f %+.3f %+.3f]  '
                      '(此消彼长 = 二者不可分)'
                      % (d['ba_x'][m0].mean(), d['ba_y'][m0].mean(), d['ba_z'][m0].mean(),
                         d['ba_x'][m1].mean(), d['ba_y'][m1].mean(), d['ba_z'][m1].mean()))
    ba_pk = float(np.linalg.norm(np.stack([d['ba_x'], d['ba_y'], d['ba_z']], axis=1), axis=1).max())
    print('    |ba| 峰值 %.3f m/s2 (等效倾角 %.2f deg)'
          % (ba_pk, np.degrees(np.arcsin(min(1.0, ba_pk / 9.81)))))

    print('\n%s[6] 质量自检%s' % (C['B'] + C['c'], C['0']))
    print('    n_feat 中位 %d (最小 %d)   mean_res 中位 %.4f (p95 %.4f)'
          % (np.median(d['n_feat'][gv]), d['n_feat'][gv].min() if gv.any() else 0,
             np.median(d['mean_res'][gv]), pct(d['mean_res'][gv], 95)))
    print('    L_char 中位 %.2f m   cond_norm 中位 %.0f (p95 %.0f)'
          % (np.median(d['L_char'][gv]), np.median(d['cond_norm'][gv]), pct(d['cond_norm'][gv], 95)))
    if gv.any() and pct(d['mean_res'][gv], 95) > 0.2:
        print('    %s[!] mean_res 偏大，先怀疑平面拟合/关联质量，而不是退化%s' % (C['y'], C['0']))


def plot(datasets, out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('\n%s[!] 无 matplotlib，跳过出图%s' % (C['y'], C['0']))
        return

    fig, ax = plt.subplots(3, 2, figsize=(15, 13))
    ax_ba = ax[2][0].twinx()
    for d in datasets:
        arc, gv = d['arc_len'], d['n_feat'] > 0
        tag = d['_name']

        # roll 往往就是走廊里最弱的那一轴，必须画出来
        for label, col in [('x', 'diag_x'), ('z', 'diag_z'), ('roll', 'diag_roll'),
                           ('pitch', 'diag_pitch'), ('yaw', 'diag_yaw')]:
            ax[0][0].plot(arc[gv], d[col][gv], lw=0.8, label='%s %s' % (tag, label))

        ax[0][1].plot(arc[gv], d['lam_t0'][gv], lw=0.8, label='%s lam_t' % tag)
        ax[0][1].plot(arc[gv], d['lam_r0'][gv], lw=0.8, label='%s lam_r' % tag)

        q = d['quiet'] > 0
        ax[1][0].plot(arc, d['grav_tilt_deg'], lw=1.0, label='%s grav_tilt' % tag)
        if q.sum() > 2:
            ax[1][0].plot(arc[q], d['att_res_deg'][q], '.', ms=2, label='%s att_res' % tag)

        ax[1][1].plot(arc, d['z'] - d['z'][0], lw=1.4, label='%s z (measured)' % tag)
        if 'z_grav' in d:
            ax[1][1].plot(arc, d['z_grav'] - d['z_grav'][0], lw=1.4,
                          label='%s z_grav (gravity tilt)' % tag)
        if np.ptp(d['z_pred']) > 1e-9:
            ax[1][1].plot(arc, d['z_pred'] - d['z_pred'][0], ':', lw=1.0, alpha=0.6,
                          label='%s z_pred (pitch integral, unreliable)' % tag)

        # ba 与重力水平分量此消彼长 = 二者在匀速直线段不可分
        ax[2][0].plot(arc, d['grav_x'], lw=1.0, label='%s grav_x' % tag)
        ax[2][0].plot(arc, d['grav_y'], lw=1.0, label='%s grav_y' % tag)
        ax_ba.plot(arc, d['ba_x'], '--', lw=1.0, color='tab:red', label='%s ba_x' % tag)
        ax_ba.plot(arc, d['ba_y'], '--', lw=1.0, color='tab:purple', label='%s ba_y' % tag)

        # 弱特征向量与前进轴的对齐程度：C++ 方向门控卡的就是这个
        ax[2][1].plot(arc[gv], np.abs(d['vt_x'][gv]), lw=0.7, label='%s |vt_x|' % tag)
        ax[2][1].plot(arc[gv], np.abs(d['vr_x'][gv]), lw=0.7, label='%s |vr_x|' % tag)
    ax[2][1].axhline(0.85, color='k', ls='--', lw=1.0, label='gate 0.85')

    ax_ba.set_ylabel('ba [m/s2]')
    ax_ba.legend(fontsize=7, loc='lower right')

    for a, title, yl in [
            (ax[0][0], 'A_geom diagonal (observability)', 'diag_norm'),
            (ax[0][1], 'Schur-reduced min eigenvalue', 'lambda'),
            (ax[1][0], 'Gravity tilt / attitude residual', 'deg'),
            (ax[1][1], 'Bow: measured z vs gravity-explained z', 'dz [m]'),
            (ax[2][0], 'Accel bias <-> gravity handover', 'grav horiz [m/s2]'),
            (ax[2][1], 'Weak eigenvector alignment with forward axis', '|v_x|')]:
        a.set_title(title)
        a.set_xlabel('arc_len [m]')
        a.set_ylabel(yl)
        a.grid(alpha=0.3)
        a.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(out, dpi=110)
    print('\n%s[图] %s%s' % (C['g'], out, C['0']))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description='FAST-LIO 退化诊断 CSV 分析')
    ap.add_argument('csv', nargs='*',
                    default=[os.path.join(here, '..', 'Log', 'degeneracy_log.csv')],
                    help='一个或多个 CSV，多个则并排对照')
    ap.add_argument('-o', '--out', default='degeneracy_report.png')
    ap.add_argument('--arc', nargs=2, type=float, metavar=('LO', 'HI'),
                    help='只分析该弧长区间 [m]')
    ap.add_argument('--mat-pre', metavar='PATH',
                    help='mat_pre.txt 路径，用来补出 CSV 缺失的 x/y。'
                         '默认取每个 CSV 同目录下的 mat_pre.txt；CSV 已有 z_grav 列时忽略')
    ap.add_argument('--no-plot', action='store_true')
    a = ap.parse_args()

    datasets = []
    for p in a.csv:
        if not os.path.exists(p):
            print('%s[!] 找不到 %s%s' % (C['r'], p, C['0']))
            continue
        d = load(p)
        if d is None:
            continue
        # z_grav 优先用 C++ 写的列；旧 CSV 没有就从 mat_pre.txt 现算
        if 'z_grav' not in d:
            mp = a.mat_pre or os.path.join(os.path.dirname(os.path.abspath(p)), 'mat_pre.txt')
            if os.path.exists(mp):
                if load_mat_pre(mp, d):
                    print('%s[i] %s: z_grav 由 %s 现算%s'
                          % (C['g'], d['_name'], os.path.basename(mp), C['0']))
            else:
                print('%s[!] %s 无 z_grav 列，且找不到 %s%s' % (C['y'], d['_name'], mp, C['0']))
        if a.arc:
            d = clip_arc(d, a.arc[0], a.arc[1])
        datasets.append(d)
        report(d)

    if not datasets:
        sys.exit(1)
    if not a.no_plot:
        plot(datasets, a.out)


if __name__ == '__main__':
    main()
