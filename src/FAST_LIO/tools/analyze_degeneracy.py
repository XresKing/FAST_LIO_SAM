#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析 Log/degeneracy_log.csv，回答三个问题：
  1. 走廊里塌陷的是哪几个自由度？
  2. 弓形是不是重力/pitch 漂移造成的？
  3. lambda_thresh / lambda_safe_norm 该标在哪？

只依赖 stdlib + numpy；matplotlib 可选（缺了自动退化为纯文本）。

用法:
  ./analyze_degeneracy.py                         # 默认读 ../Log/degeneracy_log.csv
  ./analyze_degeneracy.py a.csv -o out.png        # 指定输入并出图
  ./analyze_degeneracy.py a.csv --arc 20 180      # 只看弧长 20~180 m 这一段
  ./analyze_degeneracy.py a.csv b.csv             # 两次实验对照（如 acc_cov 0.1 vs 0.5）
  ./analyze_degeneracy.py a.csv --no-plot         # 纯文本，适合 ssh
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
    print('    %s建议%s: lambda_thresh 取「走廊段 lam 的 p75」与「开阔段 lam 的 p10」之间。'
          % (C['y'], C['0']))
    print('           本段 p75: lam_t %.4f / lam_r %.4f' % (pct(lt, 75), pct(lr, 75)))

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

    # 闭环判据：z_pred 由 pitch 残差积分得来，与实测 z 吻合即坐实重力漂移
    dz_real = d['z'][-1] - d['z'][0]
    dz_pred = d['z_pred'][-1] - d['z_pred'][0]
    print('    实测 dz %+.3f m   pitch 积分预测 dz_pred %+.3f m' % (dz_real, dz_pred))
    if abs(dz_real) < 0.05:
        verdict = ('%s没有明显弓形，这段数据不适合做判据%s' % (C['g'], C['0']))
    elif abs(dz_pred) < 1e-6:
        verdict = ('%s无 z_pred（低动态窗口从未触发），无法闭环%s' % (C['y'], C['0']))
    else:
        ratio = dz_pred / dz_real
        if 0.5 <= ratio <= 2.0 and dz_pred * dz_real > 0:
            verdict = ('%s%s闭环成立 (预测/实测 = %.2f)：弓形 = 重力/pitch 漂移%s'
                       % (C['B'], C['r'], ratio, C['0']))
        else:
            verdict = ('%s不吻合 (预测/实测 = %.2f)：弓形另有来源，看 [1] 的最弱轴%s'
                       % (C['y'], ratio, C['0']))
    print('    -> %s' % verdict)

    # ---------- 5. 关联度 ----------
    print('\n%s[5] 关联度 (|corr|>0.7 才有参考价值)%s' % (C['B'] + C['c'], C['0']))
    for a, b in [('dz_darc', 'att_res_pitch'), ('dz_darc', 'grav_tilt_deg'),
                 ('ba_x', 'att_res_pitch'), ('lam_t0', 'dz_darc')]:
        x, y = d[a], d[b]
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            print('    %-14s vs %-14s  n/a (无变化)' % (a, b))
            continue
        c = float(np.corrcoef(x, y)[0, 1])
        mark = C['r'] + C['B'] if abs(c) > 0.7 else ''
        print('    %-14s vs %-14s  %s%+.3f%s' % (a, b, mark, c, C['0']))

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

    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    for d in datasets:
        arc, gv = d['arc_len'], d['n_feat'] > 0
        tag = d['_name']

        for label, col in [('x', 'diag_x'), ('z', 'diag_z'),
                           ('pitch', 'diag_pitch'), ('yaw', 'diag_yaw')]:
            ax[0][0].plot(arc[gv], d[col][gv], lw=0.8, label='%s %s' % (tag, label))

        ax[0][1].plot(arc[gv], d['lam_t0'][gv], lw=0.8, label='%s lam_t' % tag)
        ax[0][1].plot(arc[gv], d['lam_r0'][gv], lw=0.8, label='%s lam_r' % tag)

        q = d['quiet'] > 0
        ax[1][0].plot(arc, d['grav_tilt_deg'], lw=1.0, label='%s grav_tilt' % tag)
        if q.sum() > 2:
            ax[1][0].plot(arc[q], d['att_res_deg'][q], '.', ms=2, label='%s att_res' % tag)

        ax[1][1].plot(arc, d['z'] - d['z'][0], lw=1.2, label='%s z (measured)' % tag)
        if np.ptp(d['z_pred']) > 1e-9:
            ax[1][1].plot(arc, d['z_pred'] - d['z_pred'][0], '--', lw=1.2,
                          label='%s z_pred (pitch integral)' % tag)

    for a, title, yl in [
            (ax[0][0], 'A_geom diagonal (observability)', 'diag_norm'),
            (ax[0][1], 'Schur-reduced min eigenvalue', 'lambda'),
            (ax[1][0], 'Gravity tilt / attitude residual', 'deg'),
            (ax[1][1], 'Bow: z vs arc length', 'dz [m]')]:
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
