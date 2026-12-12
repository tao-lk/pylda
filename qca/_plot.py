# -*- coding: utf-8 -*-
"""QCA 的诊断图。

XY 图看单个条件与结果的关系，对角线以上是一致性高的区域。解的图
看整体析取式对每个案例的隶属度。matplotlib 在这里才导入，qca 的
计算部分不依赖它。
"""

import numpy as np


def _plt():
    import matplotlib.pyplot as plt

    for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'WenQuanYi Zen Hei'):
        try:
            plt.rcParams['font.sans-serif'] = [name] + list(plt.rcParams['font.sans-serif'])
            break
        except Exception:
            continue
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def plot_xy(condition, outcome, ax=None, label=None, color='#3B6EA5', s=28):
    """条件与结果的 XY 散点，附一致性数值。"""
    plt = _plt()
    x = np.asarray(condition, dtype=float).ravel()
    y = np.asarray(outcome, dtype=float).ravel()
    if len(x) != len(y):
        raise ValueError('条件与结果长度不一致')

    inter = float(np.minimum(x, y).sum())
    incl = inter / float(x.sum()) if x.sum() > 0 else np.nan
    cov = inter / float(y.sum()) if y.sum() > 0 else np.nan

    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.scatter(x, y, s=s, color=color, alpha=0.75, edgecolors='white', linewidths=0.6)
    ax.plot([0, 1], [0, 1], color='#999999', linestyle='--', linewidth=0.9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(label or '条件隶属度')
    ax.set_ylabel('结果隶属度')
    ax.text(0.03, 0.95, '一致性 %.3f\n覆盖度 %.3f' % (incl, cov),
            transform=ax.transAxes, va='top', fontsize=9,
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.75))
    ax.grid(True, linestyle=':', alpha=0.4)
    return ax


def plot_solution(result, conditions, outcome, ax=None, color='#C0504D', s=30):
    """解的整体隶属度与结果的散点，附整体一致性、覆盖度与 PRI。"""
    from ._minimize import solution_membership

    plt = _plt()
    patterns = [t['pattern'] for t in result['terms']]
    membership = solution_membership(patterns, conditions)
    y = np.asarray(outcome, dtype=float)

    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.scatter(membership, y, s=s, color=color, alpha=0.75,
               edgecolors='white', linewidths=0.6)
    ax.plot([0, 1], [0, 1], color='#999999', linestyle='--', linewidth=0.9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('解隶属度')
    ax.set_ylabel('结果隶属度')
    st = result['stats']
    ax.text(0.03, 0.95, '一致性 %.3f\n覆盖度 %.3f\nPRI %.3f'
            % (st['incl'], st['cov'], st['pri']),
            transform=ax.transAxes, va='top', fontsize=9,
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.75))
    ax.grid(True, linestyle=':', alpha=0.4)
    return ax
