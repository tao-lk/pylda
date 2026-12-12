# -*- coding: utf-8 -*-
"""映射与构念得分的诊断图。"""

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


def plot_mapping(table, matrix, dims, ax=None, cmap='YlGnBu', annotate=True):
    """主题乘维度的映射矩阵热力图。"""
    plt = _plt()
    m = np.asarray(matrix, dtype=float)
    if ax is None:
        figsize = (max(4.2, 0.62 * len(dims) + 2.0), max(3.0, 0.32 * len(table) + 1.4))
        _, ax = plt.subplots(figsize=figsize)

    # 软映射的最大值常远小于 1，固定 vmax 为 1 会把所有格子压成同一片浅色
    vmax = 1.0 if float(m.max()) >= 0.999 else max(float(m.max()), 1e-9)
    # 没有命中的格子留白，才看得出哪里是空的
    masked = np.ma.masked_where(m <= 0, m)
    palette = plt.get_cmap(cmap).copy()
    palette.set_bad('white')
    im = ax.imshow(masked, aspect='auto', cmap=palette, vmin=0.0, vmax=vmax)
    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels(dims, rotation=30, ha='right', fontsize=9)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(['T%d' % i for i in table['topic']], fontsize=8)

    if annotate:
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m[i, j]
                if v > 0:
                    ax.text(j, i, '%.2f' % v if v < 1 else '1', ha='center', va='center',
                            fontsize=7, color='white' if v > 0.6 * vmax else '#333333')

    # 相邻非零格会连成一片，白色网格线把单元格边界分出来
    ax.set_xticks(np.arange(-0.5, len(dims), 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, len(table), 1.0), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.4)
    ax.tick_params(which='minor', length=0)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label('构念份额', labelpad=8)
    ax.set_xlabel('构念')
    ax.set_ylabel('主题')
    return ax


def plot_radar(scores, dims=None, labels=None, ax=None, cmap=None):
    """多案例的构念画像。

    Parameters
    ----------
    scores : array_like
        形状为案例数乘构念数，通常取 case_scores 的 mean 列。
    dims : list of str, optional
        构念名。
    labels : list of str, optional
        案例名。
    """
    plt = _plt()
    s = np.asarray(scores, dtype=float)
    if s.ndim == 1:
        s = s[None, :]
    if dims is None:
        dims = ['D%d' % (i + 1) for i in range(s.shape[1])]
    if len(dims) != s.shape[1]:
        raise ValueError('构念名数量与列数不一致')

    angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
    angles += angles[:1]

    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 5.0), subplot_kw={'polar': True})

    colors = cmap or plt.cm.tab10.colors
    for i in range(s.shape[0]):
        values = s[i].tolist()
        values += values[:1]
        name = labels[i] if labels is not None else 'case %d' % i
        ax.plot(angles, values, linewidth=1.6, label=str(name),
                color=colors[i % len(colors)])
        ax.fill(angles, values, alpha=0.10, color=colors[i % len(colors)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dims, fontsize=9)
    rmax = max(1e-9, float(np.nanmax(s))) * 1.08
    ax.set_ylim(0, rmax)
    # 只留三条参考圆，刻度数字挪到两轴之间，避免压住轴标签
    ticks = [rmax / 3.0, rmax * 2.0 / 3.0, rmax]
    ax.set_yticks(ticks)
    ax.set_yticklabels(['%.2f' % t for t in ticks], fontsize=7, color='#8A8A8A')
    ax.set_rlabel_position(90)
    ax.grid(color='#D5D5D5', linewidth=0.7)
    ax.legend(fontsize=8, frameon=False, loc='upper right', bbox_to_anchor=(1.18, 1.10))
    return ax
