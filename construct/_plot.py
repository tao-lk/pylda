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

    im = ax.imshow(m, aspect='auto', cmap=cmap, vmin=0.0, vmax=max(1.0, float(m.max())))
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
                            fontsize=7, color='white' if v > 0.6 * m.max() else '#333333')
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
    ax.set_ylim(0, max(1e-9, float(np.nanmax(s))))
    ax.legend(fontsize=8, frameon=False, loc='upper right', bbox_to_anchor=(1.18, 1.10))
    return ax
