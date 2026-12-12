# -*- coding: utf-8 -*-
"""评价层的三张诊断图。"""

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


def plot_kscan(table, ax=None, pick=None):
    """一致性曲线与困惑度曲线并排，两个量纲各占一条纵轴。"""
    plt = _plt()
    from matplotlib.ticker import MaxNLocator

    if ax is None:
        _, ax = plt.subplots(figsize=(6.8, 3.8))
    k = table['K'].to_numpy()
    ax.plot(k, table['coherence'].to_numpy(), 'o-', color='#3B6EA5', label='一致性')
    ax.set_xlabel('主题数 K')
    ax.set_ylabel('一致性', color='#3B6EA5', labelpad=10)
    ax.tick_params(axis='y', labelcolor='#3B6EA5')
    # K 是整数，刻度不能出现 5.5 这种中间值
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax2 = ax.twinx()
    ax2.plot(k, table['perplexity'].to_numpy(), 's--', color='#C0504D', label='困惑度')
    ax2.set_ylabel('困惑度', color='#C0504D', labelpad=32)
    ax2.tick_params(axis='y', labelcolor='#C0504D')

    if pick is not None:
        ax.axvline(int(pick), color='#888888', linestyle=':', linewidth=1)
        # 文本走轴坐标，避免与曲线顶端撞在一起
        ax.text(int(pick), 0.96, ' K=%d' % int(pick), transform=ax.get_xaxis_transform(),
                va='top', fontsize=9, color='#555555',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))

    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(handles, labels, fontsize=8, frameon=False, loc='lower left')
    ax.grid(True, linestyle=':', alpha=0.4)
    return ax


def plot_quadrant(table, ax=None, label=True, colors=None):
    """重要性绩效四象限，分割点取表上的 attrs。"""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(5.4, 4.8))

    x_cut = table.attrs.get('x_cut')
    y_cut = table.attrs.get('y_cut')
    x = table['x'].to_numpy()
    y = table['y'].to_numpy()

    palette = colors or {
        '继续保持': '#4C9A6A',
        '急需改进': '#C0504D',
        '低优先': '#9AA0A6',
        '过度供给': '#D9A441',
    }
    for q, sub in table.groupby('quadrant'):
        ax.scatter(sub['x'], sub['y'], s=86, color=palette.get(q, '#3B6EA5'),
                   edgecolors='white', linewidths=0.9, label=q, zorder=3)

    if x_cut is not None and y_cut is not None:
        ax.axvline(x_cut, color='#777777', linestyle='--', linewidth=0.9)
        ax.axhline(y_cut, color='#777777', linestyle='--', linewidth=0.9)

    # 四角标象限名，颜色压淡，不与数据点争视觉
    quad = [('继续保持', 0.98, 0.98, 'right', 'top'),
            ('急需改进', 0.98, 0.02, 'right', 'bottom'),
            ('低优先', 0.02, 0.02, 'left', 'bottom'),
            ('过度供给', 0.02, 0.98, 'left', 'top')]
    for name, tx, ty, ha, va in quad:
        ax.text(tx, ty, name, transform=ax.transAxes, ha=ha, va=va,
                fontsize=10, color='#B4B4B4', zorder=1)

    if label:
        rows = table.reset_index(drop=True)
        mid = float(np.nanmean(x)) if len(x) else 0.0
        for i, row in rows.iterrows():
            # 相邻点挨得近时上下交替，靠右边的点把标签放到左侧，避免出画布
            dy = 9 if i % 2 == 0 else -15
            on_right = row['x'] > mid
            ax.annotate(str(row['label']), (row['x'], row['y']),
                        xytext=(-9 if on_right else 9, dy),
                        textcoords='offset points', fontsize=8, zorder=4,
                        ha='right' if on_right else 'left',
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.65, pad=1.2))

    ax.set_xlabel(table.attrs.get('x_name', '重要性'))
    ax.set_ylabel(table.attrs.get('y_name', '绩效'))
    # 留出标签空间，点不会贴到边框
    ax.margins(x=0.18, y=0.16)
    ax.grid(True, linestyle=':', alpha=0.4)
    # 图例移到画布外，避免压住象限名与数据标签
    ax.legend(fontsize=8, frameon=False, loc='upper center',
              bbox_to_anchor=(0.5, -0.14), ncol=4)
    return ax


def plot_priority(table, ax=None, topn=None, color='#3B6EA5'):
    """按综合得分排序的水平条形，最高分在上。"""
    plt = _plt()
    data = table.head(topn) if topn else table
    data = data.iloc[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, max(3.0, 0.42 * len(data) + 1.0)))
    ax.barh(data['name'].astype(str), data['score'], color=color, height=0.62)
    span = max(float(data['score'].max()), 1e-9) if len(data) else 1.0
    for yi, v in enumerate(data['score']):
        ax.text(v + span * 0.012, yi, '%.3f' % v, va='center', fontsize=8)
    ax.set_xlabel('综合得分')
    # 末端数字要留在画布内
    ax.set_xlim(0, span * 1.12)
    ax.grid(True, axis='x', linestyle=':', alpha=0.4)
    return ax

