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
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 3.6))
    k = table['K'].to_numpy()
    ax.plot(k, table['coherence'].to_numpy(), 'o-', color='#3B6EA5', label='一致性')
    ax.set_xlabel('主题数 K')
    ax.set_ylabel('一致性', color='#3B6EA5')
    ax.tick_params(axis='y', labelcolor='#3B6EA5')

    ax2 = ax.twinx()
    ax2.plot(k, table['perplexity'].to_numpy(), 's--', color='#C0504D', label='困惑度')
    ax2.set_ylabel('困惑度', color='#C0504D')
    ax2.tick_params(axis='y', labelcolor='#C0504D')

    if pick is not None:
        ax.axvline(int(pick), color='#888888', linestyle=':', linewidth=1)
        ax.text(int(pick), ax.get_ylim()[1], ' K=%d' % int(pick), va='top', fontsize=9,
                color='#555555')
    ax.grid(True, linestyle=':', alpha=0.4)
    return ax


def plot_quadrant(table, ax=None, label=True, colors=None):
    """重要性绩效四象限，分割点取表上的 attrs。"""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(5.0, 4.6))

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
        ax.scatter(sub['x'], sub['y'], s=64, color=palette.get(q, '#3B6EA5'),
                   edgecolors='white', linewidths=0.8, label=q, zorder=3)

    if x_cut is not None and y_cut is not None:
        ax.axvline(x_cut, color='#777777', linestyle='--', linewidth=0.9)
        ax.axhline(y_cut, color='#777777', linestyle='--', linewidth=0.9)

    if label:
        for _, row in table.iterrows():
            ax.annotate(str(row['label']), (row['x'], row['y']), xytext=(6, 5),
                        textcoords='offset points', fontsize=8)

    ax.set_xlabel(table.attrs.get('x_name', '重要性'))
    ax.set_ylabel(table.attrs.get('y_name', '绩效'))
    ax.grid(True, linestyle=':', alpha=0.4)
    ax.legend(fontsize=8, frameon=False, loc='best')
    return ax


def plot_priority(table, ax=None, topn=None, color='#3B6EA5'):
    """按综合得分排序的水平条形，最高分在上。"""
    plt = _plt()
    data = table.head(topn) if topn else table
    data = data.iloc[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, max(3.0, 0.42 * len(data) + 1.0)))
    ax.barh(data['name'].astype(str), data['score'], color=color, height=0.62)
    for yi, v in enumerate(data['score']):
        ax.text(v, yi, ' %.3f' % v, va='center', fontsize=8)
    ax.set_xlabel('综合得分')
    ax.grid(True, axis='x', linestyle=':', alpha=0.4)
    return ax
