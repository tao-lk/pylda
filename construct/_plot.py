# -*- coding: utf-8 -*-
"""映射与构念得分的诊断图。"""

import numpy as np

from .._draw import matrix_text_color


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
    # 全格上色：逐格标数之后，零格所在的白块会被误读成缺测，
    # 统一按色阶铺满才能看清映射矩阵本身的形状
    im = ax.imshow(m, aspect='auto', cmap=plt.get_cmap(cmap), vmin=0.0, vmax=vmax)
    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels(dims, rotation=30, ha='right', fontsize=9)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(['T%d' % i for i in table['topic']], fontsize=8)

    if annotate:
        cm = plt.get_cmap(cmap)
        # 每格都写数，包括未命中的 0.00：留白只说明映射稀疏，看不出
        # 到底是零还是漏画，逐格标数才能读出哪几列整体偏弱
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m[i, j]
                ax.text(j, i, '%.2f' % v if v < 0.999 else '1.00',
                        ha='center', va='center', fontsize=7,
                        color=matrix_text_color(cm, v, 0.0, vmax))

    # 整块铺色后没有留白分隔，浅灰网格线把单元格边界重新分出来
    ax.set_xticks(np.arange(-0.5, len(dims), 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, len(table), 1.0), minor=True)
    ax.grid(which='minor', color='#FFFFFF', linewidth=1.2)
    ax.tick_params(which='minor', length=0)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label('构念份额', labelpad=8)
    ax.set_xlabel('构念')
    ax.set_ylabel('主题')
    return ax


def _wrap_label(text, width=7):
    """长构念名折行，六维以上标签在圆周上挤作一团。"""
    s = str(text)
    if len(s) <= width:
        return s
    return '\n'.join(s[i:i + width] for i in range(0, len(s), width))


def plot_radar(scores, dims=None, labels=None, ax=None, cmap=None,
               label_width=7, rpad=1.22):
    """多案例的构念画像。

    Parameters
    ----------
    scores : array_like
        形状为案例数乘构念数，通常取 case_scores 的 mean 列。
    dims : list of str, optional
        构念名。
    labels : list of str, optional
        案例名。
    label_width : int
        构念名每行字数，超过就折行。中文按字计，六个维度时建议 6 到 8。
    rpad : float
        半径上限相对数据最大值的倍数。留白不够时标签会压在外圈上。

    Notes
    -----
    指标本身的量纲不会变，这里只是把半径上限放大到数据最大值之上，
    让刻度标签与构念名落在空白区。刻度值仍按数据最大值取。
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

    own_ax = ax is None
    if own_ax:
        side = max(5.6, 0.58 * len(dims) + 3.8)
        _, ax = plt.subplots(figsize=(side, side * 0.94),
                             subplot_kw={'polar': True})

    colors = cmap or plt.cm.tab10.colors
    for i in range(s.shape[0]):
        values = s[i].tolist()
        values += values[:1]
        name = labels[i] if labels is not None else 'case %d' % i
        ax.plot(angles, values, linewidth=1.6, label=str(name),
                color=colors[i % len(colors)])
        ax.fill(angles, values, alpha=0.10, color=colors[i % len(colors)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([_wrap_label(d, label_width) for d in dims], fontsize=9)
    # 圆周外再留一段空白，标签与外圈脱离接触
    ax.tick_params(axis='x', pad=12)

    top = max(1e-9, float(np.nanmax(s)))
    ax.set_ylim(0, top * float(rpad))
    # 刻度落在数据范围内，不跟着留白一起放大，否则读数与曲线对不上
    ticks = [top / 3.0, top * 2.0 / 3.0, top]
    ax.set_yticks(ticks)
    ax.set_yticklabels(['%.2f' % t for t in ticks], fontsize=7, color='#8A8A8A')
    ax.set_rlabel_position(90)
    ax.grid(color='#D5D5D5', linewidth=0.7)
    # 极坐标默认那道黑外框比参考圆重得多，会抢走曲线，压成浅灰
    try:
        ax.spines['polar'].set_color('#C8C8C8')
        ax.spines['polar'].set_linewidth(0.9)
    except KeyError:
        pass
    ax.legend(fontsize=8, frameon=False, loc='lower center',
              bbox_to_anchor=(0.5, -0.16), ncol=min(3, max(1, s.shape[0])))
    if own_ax:
        # 图例在框外，须给底部让位；polar 不支持 tight_layout 的自动收缩
        ax.figure.subplots_adjust(left=0.16, right=0.84, top=0.94, bottom=0.16)
    return ax
