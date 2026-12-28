# -*- coding: utf-8 -*-
"""评价层的三张诊断图。

语言、字号、配色统一走 :mod:`pylda._style`。这里不再改 rcParams 字体，
改全局会波及同一进程里的其他图。
"""

import numpy as np

from .. import _style

# 象限名与文案键的对应，英文出图时按这张表换字
_QUAD_KEY = {'继续保持': 'assess.keep', '急需改进': 'assess.improve',
             '低优先': 'assess.low', '过度供给': 'assess.over'}


def _plt():
    import matplotlib.pyplot as plt

    plt.rcParams['axes.unicode_minus'] = False
    return plt


def _size(fontsize=None):
    base = 9.0 if fontsize is None else float(fontsize)
    return {'base': base, 'axis': base, 'tick': base * 0.88,
            'annot': base * 0.88, 'legend': base * 0.88,
            'quad': base * 1.12, 'title': base * 1.26}


def _quad_name(name, lang=None):
    key = _QUAD_KEY.get(str(name))
    return _style.t(key, lang) if key else str(name)


def _axis_name(value, key, lang=None):
    """轴名取值顺序：英文出图不用中文名，中文出图优先用表上带来的名字。"""
    if _style.lang_of(lang) == 'zh':
        return value or _style.t(key, lang)
    if value and str(value).isascii():
        return str(value)
    return _style.t(key, lang)


def plot_kscan(table, ax=None, pick=None, lang=None, style=None,
               fontsize=None, figsize=None, dpi=None):
    """一致性曲线与困惑度曲线上下分栏，共用主题数横轴。

    两个量的单位和量级不同，共用一条纵轴会失真，左右双纵轴又会让两条
    曲线的交叉位置随轴范围任意变化。默认画成上下两个共享横轴的面板；
    传入现成 ax 时仍在该轴上兼容旧画法，不改变外部拼版。

    Parameters
    ----------
    table : DataFrame
        :func:`k_scan` 的返回值。
    ax : matplotlib Axes, optional
    pick : int, optional
        标出选定的主题数。
    lang : {'zh', 'en'}, optional
    style : str, optional
    fontsize : float, optional
        基准字号。
    figsize : tuple, optional
    dpi : float, optional
        输出分辨率，缺省取全局主题值。
    """
    plt = _plt()
    from matplotlib.ticker import MaxNLocator

    conf = _style.colors(style)
    sz = _size(fontsize)
    c1, c2 = conf['categorical'][0], conf['categorical'][3]
    k = table['K'].to_numpy()

    if ax is None:
        _, (ax, ax_p) = plt.subplots(
            2, 1, sharex=True, figsize=figsize or (6.8, 4.9),
            dpi=dpi or _style.cfg()['dpi'],
            gridspec_kw={'height_ratios': [1.15, 1.0], 'hspace': 0.12})
        ax.plot(k, table['coherence'].to_numpy(), 'o-', color=c1,
                linewidth=conf['line_w'], markersize=4.8)
        ax.set_ylabel(_style.t('assess.coherence', lang),
                      fontproperties=_style.font(sz['axis']))
        ax_p.plot(k, table['perplexity'].to_numpy(), 's--', color=c2,
                  linewidth=conf['line_w'], markersize=4.8)
        ax_p.set_ylabel(_style.t('assess.perplexity', lang),
                        fontproperties=_style.font(sz['axis']))
        ax_p.set_xlabel(_style.t('assess.k_axis', lang),
                        fontproperties=_style.font(sz['axis']))
        ax_p.xaxis.set_major_locator(MaxNLocator(integer=True))
        if pick is not None:
            for axis in (ax, ax_p):
                axis.axvline(int(pick), color=conf['muted'],
                             linestyle=(0, (2, 2)), linewidth=1)
            ax.text(int(pick), 0.96, ' K=%d' % int(pick),
                    transform=ax.get_xaxis_transform(), va='top',
                    fontsize=sz['annot'], color=conf['ink'],
                    fontproperties=_style.font(sz['annot']),
                    bbox=dict(facecolor=conf['panel'], edgecolor='none', alpha=0.82))
        for axis in (ax, ax_p):
            for lab in list(axis.get_xticklabels()) + list(axis.get_yticklabels()):
                lab.set_fontproperties(_style.font(sz['tick']))
            axis.grid(True, linestyle=(0, (1, 3)), alpha=0.45, color=conf['faint'])
            _style.decorate(axis, style, grid=False)
        # 上图不重复写 K 刻度值，横轴语义由下方面板一次说明
        ax.tick_params(axis='x', labelbottom=False)
        ax._pylda_perplexity_ax = ax_p
        return ax

    ax.plot(k, table['coherence'].to_numpy(), 'o-', color=c1, linewidth=conf['line_w'],
            markersize=4.5, label=_style.t('assess.coherence', lang))
    ax.set_xlabel(_style.t('assess.k_axis', lang), fontproperties=_style.font(sz['axis']))
    ax.set_ylabel(_style.t('assess.coherence', lang), color=c1, labelpad=10,
                  fontproperties=_style.font(sz['axis']))
    ax.tick_params(axis='y', labelcolor=c1)
    # K 是整数，刻度不能出现 5.5 这种中间值
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax2 = ax.twinx()
    ax2.plot(k, table['perplexity'].to_numpy(), 's--', color=c2,
             linewidth=conf['line_w'], markersize=4.5,
             label=_style.t('assess.perplexity', lang))
    ax2.set_ylabel(_style.t('assess.perplexity', lang), color=c2, labelpad=32,
                   fontproperties=_style.font(sz['axis']))
    ax2.tick_params(axis='y', labelcolor=c2)

    if pick is not None:
        ax.axvline(int(pick), color=conf['muted'], linestyle=(0, (2, 2)), linewidth=1)
        # 文本走轴坐标，避免与曲线顶端撞在一起
        ax.text(int(pick), 0.96, ' K=%d' % int(pick),
                transform=ax.get_xaxis_transform(), va='top',
                fontsize=sz['annot'], color=conf['ink'],
                fontproperties=_style.font(sz['annot']),
                bbox=dict(facecolor=conf['panel'], edgecolor='none', alpha=0.82))

    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(handles, labels, prop=_style.font(sz['legend']), frameon=False,
              loc='lower left')
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + \
            list(ax2.get_yticklabels()):
        lab.set_fontproperties(_style.font(sz['tick']))
    ax.grid(True, linestyle=(0, (1, 3)), alpha=0.45, color=conf['faint'])
    _style.decorate(ax, style, grid=False)
    return ax


def _quadrant_labels(ax, rows, x_cut, size=8):
    """点标签逐个落位，取第一个不压点、不压邻居、不出轴框的位置。

    每个点先试朝所在侧外放，再试朝内、朝上、朝下；五个位置都冲突才压在
    最上层用白底遮住，标签再密也不会串到别人的点上。
    按行号统一左右交替会出事：右半区点的字向左伸，落到左半区点头上，
    图上看不出错位但会把点读错。
    """
    if not len(rows):
        return
    from matplotlib.transforms import Bbox

    mid = x_cut if x_cut is not None else float(np.nanmean(rows['x']))
    span = float(np.nanmax(rows['y']) - np.nanmin(rows['y']))
    band = 0.06 * span if np.isfinite(span) else 0.0

    fig = ax.figure
    renderer = None
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
    except Exception:
        # 取不到 renderer 时退回无碰撞检查的放法，图照样出得来
        renderer = None

    pts = ax.transData.transform(rows[['x', 'y']].to_numpy(dtype=float))
    ax_box = ax.get_window_extent(renderer=renderer) if renderer is not None else None
    taken = []

    def penalty(box):
        # 越界最丑，压点次之，标签互压再次；按罚分挑，点挤到没法避让时也取最轻的
        # 判压点时给点留三个像素的记号半径，贴着边框也算压住
        s = 0
        if ax_box is not None and (box.x0 < ax_box.x0 - 1 or box.x1 > ax_box.x1 + 1
                                   or box.y0 < ax_box.y0 - 1 or box.y1 > ax_box.y1 + 1):
            s += 100
        for px, py in pts:
            if box.x0 - 3 <= px <= box.x1 + 3 and box.y0 - 3 <= py <= box.y1 + 3:
                s += 8
        for other in taken:
            if other.overlaps(box):
                s += 4
        return s

    # 偏移量按字号等比缩放，字号越大字越宽，靠得太近会压回自己的点
    k = max(float(size), 1.0) / 8.0
    for side in (True, False):
        sub = rows[rows['x'] >= mid] if side else rows[rows['x'] < mid]
        prev_y = None
        alt = False
        for _, row in sub.sort_values('y').iterrows():
            near = prev_y is not None and abs(row['y'] - prev_y) <= band
            alt = (not alt) if near else False
            prev_y = row['y']
            out = int(round(9 * k)) if side else -int(round(9 * k))
            toward = 'left' if side else 'right'
            away = 'right' if side else 'left'
            # 相邻点上下交替时只是调整优先顺序，正负方向都要保留候选。
            # 只给一个方向会在点密集处把标签推到邻居标签上，白底也盖不住错位。
            up_first = 7 if not alt else -13
            down_first = -13 if not alt else 7
            cands = [(out, int(round(up_first * k)), toward),
                     (-out, int(round(up_first * k)), away),
                     (out, int(round(down_first * k)), toward),
                     (-out, int(round(down_first * k)), away),
                     (0, int(round(12 * k)), 'center'),
                     (0, int(round(-16 * k)), 'center'),
                     (out, int(round(22 * k)), toward),
                     (-out, int(round(22 * k)), away),
                     (out, int(round(-26 * k)), toward),
                     (-out, int(round(-26 * k)), away),
                     (0, int(round(27 * k)), 'center'),
                     (0, int(round(-32 * k)), 'center'),
                     (out, int(round(36 * k)), toward),
                     (-out, int(round(36 * k)), away),
                     (out, int(round(-40 * k)), toward),
                     (-out, int(round(-40 * k)), away)]
            hit = None
            best_cost = None
            best_box = None
            for dx, dy, ha in cands:
                ann = ax.annotate(str(row['label']), (row['x'], row['y']),
                                  xytext=(dx, dy), textcoords='offset points',
                                  fontsize=size, zorder=4, ha=ha,
                                  fontproperties=_style.font(size),
                                  bbox=dict(facecolor='white', edgecolor='none',
                                            alpha=0.7, pad=1.2))
                if renderer is None:
                    hit = ann
                    break
                # 未重排画布时 Annotation 的包围盒按估算给，比实际小一圈，
                # 直接拿它判碰撞会放过实际压点的位置。这里先排一次再量
                fig.canvas.draw()
                box = ann.get_window_extent(renderer=fig.canvas.get_renderer())
                cost = penalty(box)
                if hit is None or cost < best_cost:
                    if hit is not None:
                        hit.remove()
                    hit, best_cost, best_box = ann, cost, box
                else:
                    ann.remove()
                if cost == 0:
                    break
            if best_box is not None:
                # 两个标签只隔一两像素时视觉上仍会连成一句话，已占位置
                # 向外扩三像素再参与碰撞判断，给相邻标签留出明确空隙
                taken.append(Bbox.from_extents(best_box.x0 - 3, best_box.y0 - 3,
                                               best_box.x1 + 3, best_box.y1 + 3))
            if hit is not None and best_cost:
                # 所有候选都有代价时压在最上层，白底盖住底下的点，至少不串位
                hit.set_zorder(6)


def _leader():
    """标签与点之间的细引线。"""
    return dict(arrowstyle='-', color='#BDBDBD', lw=0.6, shrinkA=0.0, shrinkB=2.5)


def plot_quadrant(table, ax=None, label=True, colors=None, lang=None, style=None,
                  fontsize=None, figsize=None, grid=False, dpi=None):
    """重要性绩效四象限，分割点取表上的 attrs。

    Parameters
    ----------
    table : DataFrame
        :func:`ipa` 的返回值。
    ax : matplotlib Axes, optional
    label : bool
        是否标数据点名称。点密集时按候选位置避让，见 :func:`_quadrant_labels`。
    colors : dict, optional
        象限名到颜色的映射，缺省按配色方案取。
    lang : {'zh', 'en'}, optional
    style : str, optional
    fontsize : float, optional
    figsize : tuple, optional
    grid : bool
        是否画网格，缺省关掉，四象限图有两条分割线，再加网格线会碎。
    dpi : float, optional
        输出分辨率，缺省取全局主题值。
    """
    plt = _plt()
    conf = _style.colors(style)
    sz = _size(fontsize)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize or (5.4, 4.8),
                             dpi=dpi or _style.cfg()['dpi'])

    x_cut = table.attrs.get('x_cut')
    y_cut = table.attrs.get('y_cut')

    palette = colors or {
        '继续保持': conf['categorical'][0],
        '急需改进': conf['categorical'][3],
        '低优先': conf['muted'],
        '过度供给': conf['categorical'][1],
    }
    # 颜色与标记同时编码象限，灰度打印或色觉异常时仍能靠形状区分
    marks = {'继续保持': 'o', '急需改进': 'v', '低优先': 's', '过度供给': '^'}
    for q, sub in table.groupby('quadrant'):
        ax.scatter(sub['x'], sub['y'], s=86, color=palette.get(q, conf['categorical'][0]),
                   marker=marks.get(q, 'o'),
                   edgecolors='white', linewidths=0.9,
                   label=_quad_name(q, lang), zorder=3)

    if x_cut is not None and y_cut is not None:
        ax.axvline(x_cut, color=conf['muted'], linestyle=(0, (4, 3)), linewidth=0.9,
                   zorder=1)
        ax.axhline(y_cut, color=conf['muted'], linestyle=(0, (4, 3)), linewidth=0.9,
                   zorder=1)

    # 四角标象限名，颜色压淡，不与数据点争视觉
    quad = [('继续保持', 0.98, 0.98, 'right', 'top'),
            ('急需改进', 0.98, 0.02, 'right', 'bottom'),
            ('低优先', 0.02, 0.02, 'left', 'bottom'),
            ('过度供给', 0.02, 0.98, 'left', 'top')]
    for name, tx, ty, ha, va in quad:
        ax.text(tx, ty, _quad_name(name, lang), transform=ax.transAxes, ha=ha, va=va,
                fontsize=sz['quad'], color=conf['faint'], zorder=1,
                fontproperties=_style.font(sz['quad']))

    # 先留出标签空间再排标签；顺序反过来时，右上方标签会因为贴到旧轴框
    # 被所有候选位置判越界，最后只能压住相邻标签
    ax.margins(x=0.18, y=0.16)
    if label:
        _quadrant_labels(ax, table.reset_index(drop=True), x_cut, size=sz['annot'])

    ax.set_xlabel(_axis_name(table.attrs.get('x_name'), 'assess.importance', lang),
                  fontproperties=_style.font(sz['axis']))
    ax.set_ylabel(_axis_name(table.attrs.get('y_name'), 'assess.performance', lang),
                  fontproperties=_style.font(sz['axis']))
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lab.set_fontproperties(_style.font(sz['tick']))
    if grid:
        ax.grid(True, linestyle=(0, (1, 3)), alpha=0.45, color=conf['faint'])
    # 图例移到画布外，避免压住象限名与数据标签
    ax.legend(prop=_style.font(sz['legend']), frameon=False, loc='upper center',
              bbox_to_anchor=(0.5, -0.14), ncol=4)
    _style.decorate(ax, style, grid=grid, spines=('top', 'right'))
    return ax


def plot_priority(table, ax=None, topn=None, color=None, lang=None, style=None,
                  fontsize=None, figsize=None, fmt='%.3f', dpi=None):
    """按综合得分排序的水平条形，最高分在上。

    Parameters
    ----------
    table : DataFrame
        :func:`ipa` 的返回值。
    ax : matplotlib Axes, optional
    topn : int, optional
        只画前若干项。
    color : str, optional
        条色，缺省取当前配色首色。
    fmt : str
        条末数值格式。
    dpi : float, optional
        输出分辨率，缺省取全局主题值。
    """
    plt = _plt()
    conf = _style.colors(style)
    sz = _size(fontsize)
    color = color or conf['categorical'][3]
    data = table.head(topn) if topn else table
    data = data.iloc[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=figsize or
                             (6.4, max(3.0, 0.42 * len(data) + 1.0)),
                             dpi=dpi or _style.cfg()['dpi'])
    ax.barh(data['name'].astype(str), data['score'], color=color, height=0.62,
            edgecolor='none', zorder=3)
    span = max(float(data['score'].max()), 1e-9) if len(data) else 1.0
    for yi, v in enumerate(data['score']):
        ax.text(v + span * 0.012, yi, fmt % v, va='center', fontsize=sz['annot'],
                fontproperties=_style.font(sz['annot']), color=conf['ink'])
    ax.set_xlabel(_style.t('assess.composite', lang),
                  fontproperties=_style.font(sz['axis']))
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lab.set_fontproperties(_style.font(sz['tick']))
    # 末端数字要留在画布内
    ax.set_xlim(0, span * 1.12)
    _style.decorate(ax, style, grid=False, spines=('top', 'right'))
    return ax

