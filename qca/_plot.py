# -*- coding: utf-8 -*-
"""QCA 的诊断图。

XY 图看单个条件与结果的关系，对角线以上是一致性高的区域。解的图
看整体析取式对每个案例的隶属度。matplotlib 在这里才导入，qca 的
计算部分不依赖它。

两张图共用一套底图语言，读法写在图上而不是只写在文档里：
对角线以上是条件的隶属度不低于结果，也就是对一致性有贡献的案例；
0.5 是模糊集的交叉点，两条 0.5 参考线把画布切成四块，四个角各
标注一块区域的含义。
"""

import numpy as np


def _plt():
    import matplotlib.pyplot as plt

    from .. import _style

    _style.ensure_minus()
    return plt


def _sizes(fontsize=None):
    base = 10.0 if fontsize is None else float(fontsize)
    return {
        'title': base, 'axis': base - 1.0, 'tick': base - 2.0,
        'zone': base - 2.5, 'box': base - 1.5, 'legend': base - 2.5,
    }


def _frame(ax, xlab, ylab, lang=None, style=None, fontsize=None, zones=True):
    """两张图共用的底图：一致区阴影、对角线、0.5 参考线与四角注记。"""
    from .. import _style

    conf = _style.colors(style)
    sz = _sizes(fontsize)
    fp = lambda s, w='normal': _style.font(s, w, lang=lang)  # noqa: E731

    # 一致区：y 不小于 x，即 min(x,y)=x，条件隶属度被完整兑现
    ax.fill_between([0, 1], [0, 1], [1, 1], color=conf['categorical'][0], alpha=0.10,
                    zorder=0)
    ax.plot([0, 1], [0, 1], color=conf['muted'], linestyle='--', linewidth=1.0,
            zorder=2, label='y = x')
    ax.axhline(0.5, color=conf['grid'], linestyle=':', linewidth=0.9, zorder=1)
    ax.axvline(0.5, color=conf['grid'], linestyle=':', linewidth=0.9, zorder=1)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(xlab, fontproperties=fp(sz['axis']), color=conf['muted'])
    ax.set_ylabel(ylab, fontproperties=fp(sz['axis']), color=conf['muted'])
    ax.tick_params(labelsize=sz['tick'], colors=conf['muted'])

    texts = []
    if zones:
        # 区域注记压得很淡，只作路标，不与数据抢视线；贴角放，给散点让出中间。
        # 白底不透明度压在半透之间，文字既压在虚线上也能读，又不遮散点
        veil = dict(facecolor='white', edgecolor='none', alpha=0.72, pad=1.6)
        texts.append(ax.text(0.06, 0.62, _style.t('qca.zone_low', lang), ha='left',
                             fontproperties=fp(sz['zone']), color=conf['muted'],
                             va='center', zorder=4, bbox=veil))
        texts.append(ax.text(0.94, 0.30, _style.t('qca.zone_high', lang), ha='right',
                             fontproperties=fp(sz['zone']), color=conf['muted'],
                             va='center', zorder=4, bbox=veil))
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(conf['spine'])
        ax.spines[side].set_linewidth(0.8)
    return texts


def _box(ax, text, xy, lang=None, style=None, fontsize=None, ha='left', va='top'):
    """白底信息框，压住散点也不影响读数的位置。"""
    from .. import _style

    conf = _style.colors(style)
    sz = _sizes(fontsize)
    return ax.text(xy[0], xy[1], text, transform=ax.transAxes, va=va, ha=ha,
                   fontproperties=_style.font(sz['box'], lang=lang), linespacing=1.5,
                   color=conf['ink'],
                   bbox=dict(facecolor='white', edgecolor=conf['spine'], linewidth=0.7,
                             boxstyle='round,pad=0.45', alpha=0.92), zorder=6)


def plot_xy(condition, outcome, ax=None, label=None, color=None, s=28,
            quadrants=True, lang=None, style=None, fontsize=None,
            figsize=(4.8, 3.9), dpi=None, stats=True, ylabel=None):
    """条件与结果的 XY 散点，附一致性、覆盖度与读图要素。

    Parameters
    ----------
    condition, outcome : array_like
        一维隶属度，取值 0 到 1。
    label : str, optional
        横轴标题，通常写条件名。
    ylabel : str, optional
        纵轴标题，缺省取主题文案。
    quadrants : bool
        是否画四角注记。图很小或嵌在多面板里时可以关掉。
    stats : bool
        是否把一致性与覆盖度写进标题。
    lang, style, fontsize, figsize, dpi
        出图语言与样式覆盖，缺省取全局主题。
    """
    from .. import _style

    plt = _plt()
    conf = _style.colors(style)
    sz = _sizes(fontsize)
    _style.cfg(lang=lang)
    fp = lambda s_, w='normal': _style.font(s_, w, lang=lang)  # noqa: E731
    color = color or conf['categorical'][3]

    x = np.asarray(condition, dtype=float).ravel()
    y = np.asarray(outcome, dtype=float).ravel()
    if len(x) != len(y):
        raise ValueError('条件与结果长度不一致')

    inter = float(np.minimum(x, y).sum())
    incl = inter / float(x.sum()) if x.sum() > 0 else np.nan
    cov = inter / float(y.sum()) if y.sum() > 0 else np.nan

    # 一致区内的案例数，直接回答「有多少案例支持这个条件」
    above = int((y >= x).sum())
    hi_x = int((x >= 0.5).sum())
    hi_both = int(((x >= 0.5) & (y >= 0.5)).sum())

    if ax is None:
        # 宽高比放宽一档：一致性差的案例都挤在两条 0.5 线外侧的低值区，
        # 方图上下两角长期空着，扁一些反而把点摊开
        _, ax = plt.subplots(figsize=figsize)
    _frame(ax, label or _style.t('qca.cond_mem', lang),
           ylabel or _style.t('qca.out_mem', lang), lang=lang, style=style,
           fontsize=fontsize, zones=quadrants)

    ax.scatter(x, y, s=s, color=color, alpha=0.80, edgecolors='white',
               linewidths=0.6, zorder=3)

    # 统计量写到坐标区上方的标题行里。四面板时画布本来就小，左上角的
    # 白底信息框会压掉 x 接近 0 那一列的点，而零点在模糊集里很常见
    if stats:
        ax.set_title(_style.t('qca.xy_title', lang, incl, cov, above, len(x), hi_x,
                              hi_both),
                     fontproperties=fp(sz['title'], 'bold'), linespacing=1.45,
                     color=conf['ink'], pad=8)
    if dpi:
        ax.figure.set_dpi(dpi)
    return ax


def plot_solution(result, conditions, outcome, ax=None, color=None, s=30,
                  list_terms=True, terms_max=4, lang=None, style=None,
                  fontsize=None, figsize=(5.6, 3.6), dpi=None, labels=True):
    """解的整体隶属度与结果的散点，附一致性、覆盖度、PRI 与解项清单。

    Parameters
    ----------
    result : dict
        ``minimize`` 的返回值。
    conditions, outcome : DataFrame 与数组
        与 ``minimize`` 同源，用于重算解隶属度。
    list_terms : bool
        是否在右下角列出解项。项数超过 ``terms_max`` 时只列前几项。
    labels : bool
        是否画图例。
    lang, style, fontsize, figsize, dpi
        出图语言与样式覆盖，缺省取全局主题。
    """
    from .. import _style
    from ._minimize import solution_membership

    plt = _plt()
    conf = _style.colors(style)
    sz = _sizes(fontsize)
    _style.cfg(lang=lang)
    fp = lambda s_, w='normal': _style.font(s_, w, lang=lang)  # noqa: E731
    color = color or conf['categorical'][2]

    terms = result['terms']
    patterns = [t['pattern'] for t in terms]
    membership = solution_membership(patterns, conditions)
    y = np.asarray(outcome, dtype=float)

    own_ax = ax is None
    if own_ax:
        _, ax = plt.subplots(figsize=figsize)
    _frame(ax, _style.t('qca.sol_mem', lang), _style.t('qca.out_mem', lang),
           lang=lang, style=style, fontsize=fontsize)

    covered = membership >= 0.5
    ax.scatter(membership[~covered], y[~covered], s=s, facecolors='white',
               edgecolors=color, linewidths=0.9, alpha=0.9, zorder=3,
               label=_style.t('qca.mem_lo', lang))
    ax.scatter(membership[covered], y[covered], s=s, color=color, alpha=0.80,
               edgecolors='white', linewidths=0.6, zorder=3,
               label=_style.t('qca.mem_hi', lang))

    # 统计量并入标题而不放图内：解隶属度常在低值一侧密集，左上角放信息框
    # 会压掉 x 接近 0 那一列的点，而零点在模糊集里很常见
    st = result['stats']
    kind = result.get('solution_type', '') or 'free'
    label = _style.t('qca.type.%s' % kind, lang) if _style.has(
        'qca.type.%s' % kind) else _style.t('qca.type.free', lang)
    ax.set_title('%s\n%s' % (_style.t('qca.sol_title', lang, label, len(terms),
                                      int(covered.sum()), len(y)),
                             _style.t('qca.info_inline', lang, st['incl'], st['cov'],
                                      st['pri'])),
                 fontproperties=fp(sz['title'], 'bold'), color=conf['ink'],
                 pad=10, linespacing=1.5)

    if list_terms and terms:
        # 解项清单挪到坐标区下方：模式串是变长的，压在画布内会盖住右下角
        # 的散点与区域注记，放在图外一行一项反而读得快
        lines = [_style.t('qca.terms_head', lang)]
        for t_ in terms[:terms_max]:
            lines.append(_style.t('qca.term_line', lang, t_['pattern'],
                                  t_.get('incl', float('nan')),
                                  t_.get('cov', float('nan'))))
        if len(terms) > terms_max:
            lines.append(_style.t('qca.more', lang, len(terms) - terms_max))
        ax.text(0.0, -0.28, '\n'.join(lines), transform=ax.transAxes, va='top',
                ha='left', fontproperties=_style.font(sz['box'], lang=lang),
                linespacing=1.55, color=conf['ink'], clip_on=False)
        if own_ax:
            ax.figure.subplots_adjust(bottom=0.44)

    if labels:
        # 图例放在坐标区右下方，避开左上角的低一致性区提示文字
        ax.legend(prop=fp(sz['legend']), frameon=False, loc='upper right',
                  bbox_to_anchor=(0.99, -0.16), ncol=1,
                  handletextpad=0.4, borderaxespad=0.0)
    if dpi:
        ax.figure.set_dpi(dpi)
    return ax
