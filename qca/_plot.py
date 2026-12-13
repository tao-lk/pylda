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

    for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'WenQuanYi Zen Hei'):
        try:
            plt.rcParams['font.sans-serif'] = [name] + list(plt.rcParams['font.sans-serif'])
            break
        except Exception:
            continue
    plt.rcParams['axes.unicode_minus'] = False
    return plt


CONCORD = '#2E6B4F'      # 一致区，绿
CONCORD_FILL = '#EAF3E7'
DISCORD = '#B0553F'      # 不一致，红
GRID = '#D8D8D8'

# 解类型的中文名，图上写中文，不把 API 里的英文键直接摆在标题里
_TYPE_CN = {'complex': '复杂解', 'intermediate': '中间解',
            'parsimonious': '简约解'}


def _frame(ax, xlab, ylab):
    """两张图共用的底图：一致区阴影、对角线、0.5 参考线与四角注记。"""
    # 一致区：y 不小于 x，即 min(x,y)=x，条件隶属度被完整兑现
    ax.fill_between([0, 1], [0, 1], [1, 1], color=CONCORD_FILL, zorder=0)
    ax.plot([0, 1], [0, 1], color='#8C8C8C', linestyle='--', linewidth=1.0,
            zorder=2, label='y = x')
    ax.axhline(0.5, color=GRID, linestyle=':', linewidth=0.9, zorder=1)
    ax.axvline(0.5, color=GRID, linestyle=':', linewidth=0.9, zorder=1)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(xlab, fontsize=9)
    ax.set_ylabel(ylab, fontsize=9)
    ax.tick_params(labelsize=8)

    # 区域注记压得很淡，只作路标，不与数据抢视线；贴角放，给散点让出中间
    small = dict(fontsize=7.5, color='#9A9A9A', va='center')
    ax.text(0.06, 0.62, '条件低于结果\n拉低一致性', ha='left', **small)
    ax.text(0.94, 0.30, '条件高于结果\n未被结果兑现', ha='right', **small)
    ax.text(0.5, 0.5, '0.5', fontsize=7.5, color='#9A9A9A',
            ha='center', va='center',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.2))


def _stat_box(ax, lines, xy=(0.035, 0.965)):
    """左上角的信息框，白底半透明，压住散点也不影响读数的位置。"""
    ax.text(xy[0], xy[1], '\n'.join(lines), transform=ax.transAxes,
            va='top', ha='left', fontsize=8.5, linespacing=1.5,
            bbox=dict(facecolor='white', edgecolor='#DADADA', linewidth=0.7,
                      boxstyle='round,pad=0.45', alpha=0.92), zorder=6)


def plot_xy(condition, outcome, ax=None, label=None, color='#3B6EA5', s=28,
            quadrants=True):
    """条件与结果的 XY 散点，附一致性、覆盖度与读图要素。

    Parameters
    ----------
    condition, outcome : array_like
        一维隶属度，取值 0 到 1。
    label : str, optional
        横轴标题，通常写条件名。
    quadrants : bool
        是否画四角注记。图很小或嵌在多面板里时可以关掉。
    """
    plt = _plt()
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
        _, ax = plt.subplots(figsize=(4.8, 3.9))
    _frame(ax, label or '条件隶属度', '结果隶属度')
    if not quadrants:
        for t in list(ax.texts):
            if '条件低于结果' in t.get_text() or '条件高于结果' in t.get_text():
                t.set_visible(False)

    ax.scatter(x, y, s=s, color=color, alpha=0.80, edgecolors='white',
               linewidths=0.6, zorder=3)

    # 统计量写到坐标区上方的标题行里。四面板时画布本来就小，左上角的
    # 白底信息框会压掉 x 接近 0 那一列的点，而零点在模糊集里很常见
    ax.set_title('一致性 %.3f　覆盖度 %.3f\n一致区 %d/%d 例　条件高 %d 例，结果高 %d 例'
                 % (incl, cov, above, len(x), hi_x, hi_both),
                 fontsize=10.0, linespacing=1.45, color='#333333')
    return ax


def plot_solution(result, conditions, outcome, ax=None, color='#C0504D', s=30,
                  list_terms=True, terms_max=4):
    """解的整体隶属度与结果的散点，附一致性、覆盖度、PRI 与解项清单。

    Parameters
    ----------
    result : dict
        ``minimize`` 的返回值。
    conditions, outcome : DataFrame 与数组
        与 ``minimize`` 同源，用于重算解隶属度。
    list_terms : bool
        是否在右下角列出解项。项数超过 ``terms_max`` 时只列前几项。
    """
    from ._minimize import solution_membership

    plt = _plt()
    terms = result['terms']
    patterns = [t['pattern'] for t in terms]
    membership = solution_membership(patterns, conditions)
    y = np.asarray(outcome, dtype=float)

    if ax is None:
        _, ax = plt.subplots(figsize=(5.6, 3.6))
    _frame(ax, '解隶属度', '结果隶属度')

    covered = membership >= 0.5
    ax.scatter(membership[~covered], y[~covered], s=s, facecolors='white',
               edgecolors=color, linewidths=0.9, alpha=0.9, zorder=3,
               label='解隶属 < 0.5')
    ax.scatter(membership[covered], y[covered], s=s, color=color, alpha=0.80,
               edgecolors='white', linewidths=0.6, zorder=3,
               label='解隶属 ≥ 0.5')

    st = result['stats']
    overall = '整体一致性 %.3f\n整体覆盖度 %.3f\nPRI %.3f' % (
        st['incl'], st['cov'], st['pri'])
    ax.text(0.035, 0.965, overall, transform=ax.transAxes, va='top', ha='left',
            fontsize=8.5, linespacing=1.5,
            bbox=dict(facecolor='white', edgecolor='#DADADA', linewidth=0.7,
                      boxstyle='round,pad=0.45', alpha=0.92), zorder=6)

    label = _TYPE_CN.get(result.get('solution_type'), result.get('solution_type', '解'))
    ax.set_title('%s：%d 个解项，覆盖 %d/%d 例，解隶属不低于 0.5'
                 % (label, len(terms), int(covered.sum()), len(y)), fontsize=9.5)

    if list_terms and terms:
        # 一个解项一行，不按列对齐：模式串是变长的，中文表头又难与
        # 等宽列对齐，逐行写反而读得快
        lines = []
        for t in terms[:terms_max]:
            lines.append('%s　一致性 %.2f，覆盖 %.2f'
                         % (t['pattern'], t.get('incl', float('nan')),
                            t.get('cov', float('nan'))))
        if len(terms) > terms_max:
            lines.append('另有 %d 项未列' % (len(terms) - terms_max))
        ax.text(0.975, 0.04, '模式串按条件顺序，1 存在 0 缺席 - 无关\n' + '\n'.join(lines),
                transform=ax.transAxes, va='bottom', ha='right', fontsize=7.5,
                linespacing=1.6,
                bbox=dict(facecolor='white', edgecolor='#DADADA', linewidth=0.7,
                          boxstyle='round,pad=0.4', alpha=0.92), zorder=6)

    ax.legend(fontsize=7.5, frameon=False, loc='upper right',
              bbox_to_anchor=(1.0, 0.99))
    return ax
