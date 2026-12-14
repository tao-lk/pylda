# -*- coding: utf-8 -*-
"""PMC的四张图：曲面、得分热力图、指数条形图、三法对比。

与其他分析包保持同一套约定：传入 ax 就画在给定轴上，不新建 figure，
不调 show，不写文件，不改 rcParams。字体用 FontProperties 逐次传入，
因为 qca 那边把 sans-serif 写进了全局，两套包同一次会话里先后出图会互
相覆盖，谁后调用谁生效，同一份代码换台机器中文就成方块。

曲面固定画九格，格内写分值，字色跟着底色走。色阶以 0.5 为中点做双向
映射，否则「一半提及」在色带上不落在中间，看图的人会误以为偏高。
"""

import numpy as np

from .._draw import annotate_cells
from ._index import grade

_CJK = ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC',
        'WenQuanYi Zen Hei', 'PingFang SC', 'Heiti SC')

# 分级配色，与 grade 的四个标签对应
GRADE_COLOR = {'perfect': '#2E6B4F', 'good': '#6A9A5B',
               'acceptable': '#C9A227', 'low': '#B0553F', '未分级': '#9A9A9A'}


def _font(size=10, weight='normal'):
    from matplotlib.font_manager import FontProperties, findfont

    for name in _CJK:
        try:
            findfont(FontProperties(family=name), fallback_to_default=False)
            return FontProperties(family=name, size=size, weight=weight)
        except Exception:
            continue
    return FontProperties(size=size, weight=weight)


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _canvas(ax, figsize):
    plt = _plt()
    if ax is None:
        return plt.subplots(figsize=figsize)
    return ax.figure, ax


def plot_surface(scores, doc=None, order=None, ax=None, cmap='RdBu_r',
                 annotate=True, cbar=True, title=None, figsize=(4.6, 4.2)):
    """画单个文档的3×3曲面。

    行从上到下是第三行到第一行，即 X7 到 X9 在上、X1 到 X3 在下，与矩阵
    书写习惯一致。格内写分值，格下写维度编号与名称，看图不必回头翻表。

    Parameters
    ----------
    scores : DataFrame
        得分表。
    doc : str, optional
        文档编号。缺省取第一份；多份时显式指定，否则容易看错对象。
    order : list of str
        九维顺序，按列填充。跨批次必须给。
    ax : matplotlib Axes, optional
        给定则画在该轴。
    cmap : str
        色阶，默认双向红蓝，0.5 为中性色。
    annotate : bool
        是否在格内写数值。
    cbar : bool
        是否画色条。
    title : str, optional
    figsize : tuple, optional

    Returns
    -------
    (figure, axes)
    """
    from ._surface import surface

    res = surface(scores, order=order)
    docs = res['doc_ids']
    if not docs:
        raise ValueError('得分表为空')
    target = 0 if doc is None else docs.index(str(doc))
    grid = res['grid'][target]

    names = {}
    if hasattr(scores, 'columns') and 'dim_name' in scores.columns:
        names = dict(zip(scores['dim_id'], scores['dim_name']))

    fig, ax = _canvas(ax, figsize)
    shown = grid[::-1, :]
    im = ax.imshow(shown, cmap=cmap, vmin=0.0, vmax=1.0, aspect='equal')

    if annotate:
        annotate_cells(ax, shown, im.cmap, 0.0, 1.0, fmt='{:.2f}', fontsize=10,
                       skip=lambda v: not np.isfinite(v))

    dims = res['order']
    for j in range(3):
        for i in range(3):
            dim = dims[j * 3 + i]
            name = names.get(dim, '')
            label = '%s\n%s' % (dim, name) if name else dim
            ax.text(j, i - 0.40, label, ha='center', va='top', fontsize=6.5,
                    color='#555555', fontproperties=_font(6.5), clip_on=False)

    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(['列一', '列二', '列三'], fontproperties=_font(8))
    ax.set_yticklabels(['行三', '行二', '行一'], fontproperties=_font(8))
    for spine in ax.spines.values():
        spine.set_color('#CCCCCC')

    head = title if title is not None else 'PMC曲面 %s' % docs[target]
    ax.set_title(head, fontproperties=_font(11, 'bold'), pad=10)
    if cbar:
        cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
        cb.ax.tick_params(labelsize=7)
        cb.set_label('一级得分', fontproperties=_font(7.5))
    return fig, ax


def plot_scores(scores, order=None, ax=None, cmap='RdBu_r', annotate=True,
                title=None, figsize=None):
    """文档乘维度的得分热力图，一次看全样本。

    单份曲面适合讲一个案例，讲一批政策要看这张。行按指数降序排，高低一
    眼分开；列按给定维度顺序，不排序，因为维度顺序本身携带理论含义。
    """
    table = scores.copy() if hasattr(scores, 'copy') else scores
    dims = list(order) if order else list(dict.fromkeys(table['dim_id'].tolist()))
    wide = table.pivot_table(index='doc_id', columns='dim_id', values='score',
                             aggfunc='first').reindex(columns=dims)
    total = wide.sum(axis=1, min_count=1)
    wide = wide.loc[total.sort_values(ascending=False).index]

    height = max(2.4, 0.32 * len(wide) + 1.2)
    fig, ax = _canvas(ax, figsize or (4.6, height))

    arr = wide.to_numpy(dtype=float)
    im = ax.imshow(arr, cmap=cmap, vmin=0.0, vmax=1.0, aspect='auto')
    if annotate:
        annotate_cells(ax, arr, im.cmap, 0.0, 1.0, fmt='{:.2f}', fontsize=7,
                       skip=lambda v: not np.isfinite(v))

    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels(dims, fontproperties=_font(8))
    ax.set_yticks(range(len(wide)))
    ax.set_yticklabels([str(d) for d in wide.index], fontproperties=_font(7.5))
    ax.set_xlabel('一级变量', fontproperties=_font(9))
    ax.set_ylabel('文档', fontproperties=_font(9))
    ax.set_title(title or '一级得分', fontproperties=_font(11, 'bold'), pad=8)
    for spine in ax.spines.values():
        spine.set_color('#DDDDDD')
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    return fig, ax


def plot_pmc(index, ax=None, annotate=True, title=None, figsize=None, ref=None):
    """指数条形图，条按分级着色。

    条形从0起，不从最小值起，截断起点会把微小差异画成巨大落差。三档阈
    值画成参考线，读图不必拿尺子量。
    """
    frame = index if 'grade' in getattr(index, 'columns', []) else grade(index)
    frame = frame.sort_values('pmc', ascending=True)

    fig, ax = _canvas(ax, figsize or (5.2, max(2.4, 0.34 * len(frame) + 1.2)))

    colors = [GRADE_COLOR.get(g, '#9A9A9A') for g in frame['grade']]
    bars = ax.barh([str(d) for d in frame['doc_id']], frame['pmc'].fillna(0.0),
                   color=colors, height=0.62, edgecolor='none')
    for rect, v in zip(bars, frame['pmc'].tolist()):
        if not np.isfinite(v) or not annotate:
            continue
        ax.text(rect.get_width() + 0.03, rect.get_y() + rect.get_height() / 2,
                '%.2f' % v, va='center', ha='left', fontsize=7.5,
                fontproperties=_font(7.5), color='#444444')

    lines = [0.9, 0.7, 0.5] if ref is None else list(ref)
    for y in lines:
        ax.axvline(y, color='#BBBBBB', linestyle=':', linewidth=0.9, zorder=0)

    vals = frame['pmc'].to_numpy(dtype=float)
    top = float(np.nanmax(vals)) if len(vals) and np.isfinite(vals).any() else 1.0
    ax.set_xlim(0, max(1.05, top + 0.12))
    ax.set_xlabel('PMC指数', fontproperties=_font(9))
    ax.set_ylabel('文档', fontproperties=_font(9))
    ax.tick_params(labelsize=7.5)
    ax.set_title(title or 'PMC指数', fontproperties=_font(11, 'bold'), pad=8)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    return fig, ax


def plot_compare(result, ax=None, title=None, figsize=None):
    """机器编码对参照的精确率、召回率、F1，分组条形。

    三项一起画，因为单看任何一项都能被操纵：全判1召回率满分，全判0精确
    率满分。三根条并排，短板立刻显现。
    """
    table = result['table'] if isinstance(result, dict) else result
    if table is None or len(table) == 0:
        raise ValueError('没有可比对的指标')
    metrics = ['precision', 'recall', 'f1']
    labels = ['精确率', '召回率', 'F1']
    colors = ['#2E6B4F', '#C9A227', '#B0553F']

    fig, ax = _canvas(ax, figsize or (4.4, 2.6))

    x = np.arange(len(table))
    width = 0.26
    for i, (m, lab, c) in enumerate(zip(metrics, labels, colors)):
        ax.bar(x + (i - 1) * width, table[m].to_numpy(dtype=float), width,
               label=lab, color=c, edgecolor='none')
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in table['method']], fontproperties=_font(8.5))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('指标值', fontproperties=_font(9))
    ax.tick_params(labelsize=7.5)
    ax.legend(prop=_font(7.5), frameon=False, ncol=3, loc='upper left')
    ax.set_title(title or '机器编码对参照的一致性', fontproperties=_font(10, 'bold'),
                 pad=8)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    return fig, ax