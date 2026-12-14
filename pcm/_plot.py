# -*- coding: utf-8 -*-
"""PMC的四张图：曲面、得分热力图、指数条形图、三法对比。

与其他分析包保持同一套约定：传入 ax 就画在给定轴上，不新建 figure，
不调 show，不写文件，不改 rcParams。字体用 FontProperties 逐个挂到文本
对象上，因为 qca 那边把 sans-serif 写进了全局，两套包同一次会话里先后
出图会互相覆盖；更要紧的是 rcParams 在函数返回后就失效，而图是调用方
之后才 savefig 的，靠上下文管字体等于没管，出图时照样掉字。

热力图相邻同值会连成一整块，看不出格数，所以两张矩阵图都压白线分格。
曲面格内文字分两级：维度编号与名称小字置上，分值大字居中，两者都按底
色取墨色，深底白字浅底黑字。
"""

import numpy as np

from .._draw import matrix_text_color

_CJK = ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC',
        'WenQuanYi Zen Hei', 'PingFang SC', 'Heiti SC')

# 分级配色，与 grade 的四个标签对应
GRADE_COLOR = {'perfect': '#2E6B4F', 'good': '#6A9A5B',
               'acceptable': '#C9A227', 'low': '#B0553F', '未分级': '#9A9A9A'}

# 方法名在图上写中文，API 里的英文键不外露
METHOD_CN = {'lexicon': '词典法', 'llm': 'LLM', 'manual': '人工'}

_CACHE = {}


def _font(size=10, weight='normal'):
    """找得到中文字体就用，找不到退回默认，不让出图因为字体失败。"""
    from matplotlib.font_manager import FontProperties, findfont

    key = (size, weight)
    if key in _CACHE:
        return _CACHE[key]
    for name in _CJK:
        try:
            findfont(FontProperties(family=name), fallback_to_default=False)
            fp = FontProperties(family=name, size=size, weight=weight)
            _CACHE[key] = fp
            return fp
        except Exception:
            continue
    fp = FontProperties(size=size, weight=weight)
    _CACHE[key] = fp
    return fp


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _canvas(ax, figsize):
    plt = _plt()
    if ax is None:
        return plt.subplots(figsize=figsize)
    return ax.figure, ax


def _tick_font(ax, size=7.5):
    """刻度标签不吃 rcParams，必须逐个挂字体，否则中文出方块。"""
    fp = _font(size)
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lab.set_fontproperties(fp)


def _grid_lines(ax, nrow, ncol, color='white', lw=1.1):
    """矩阵分格线。同色相邻块不加线就看不出是几格。"""
    ax.set_xticks(np.arange(-0.5, ncol, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrow, 1), minor=True)
    ax.grid(which='minor', color=color, linewidth=lw, alpha=0.9)
    ax.tick_params(which='minor', length=0)


def _mark_missing(ax, values):
    """把缺失格画成灰底斜线。

    缺值在双向色阶上落成白色，与「正好 0.5」和轴外底色都分不开，看图的人
    会当成 0.5 读，所以单独打一层斜线网。
    """
    from matplotlib.patches import Rectangle

    arr = np.asarray(values, dtype=float)
    for i, j in zip(*np.where(~np.isfinite(arr))):
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor='#F5F5F5',
                               edgecolor='#D9D9D9', linewidth=0.6, hatch='///',
                               zorder=2.5))


def _dim_footnote(ax, dims, dim_names, per_line=5, size=6.8):
    """轴下给变量编号与维度名的对照表。

    九个四字维度名横排在刻度下会挤成一整串，所以刻度只留编号，名字挪到
    脚注里按行折开。纵向位置用点偏移锚在轴框下沿，不随图高变化。
    """
    items = [('%s %s' % (d, dim_names.get(d, '') or '')).strip() for d in dims]
    rows = [items[i:i + per_line] for i in range(0, len(items), per_line)]
    text = '\n'.join('   '.join(row) for row in rows)
    ax.annotate(text, xy=(0.0, 0.0), xycoords='axes fraction',
                xytext=(0, -34), textcoords='offset points',
                ha='left', va='top', fontsize=size, color='#777777',
                linespacing=1.5, annotation_clip=False,
                fontproperties=_font(size))


def plot_surface(scores, doc=None, order=None, ax=None, cmap='RdBu_r',
                 annotate=True, cbar=True, title=None, figsize=(4.8, 4.4)):
    """画单个文档的3×3曲面。

    行自上而下是填充的第一行到第三行，即 X1 到 X3 在上、X7 到 X9 在下；
    列自左而右以 X1、X4、X7 起头。填充按列，所以列内自上而下才是连续
    编号，这一点与原文矩阵写法一致。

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
        是否写格内文字。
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
    im = ax.imshow(grid, cmap=cmap, vmin=0.0, vmax=1.0, aspect='equal')

    dims = res['order']
    if annotate:
        for i in range(3):
            for j in range(3):
                dim = dims[j * 3 + i]
                v = grid[i, j]
                if not np.isfinite(v):
                    continue
                ink = matrix_text_color(im.cmap, v, 0.0, 1.0)
                name = names.get(dim, '')
                head = '%s %s' % (dim, name) if name else dim
                ax.text(j, i - 0.20, head, ha='center', va='center',
                        fontsize=6.8, color=ink, alpha=0.85,
                        fontproperties=_font(6.8))
                ax.text(j, i + 0.16, '%.2f' % v, ha='center', va='center',
                        fontsize=13, color=ink, fontproperties=_font(13, 'bold'))

    _grid_lines(ax, 3, 3)
    _mark_missing(ax, grid)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(['列一', '列二', '列三'])
    ax.set_yticklabels(['行一', '行二', '行三'])
    ax.tick_params(length=0)
    _tick_font(ax, 8)
    for spine in ax.spines.values():
        spine.set_color('#DDDDDD')

    head = title if title is not None else 'PMC曲面 %s' % docs[target]
    ax.set_title(head, fontproperties=_font(11, 'bold'), pad=9)
    if cbar:
        cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
        cb.ax.tick_params(labelsize=7)
        cb.set_label('一级得分', fontproperties=_font(7.5))
    return fig, ax


def plot_scores(scores, order=None, ax=None, cmap='RdBu_r', annotate=True,
                title=None, figsize=None, names=True):
    """文档乘维度的得分热力图，一次看全样本。

    单份曲面适合讲一个案例，讲一批政策要看这张。行按指数降序排，高低一
    眼分开；列按给定维度顺序，不排序，因为维度顺序本身携带理论含义。

    Parameters
    ----------
    scores : DataFrame
        得分表。
    order : list of str, optional
        列顺序。
    ax : matplotlib Axes, optional
    cmap : str
    annotate : bool
        是否写格内分值。
    title : str, optional
    figsize : tuple, optional
    names : bool
        轴下是否给变量编号与维度名的对照行。刻度本身只放编号，九个四字
        维度名横排会挤成一串；不需要对照时关掉，省一行留白。
    """
    table = scores.copy() if hasattr(scores, 'copy') else scores
    dims = list(order) if order else list(dict.fromkeys(table['dim_id'].tolist()))
    wide = table.pivot_table(index='doc_id', columns='dim_id', values='score',
                             aggfunc='first').reindex(columns=dims)
    total = wide.sum(axis=1, min_count=1)
    wide = wide.loc[total.sort_values(ascending=False).index]

    dim_names = {}
    if names and 'dim_name' in table.columns:
        dim_names = dict(zip(table['dim_id'], table['dim_name']))

    height = max(2.4, 0.34 * len(wide) + 1.2)
    fig, ax = _canvas(ax, figsize or (5.0, height))

    arr = wide.to_numpy(dtype=float)
    im = ax.imshow(arr, cmap=cmap, vmin=0.0, vmax=1.0, aspect='auto')
    if annotate:
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                v = arr[i, j]
                if not np.isfinite(v):
                    continue
                ax.text(j, i, '%.2f' % v, ha='center', va='center', fontsize=7.5,
                        color=matrix_text_color(im.cmap, v, 0.0, 1.0),
                        fontproperties=_font(7.5))

    _grid_lines(ax, arr.shape[0], arr.shape[1], lw=0.9)
    _mark_missing(ax, arr)
    ax.set_xticks(range(len(dims)))
    # 维度名不挂第二行：九列四字名并排必然糊成一串，改在轴下给对照。
    ax.set_xticklabels([str(d) for d in dims])
    ax.set_yticks(range(len(wide)))
    ax.set_yticklabels([str(d) for d in wide.index])
    # 行标签本身就是文档名，再挂「文档」轴标题只会压到标签上。
    ax.tick_params(length=0)
    _tick_font(ax, 7.8)
    ax.set_xlabel('一级变量', fontproperties=_font(9))
    ax.set_title(title or '一级得分', fontproperties=_font(11, 'bold'), pad=8)
    if dim_names:
        _dim_footnote(ax, dims, dim_names)
    for spine in ax.spines.values():
        spine.set_color('#DDDDDD')
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    cb.set_label('得分', fontproperties=_font(7.5), labelpad=4)
    return fig, ax


def plot_pmc(index, ax=None, annotate=True, title=None, figsize=None, ref=True):
    """指数条形图，条按分级着色。

    条形从0起，不从最小值起，截断起点会把微小差异画成巨大落差。三条分
    级阈值线按维度数换算到指数刻度：九个维度时 0.9、0.7、0.5 分别落在
    8.1、6.3、4.5。按比值硬画在 0 到 9 的轴上是挤在原点的一小撮虚线，
    等于没画。各文档维度数不一致时自动关掉参考线，因为阈值对不上同一个
    刻度。

    Parameters
    ----------
    index : DataFrame
        :func:`pmc_index` 的返回值，最好还经过 :func:`grade`。
    ax : matplotlib Axes, optional
    annotate : bool
        条末是否标数值与等级。
    title : str, optional
    figsize : tuple, optional
    ref : bool
        是否画三条分级参考线。
    """
    from ._index import grade

    frame = index if 'grade' in getattr(index, 'columns', []) else grade(index)
    frame = frame.sort_values('pmc', ascending=True)

    fig, ax = _canvas(ax, figsize or (5.2, max(2.4, 0.36 * len(frame) + 1.2)))

    colors = [GRADE_COLOR.get(g, '#9A9A9A') for g in frame['grade']]
    bars = ax.barh([str(d) for d in frame['doc_id']], frame['pmc'].fillna(0.0),
                   color=colors, height=0.62, edgecolor='none')
    if annotate:
        for rect, v, g in zip(bars, frame['pmc'].tolist(), frame['label'].tolist()):
            if not np.isfinite(v):
                continue
            tail = ('%.2f' % v) + (' ' + g if g else '')
            # 数值压在参考线上会看不清，垫一层半透明白底。
            ax.text(rect.get_width() + 0.06, rect.get_y() + rect.get_height() / 2,
                    tail, va='center', ha='left', fontsize=7.5,
                    fontproperties=_font(7.5), color='#444444', zorder=3,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.82,
                              pad=1.2))

    vals = frame['pmc'].to_numpy(dtype=float)
    top = float(np.nanmax(vals)) if len(vals) and np.isfinite(vals).any() else 1.0
    dims = frame['n_dims'].dropna().unique() if 'n_dims' in frame.columns else []
    k = float(dims[0]) if len(dims) == 1 else None
    xhi = max(top * 1.18, 1.05, (k * 1.02) if k else 0.0)
    ax.set_xlim(0, xhi)
    if ref and k:
        marks = ((0.9, '优', '≥'), (0.7, '良', '≥'), (0.5, '可接受', '≥'))
        for r, name, op in marks:
            y = r * k
            ax.axvline(y, color='#C8C8C8', linestyle=':', linewidth=0.9, zorder=0)
            ax.text(y, 1.01, '%s%s%.1f' % (name, op, y),
                    transform=ax.get_xaxis_transform(),
                    ha='right' if y > 0.86 * xhi else 'center', va='bottom',
                    fontsize=6.2, color='#999999', fontproperties=_font(6.2))
    ax.set_xlabel('指数值', fontproperties=_font(9))
    ax.tick_params(axis='y', length=0)
    _tick_font(ax, 7.8)
    ax.set_title(title or 'PMC指数', fontproperties=_font(11, 'bold'), pad=16)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    return fig, ax


def plot_compare(result, ax=None, title=None, figsize=None, annotate=True):
    """机器编码对参照的精确率、召回率、F1，分组条形。

    三项一起画，因为单看任何一项都能被操纵：全判1召回率满分，全判0精确
    率满分。三根条并排，短板立刻显现。图例放到画布上方，压在柱子上会挡
    住最高的那根。
    """
    table = result['table'] if isinstance(result, dict) else result
    if table is None or len(table) == 0:
        raise ValueError('没有可比对的指标')
    metrics = ['precision', 'recall', 'f1']
    labels = ['精确率', '召回率', 'F1']
    colors = ['#2E6B4F', '#C9A227', '#B0553F']

    fig, ax = _canvas(ax, figsize or (4.6, 3.0))

    x = np.arange(len(table))
    width = 0.26
    for i, (m, lab, c) in enumerate(zip(metrics, labels, colors)):
        vals = table[m].to_numpy(dtype=float)
        bars = ax.bar(x + (i - 1) * width, vals, width, label=lab, color=c,
                      edgecolor='none')
        for rect, v in zip(bars, vals):
            if np.isfinite(v):
                if annotate:
                    ax.text(rect.get_x() + rect.get_width() / 2, v + 0.02,
                            '%.2f' % v, ha='center', va='bottom', fontsize=6.8,
                            fontproperties=_font(6.8), color='#555555')
                continue
            # 分母为零时精确率、F1 没有定义，NaN 的柱高画不出来，位置照样
            # 留出来标个短横，免得读图的人以为是程序漏画了一根柱。
            ax.text(rect.get_x() + rect.get_width() / 2, 0.02, '—',
                    ha='center', va='bottom', fontsize=7,
                    fontproperties=_font(7), color='#AAAAAA')

    ax.set_xticks(x)
    # 横向按分组数钉死，NaN 的柱不参与自动缩放，否则整组柱被裁到轴外。
    ax.set_xlim(-0.55, len(table) - 0.45)
    names = [METHOD_CN.get(str(v), str(v)) for v in table['method']]
    if 'kappa' in table.columns:
        # kappa 修掉了水平一致，光看精确率会被常判某一类刷高分。
        names = ['%s\nκ=%.2f' % (n, k) if np.isfinite(k) else n
                 for n, k in zip(names, table['kappa'].to_numpy(dtype=float))]
    ax.set_xticklabels(names)
    _tick_font(ax, 8)
    ax.set_ylim(0, 1.10)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel('指标值', fontproperties=_font(9))
    ax.legend(prop=_font(8), frameon=False, ncol=3, loc='lower center',
              bbox_to_anchor=(0.5, 1.0), borderaxespad=0.2, handlelength=1.4,
              columnspacing=1.6)
    ax.set_title(title or '机器编码对参照的一致性', fontproperties=_font(10.5, 'bold'),
                 pad=24)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    if 'n_cells' in table.columns:
        n = int(table['n_cells'].iloc[0])
        ax.annotate('共 %d 格' % n, xy=(0.5, 0.0), xycoords='axes fraction',
                    xytext=(0, -32), textcoords='offset points',
                    ha='center', va='top', fontsize=7, color='#999999',
                    annotation_clip=False, fontproperties=_font(7))
    return fig, ax