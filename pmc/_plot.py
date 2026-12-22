# -*- coding: utf-8 -*-
"""PMC的五张图：二维曲面、三维曲面、雷达、得分热力图、指数条形、三法对比。

与其他分析包保持同一套约定：传入 ax 就画在给定轴上，不新建 figure，不调
show，不写文件，不改 rcParams。字体用 FontProperties 逐个挂到文本对象上，
因为 rcParams 在函数返回后就失效，而图是调用方之后才 savefig 的，靠上下文
管字体等于没管，出图时照样掉字。

语言、字号、配色统一从 ``pylda._style`` 取，函数级参数优先于全局设置。

热力图相邻同值会连成一整块，看不出格数，所以矩阵图都压白线分格。曲面格内
文字分两级：维度编号与名称小字置上，分值大字居中，两者都按底色取墨色，深
底白字浅底黑字。

三维曲面把 3×3 的九个点做双三次插值再画，直接画九个点会得到四个斜平面拼
起来的硬折面，形态读不出来。插值用 Catmull-Rom 核，只做形状呈现，不改变
原始分值，格点仍按原值标出。
"""

import numpy as np

from .. import _style
from .._draw import matrix_text_color

# 分级配色，与 grade 的四个标签对应
GRADE_COLOR = {'perfect': '#2E6B4F', 'good': '#6A9A5B',
               'acceptable': '#C9A227', 'low': '#B0553F', '未分级': '#9A9A9A'}

_GRADE_KEY = ('perfect', 'good', 'acceptable', 'low')


def _grade_text(mark, lang=None):
    """分级短名按当前语言取词，未知分级保留调用方传入的原标签。"""
    if not mark or len(mark) < 2:
        return ''
    key = mark[1] if len(mark) > 2 else ''
    raw = mark[2] if len(mark) > 2 else mark[1]
    if key in _GRADE_KEY:
        return _style.t('pmc.grade.%s' % key, lang)
    return str(raw or '')


def _font(size=10, weight='normal'):
    """走主题层取字体，保留旧签名供本模块内调用。"""
    return _style.font(size, weight)


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _canvas(ax, figsize):
    plt = _plt()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        # 内联渲染按 figure 自带 dpi 出图，默认 rcParams 的 100 在 4 英寸宽的
        # 条图上把刻度压成 8 像素高，读不清。这里显式抬到主题 dpi。
        fig.set_dpi(_style.cfg()['dpi'])
        return fig, ax
    return ax.figure, ax


def _sizes(fontsize=None):
    """按基准字号派生一整套字号。

    单独给每个文本对象开参数会把签名撑成十几个关键字，调用方也记不住。
    给一个基准值，标题、轴名、刻度、注释按固定比例派生，整体协调。
    """
    base = 9.0 if fontsize is None else float(fontsize)
    return {'base': base, 'title': base * 1.26, 'label': base,
            'tick': base * 0.86, 'annot': base * 0.86,
            'small': base * 0.74, 'value': base * 1.42}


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


def _mark_missing(ax, values, conf=None):
    """把缺失格画成灰底斜线。

    缺值在双向色阶上落成白色，与「正好 0.5」和轴外底色都分不开，看图的人
    会当成 0.5 读，所以单独打一层斜线网。
    """
    from matplotlib.patches import Rectangle

    conf = conf or _style.colors()
    arr = np.asarray(values, dtype=float)
    for i, j in zip(*np.where(~np.isfinite(arr))):
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0,
                               facecolor=conf['panel'],
                               edgecolor=conf['faint'], linewidth=0.6,
                               hatch='///', zorder=2.5))


def _text_em(text):
    """估算一行文本的宽度，单位是当前字号。"""
    width = 0.0
    for ch in str(text):
        if ch == ' ':
            width += 0.32
        elif ord(ch) >= 0x2E80:
            width += 1.0
        else:
            width += 0.58
    return width


def _balanced_rows(items, nrows):
    """把项目均分到固定行数，避免尾行只剩一项。"""
    nrows = max(1, min(int(nrows), len(items)))
    q, r = divmod(len(items), nrows)
    rows = []
    pos = 0
    for i in range(nrows):
        k = q + (1 if i < r else 0)
        rows.append(list(items[pos:pos + k]))
        pos += k
    return rows


def _footnote_rows(dims, dim_names, size, max_width=None, per_line=5, gap='   '):
    """把维度编号与名称排成若干行。

    名称长度和画布宽度都不固定，固定每行五项在窄图上会顶出轴框，在宽图上
    又白白折成两行。这里按可用宽度贪心装行，行数确定后再均分，避免最后
    一行只剩一个维度。宽度只用于排版，不改变任何分值或顺序。
    """
    items = [('%s %s' % (d, dim_names.get(d, '') or '')).strip() for d in dims]
    if not items:
        return []
    per_line = max(1, int(per_line))
    if max_width is None or not np.isfinite(max_width) or max_width <= 0:
        return _balanced_rows(items, int(np.ceil(len(items) / float(per_line))))
    sep = _text_em(gap) * size
    rows = []
    cur = []
    used = 0.0
    for item in items:
        iw = _text_em(item) * size
        add = iw if not cur else sep + iw
        if cur and (len(cur) >= per_line or used + add > max_width):
            rows.append(cur)
            cur = [item]
            used = iw
        else:
            cur.append(item)
            used += add
    if cur:
        rows.append(cur)
    if len(rows) > 1 and len(rows[-1]) < len(rows[0]) - 1:
        balanced = _balanced_rows(items, len(rows))
        widest = max(
            sum(_text_em(it) * size for it in row) + sep * (len(row) - 1)
            for row in balanced)
        if widest <= max_width:
            rows = balanced
    return rows


def _footnote_text(rows, gap='   '):
    return '\n'.join(gap.join(row) for row in rows)


def _available_width(ax, factor=0.93):
    """当前轴上能放下对照行的宽度，单位点。"""
    try:
        width = ax.get_position().width * ax.figure.get_figwidth() * 72.0
        return width * factor
    except Exception:
        return None


def _scale():
    """主题层的全局字号倍率，排版按实际点数算时要用。"""
    try:
        return float(_style.cfg().get('scale') or 1.0)
    except Exception:
        return 1.0


def _fig_footnote(fig, dims, dim_names, size, color, y=0.022, linespacing=1.45,
                  max_width=None, per_line=None, x=0.5, ha='center'):
    """画布底部的维度编号与名称行，窄画布自动折行。"""
    if per_line is None:
        per_line = max(1, len(dims))
    if max_width is None:
        max_width = fig.get_figwidth() * 72.0 * 0.92
    rows = _footnote_rows(dims, dim_names, size * _scale(),
                          max_width=max_width, per_line=per_line)
    if not rows:
        return None, 0
    text = _footnote_text(rows)
    t = fig.text(x, y, text, ha=ha, va='bottom', fontsize=size,
                 color=color, linespacing=linespacing,
                 fontproperties=_font(size))
    return t, len(rows)


def _dim_footnote(ax, dims, dim_names, per_line=5, size=6.8, color=None,
                  pad=-34, linespacing=1.45, max_width=None, align='left'):
    """轴下给变量编号与维度名的对照表。

    九个四字维度名横排在刻度下会挤成一整串，所以刻度只留编号，名字挪到
    脚注里按行折开。纵向位置用点偏移锚在轴框下沿，不随图高变化。
    """
    if max_width is None:
        max_width = _available_width(ax)
    rows = _footnote_rows(dims, dim_names, size * _scale(),
                          max_width=max_width, per_line=per_line)
    if not rows:
        return None
    text = _footnote_text(rows)
    if color is None:
        color = _style.colors()['muted']
    x0 = 0.5 if align == 'center' else 0.0
    ha = 'center' if align == 'center' else 'left'
    return ax.annotate(text, xy=(x0, 0.0), xycoords='axes fraction',
                       xytext=(0, pad), textcoords='offset points',
                       ha=ha, va='top', fontsize=size, color=color,
                       linespacing=linespacing, annotation_clip=False,
                       fontproperties=_font(size))


def _names_of(scores):
    if hasattr(scores, 'columns') and 'dim_name' in scores.columns:
        return dict(zip(scores['dim_id'], scores['dim_name']))
    return {}


def _catmull_rom(grid, factor=8):
    """3×3 网格双三次插值，端点保持。

    用 Catmull-Rom 核，权重和为 1，不引入常数偏移。过冲裁到 0 到 1，因为
    变量的取值范围本来就在这一段，冲出边界的曲面会误导读者以为得分越界。
    """
    arr = np.asarray(grid, dtype='float64')
    if factor <= 1:
        return arr

    def kernel(u):
        u = np.abs(u)
        out = np.where(u < 1, 1.5 * u ** 3 - 2.5 * u ** 2 + 1,
                       np.where(u < 2, -0.5 * u ** 3 + 2.5 * u ** 2 - 4 * u + 2, 0.0))
        return out

    def resample(line):
        n = len(line)
        x = np.linspace(0, n - 1, (n - 1) * factor + 1)
        out = np.zeros_like(x)
        for i, xi in enumerate(x):
            base = int(np.floor(xi))
            for k in range(-1, 3):
                idx = min(max(base + k, 0), n - 1)
                out[i] += line[idx] * kernel(xi - (base + k))
        return out

    rows = np.vstack([resample(arr[i]) for i in range(arr.shape[0])])
    cols = np.column_stack([resample(rows[:, j]) for j in range(rows.shape[1])])
    return np.clip(cols, 0.0, 1.0)


def plot_surface(scores, doc=None, order=None, ax=None, cmap=None,
                 annotate=True, cbar=True, title=None, figsize=(4.8, 4.4),
                 lang=None, style=None, fontsize=None, dpi=None):
    """画单个文档的3×3二维曲面。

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
    cmap : str, optional
        色阶。缺省取当前配色的双向色阶，0.5 为中性色。
    annotate : bool
        是否写格内文字。
    cbar : bool
        是否画色条。
    title : str, optional
    figsize : tuple, optional
    lang : {'zh', 'en'}, optional
        文案语言，缺省读全局设置。
    style : str, optional
        配色方案，取 default、paper、muted、dark 之一。
    fontsize : float, optional
        基准字号，其余字号按比例派生。
    dpi : float, optional
        画布分辨率。

    Returns
    -------
    (figure, axes)
    """
    from ._surface import surface

    conf = _style.colors(style)
    sz = _sizes(fontsize)
    cmap = cmap or conf['div']
    res = surface(scores, order=order)
    docs = res['doc_ids']
    if not docs:
        raise ValueError('得分表为空')
    target = 0 if doc is None else docs.index(str(doc))
    grid = res['grid'][target]
    names = _names_of(scores)

    fig, ax = _canvas(ax, figsize)
    if dpi:
        fig.set_dpi(dpi)
    im = ax.imshow(grid, cmap=cmap, vmin=0.0, vmax=1.0, aspect='equal')

    dims = res['order']
    if annotate:
        for i in range(3):
            for j in range(3):
                dim = dims[j * 3 + i]
                v = grid[i, j]
                if not np.isfinite(v):
                    continue
                ink = matrix_text_color(im.cmap, v, 0.0, 1.0, dark=conf['ink'])
                name = names.get(dim, '')
                head = '%s %s' % (dim, name) if name else dim
                ax.text(j, i - 0.21, head, ha='center', va='center',
                        fontsize=sz['small'], color=ink, alpha=0.88,
                        fontproperties=_font(sz['small']))
                ax.text(j, i + 0.15, '%.2f' % v, ha='center', va='center',
                        fontsize=sz['value'], color=ink,
                        fontproperties=_font(sz['value'], 'bold'))

    _grid_lines(ax, 3, 3, lw=1.2)
    _mark_missing(ax, grid, conf)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(['1', '2', '3'])
    ax.set_yticklabels(['1', '2', '3'])
    ax.tick_params(length=0)
    _tick_font(ax, sz['tick'])
    ax.set_xlabel(_style.t('pmc.col', lang), fontproperties=_font(sz['small']),
                  labelpad=4, color=conf['muted'])
    ax.set_ylabel(_style.t('pmc.row', lang), fontproperties=_font(sz['small']),
                  labelpad=6, color=conf['muted'])
    for spine in ax.spines.values():
        spine.set_color(conf['spine'])
        spine.set_linewidth(0.8)

    head = title if title is not None else '%s %s' % (
        _style.t('pmc.surface', lang), docs[target])
    ax.set_title(head, fontproperties=_font(sz['title'], 'bold'),
                 color=conf['ink'], pad=10)
    if cbar:
        _style.colorbar(fig, im, ax=ax, label=_style.t('pmc.dim_score', lang),
                        size=sz['small'], fraction=0.042, pad=0.03, lang=lang)
    return fig, ax


_VIEWS = {'iso': (32.0, -62.0), 'front': (14.0, -90.0), 'top': (64.0, -90.0)}
_PANEL_LETTERS = 'abcdefghijklmnop'


def _cmap_obj(cmap):
    """色阶名转对象。新旧 matplotlib 的取法不同，包一层。"""
    if not isinstance(cmap, str):
        return cmap
    try:
        from matplotlib import colormaps

        return colormaps.get(cmap)
    except (ImportError, AttributeError):
        return _plt().get_cmap(cmap)


def _index_map(scores, order=None):
    """每份文档的指数与等级。

    曲面只给形状，分表只给九个一级得分，单看这两样判断不出整体水平。总分
    与等级一并算出来直接印在图上，读者不必再翻另一张表才能下判断。
    """
    from ._index import grade, pmc_index

    idx = pmc_index(scores, order=order)
    lab = grade(idx)
    return {str(d): (float(v), str(g), str(l)) for d, v, g, l in
            zip(idx['doc_id'].tolist(), idx['pmc'].tolist(),
                lab['grade'].tolist(), lab['label'].tolist())}


def _fmt_score(value, fmt='%.2f'):
    if value is None or not np.isfinite(value):
        return '缺'
    return fmt % float(value)


def _dim_table(fig, rect, grid, dims, conf, sz, lang, mark, fmt='%.2f'):
    """左侧九维分表，按列填充的次序摆成三行三列。

    九个一级变量在三维图上只靠刻度认不出来，格点标签又会互相压住，所以
    单独占一栏：格内写编号与分值，表底写指数与等级。这一栏由调用方从画布
    里划出来，表不会压到曲面上。
    """
    tab = fig.add_axes(rect)
    tab.set_xlim(0.0, 1.0)
    tab.set_ylim(0.0, 1.0)
    tab.set_xticks([])
    tab.set_yticks([])
    tab.patch.set_facecolor(conf['panel'])
    tab.patch.set_alpha(0.92)
    for side in tab.spines.values():
        side.set_color(conf['faint'])
        side.set_linewidth(0.6)
    has_mark = bool(mark and mark[0] is not None)
    if has_mark:
        head_y = 0.91
        row_ys = (0.73, 0.54, 0.35)
        gaps = (0.82, 0.635, 0.445, 0.22)
    else:
        head_y = 0.90
        row_ys = (0.68, 0.45, 0.22)
        gaps = (0.79, 0.565, 0.335)
    tab.text(0.5, head_y, _style.t('pmc.dim_score', lang), ha='center', va='center',
             fontsize=sz['small'], color=conf['muted'],
             fontproperties=_font(sz['small'], 'bold'))
    # 细分隔线把表头和三行数据分开，浅灰线只做层次提示，不抢数值
    for y in gaps:
        tab.plot([0.06, 0.94], [y, y], color=conf['faint'], linewidth=0.5,
                 alpha=0.9, zorder=1)
    for i in range(3):
        for j in range(3):
            dim = dims[j * 3 + i]
            cx = 0.18 + 0.32 * j
            pair = '%s  %s' % (dim, _fmt_score(grid[i, j], fmt))
            tab.text(cx, row_ys[i], pair, ha='center', va='center',
                     fontsize=sz['small'] + 0.3, color=conf['ink'],
                     fontproperties=_font(sz['small'] + 0.3))
    if has_mark:
        tab.text(0.5, 0.11, '%s %.2f  %s' % (
            _style.t('pmc.index', lang), mark[0], _grade_text(mark, lang)),
            ha='center', va='center', fontsize=sz['annot'],
                 color=conf['ink'],
                 fontproperties=_font(sz['annot'], 'bold'))
    return tab


def _draw3d(ax, grid, dims, conf, sz, opts, lang, label_offset):
    """在一根三维轴上画完一张曲面，返回色条用的 mappable。"""
    cmap = opts['cmap']
    zlo, zhi = opts['zlim']
    fine = _catmull_rom(grid, factor=opts['factor'])
    n = fine.shape[0]
    axis = np.linspace(0.0, 2.0, n)
    X, Y = np.meshgrid(axis, axis)

    surf = ax.plot_surface(X, Y, fine, cmap=cmap, vmin=0.0, vmax=1.0, linewidth=0,
                           antialiased=True, alpha=0.96, rstride=1, cstride=1,
                           shade=True, zorder=2)
    # 三维轴默认按深度重排画序，格点编号落在曲面后侧时会被曲面色块压掉，
    # 九格里只读到三四个。关掉自动重排，改由各艺术家自己给 zorder
    try:
        ax.computed_zorder = False
    except AttributeError:
        pass
    if opts['mesh']:
        # 面本身颜色过渡平缓，低谷与高原的界线读不出来，靠细网线给一层等高提示
        ax.plot_wireframe(X, Y, fine, rstride=1, cstride=1, color=opts['mesh_color'],
                          linewidth=0.35, alpha=opts['mesh_alpha'], zorder=3)
    if opts['floor']:
        # 投影板压浅，做地板而不是第二张图，避免与曲面抢视线
        ax.contourf(X, Y, fine, levels=opts['levels'], zdir='z', offset=zlo,
                    cmap=cmap, alpha=0.15, antialiased=False, zorder=0)
    if opts['contour']:
        ax.contour(X, Y, fine, levels=opts['levels'], zdir='z', offset=zlo,
                   cmap=cmap, linewidths=0.5, alpha=0.5, zorder=1)
    if opts['markers']:
        gx, gy = np.meshgrid([0, 1, 2], [0, 1, 2])
        gz = np.nan_to_num(grid, nan=zlo)
        ax.scatter(gx.ravel(), gy.ravel(), gz.ravel(), s=13, c='white',
                   edgecolors=conf['ink'], linewidths=0.5, depthshade=False,
                   zorder=6)
    if opts['labels'] or opts.get('label_id'):
        from matplotlib import patheffects as pe

        cmap_obj = _cmap_obj(cmap)
        for i in range(3):
            for j in range(3):
                v = grid[i, j]
                if not np.isfinite(v):
                    continue
                ink = matrix_text_color(cmap_obj, v, 0.0, 1.0, dark=conf['ink'])
                halo = conf['panel'] if ink == conf['ink'] else conf['ink']
                dim = dims[j * 3 + i]
                # 维度编号是曲面与分表之间的唯一锚点，始终写上；分值只
                # 在 labels 开启时跟出来，否则九个格点都被数字盖住。
                # 拼版每格只有单图的一半宽，编号与分值排成两行，横排会撞
                if opts['labels']:
                    text = ('%s\n%s' % (dim, opts['fmt'] % v) if opts.get('stack')
                            else '%s %s' % (dim, opts['fmt'] % v))
                else:
                    text = dim
                lift = 0.03 if opts.get('stack') else (
                    0.06 if opts['labels'] else 0.045)
                ax.text(j, i, float(v) + lift, text,
                        ha='center', va='bottom', fontsize=sz['small'], color=ink,
                        fontproperties=_font(sz['small']), zorder=7,
                        path_effects=[pe.withStroke(linewidth=2.0 if opts['labels'] else 1.4,
                                                    foreground=halo)])

    # 刻度只承担行列定位：九个变量各占一格，三根刻度分别标 X3 与 X1 起头
    # 的写法会让读者以为一格里只有一个变量，所以改回 1、2、3
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.0, 2.0)
    ax.set_zlim(zlo, zhi)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(['1', '2', '3'])
    ax.set_yticklabels(['1', '2', '3'])
    ax.set_xlabel(_style.t('pmc.col', lang), fontproperties=_font(sz['small']),
                  color=conf['muted'], labelpad=4)
    ax.set_ylabel(_style.t('pmc.row', lang), fontproperties=_font(sz['small']),
                  color=conf['muted'], labelpad=4)
    # z 轴名与色条名重复，只留色条那一个
    ax.set_zlabel('')
    ax.set_zticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis='both', labelsize=sz['tick'], pad=label_offset * 10,
                   colors=conf['muted'])
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + \
            list(ax.get_zticklabels()):
        lab.set_fontproperties(_font(sz['tick']))
        lab.set_color(conf['muted'])

    # 三维轴的三块背景面板在浅底上很扎眼，统一压成透明，只留网格；
    # 深色方案下画布本身就是 panel 色，面板一并填成同色，免得留一圈浅框
    dark = _style._is_dark(conf)
    pane = conf['panel'] if dark else (1.0, 1.0, 1.0, 0.0)
    for axis3 in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis3.pane.set_facecolor(pane)
        axis3.pane.set_alpha(1.0 if dark else 0.0)
        axis3.pane.set_edgecolor(conf['spine'])
        axis3.line.set_color(conf['spine'])
        axis3.line.set_linewidth(0.7)
        axis3._axinfo['grid']['color'] = conf['faint']
        axis3._axinfo['grid']['linewidth'] = 0.5
    return surf


def _colorbar3d(fig, mappable, ax, conf, sz, lang, own_fig=True, cax=None):
    if cax is None:
        cb = fig.colorbar(mappable, ax=ax, fraction=0.030 if own_fig else 0.040,
                          pad=0.105 if own_fig else 0.13,
                          shrink=0.58 if own_fig else 0.46, aspect=20)
    else:
        # 自建画布单独划出色条轴，避免 colorbar 反向压缩三维轴导致上下留白
        cb = fig.colorbar(mappable, cax=cax)
    cb.ax.tick_params(labelsize=sz['small'], length=2, width=0.6)
    for lab in cb.ax.get_yticklabels():
        lab.set_fontproperties(_font(sz['small']))
    # 竖排标签与刻度同列，字一多就被裁；改放色条顶部当标题
    cb.ax.set_title(_style.t('pmc.surface_z', lang),
                    fontproperties=_font(sz['small'] + 0.4),
                    color=conf['muted'], pad=13, loc='left')
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor(conf['faint'])
    return cb


def _faceted_3d(res, docs, dims, names, marks, conf, sz, lang, opts, figsize,
                elev, azim, colorbar, footer, subtitle, panel, dpi,
                note_size, note_color):
    """多政策拼版：两列排开，共享 z 轴与一条色条，逐格编号。"""
    n = len(docs)
    cols = 1 if n == 1 else 2
    nrows = int(np.ceil(n / float(cols)))
    plt = _plt()
    fig = plt.figure(figsize=(figsize[0] * cols * 0.96, figsize[1] * nrows * 0.94))
    fig.set_dpi(dpi or _style.cfg()['dpi'])
    show_footer = bool(names) and footer is not False
    max_w = fig.get_figwidth() * 72.0 * 0.92
    if show_footer:
        foot_rows = _footnote_rows(dims, names, note_size * _scale(),
                                   max_width=max_w, per_line=len(dims))
        foot_h = len(foot_rows) * note_size * _scale() * 1.45
        bottom = max(0.09, 0.02 + foot_h / (fig.get_figheight() * 72.0) + 0.018)
    else:
        bottom = 0.09
    fig.subplots_adjust(bottom=bottom, top=0.92, left=0.02, right=0.86,
                        wspace=0.06, hspace=0.20)
    axes = []
    mappable = None
    for k in range(n):
        ax = fig.add_subplot(nrows, cols, k + 1, projection='3d')
        ax.view_init(elev=elev, azim=azim)
        if _style._is_dark(conf):
            # 深色方案只换前景色不换底，浅字落白底读不出来
            _style._paint_dark(ax, conf)
        try:
            ax.set_box_aspect((1.0, 1.0, 0.85))
        except AttributeError:
            pass
        mappable = _draw3d(ax, res['grid'][k], dims, conf, sz, opts, lang, 0.06)
        mark = marks.get(docs[k], (None, '', ''))
        # 拼版每格幅面小，副标题另起一行会压到下格，指数与等级并进标题一行
        head = docs[k] if mark[0] is None else '%s   %.2f  %s' % (
            docs[k], mark[0], _grade_text(mark, lang))
        ax.set_title(head, fontproperties=_font(sz['label'], 'bold'), pad=8)
        pos = ax.get_position()
        letter = panel if (panel and n == 1) else _PANEL_LETTERS[k]
        fig.text(pos.x0 + 0.008, pos.y1 + 0.006, '(%s)' % letter,
                 ha='left', va='bottom', fontsize=sz['label'], color=conf['ink'],
                 fontproperties=_font(sz['label']))
        axes.append(ax)
    if colorbar and mappable is not None:
        mappable.set_clim(0.0, 1.0)
        cb = fig.colorbar(mappable, ax=axes, fraction=0.020, pad=0.02,
                          shrink=0.46, aspect=22)
        cb.ax.tick_params(labelsize=sz['small'], length=2, width=0.6)
        for lab in cb.ax.get_yticklabels():
            lab.set_fontproperties(_font(sz['small']))
        cb.ax.set_title(_style.t('pmc.surface_z', lang),
                        fontproperties=_font(sz['small'] + 0.4),
                        color=conf['muted'], pad=10, loc='left')
        cb.outline.set_linewidth(0.5)
        cb.outline.set_edgecolor(conf['faint'])
    if show_footer:
        _fig_footnote(fig, dims, names, note_size, note_color, y=0.02,
                      max_width=max_w, per_line=len(dims))
    return fig, axes


def plot_surface3d(scores, doc=None, order=None, ax=None, cmap=None,
                   title=None, figsize=(5.6, 4.8), elev=None, azim=None,
                   factor=8, contour=True, colorbar=True, markers=True,
                   zlim=(-0.02, 1.02), lang=None, style=None, fontsize=None,
                   dpi=None, label_offset=0.06, footer='auto',
                   table=True, labels=None, label_id=True, label_fmt='%.2f',
                   mesh=True, floor=True, levels=5, view='iso', subtitle=True,
                   panel=None, faceted=False, footer_size=None, footer_color=None,
                   total_order=None):
    """单个文档的PMC三维曲面，自带分表与结论。

    九个一级变量按列填入3×3网格，行方向为 X1 至 X3 的次序，列方向为 X1、
    X4、X7 起头。格点按原值标出，格点之间用双三次插值连接，只影响呈现，
    不改变分值。

    可读性分三层：曲面给形状，网格线与地板投影给高差，左上分表给九个
    一级得分与指数等级。读者不离开这张图也能把结论读完。

    Parameters
    ----------
    scores : DataFrame
        得分表。
    doc : str, optional
        文档编号，缺省取第一份。
    order : list of str
        九维顺序，按列填充。跨批次必须给。
    ax : mpl_toolkits.mplot3d Axes, optional
        给定则画在该轴。传入二维轴会报错。拼版时不能传。
    cmap : str, optional
        曲面色阶，缺省取当前配色的曲面顺序色阶。参考图那种灰度传 gray。
    title : str, optional
    figsize : tuple
        三维图的宽高比建议保持在 1.2 左右，扁平画布会把 z 轴压扁。
    elev, azim : float, optional
        视角俯仰与方位角。缺省按 view 预设，显式给值则覆盖预设。
    factor : int
        插值倍率。3×3 取 8 得到 17×17 的网格，再高对观感没有增益。
    contour : bool
        是否在底面投影等高线。
    colorbar : bool
    markers : bool
        是否在原始格点位置打点，插值面会把九个点糊成连续曲面。
    zlim : tuple
        z 轴范围。上下各留一点余量，贴底的格点不会被轴面切掉。
    label_offset : float
        坐标轴刻度标签离轴的间距。
    footer : {'auto', True, False}
        是否列出九个维度名。auto 只在函数自建画布时列；带左侧分表时
        排在分表下方，否则放在图底。
    table : bool
        是否画左上角九维分表。拼版每格不画，避免压住曲面。
    labels : bool, optional
        是否在格点旁写出分值。缺省由 faceted 决定：拼版开启，单图关闭，
        因为拼版每格都不带分表，格点不写值就没有读数入口。维度编号不受
        此参数影响，始终写。
    label_id : bool
        是否在格点旁写维度编号。编号是曲面与分表之间的锚点，缺省开启。
    label_fmt : str
        分值格式。
    mesh : bool
        是否在曲面上加细网格线。
    floor : bool
        是否在底面铺投影板。
    levels : int
        投影板与等高线的级数。
    view : {'iso', 'front', 'top'}
        视角预设。front 把曲面转到正面，适合读左右差异；top 近似俯视。
    subtitle : bool
        是否在标题下印指数与等级。
    panel : str, optional
        面板编号，只写字母，括号由函数补。
    faceted : bool
        多文档时开启拼版，两列排开，共享 z 轴与一条色条。
    footer_size : float, optional
        底部维度对照行字号，单位点。缺省按基准字号的一点不到派生。
    footer_color : str, optional
        底部维度对照行颜色。缺省取当前配色的主文字色。
    total_order : list of str, optional
        计算总分与等级用的完整维度顺序。曲面只画九维，十维体系可把
        九个可视化维度传给 order，把全部十个维度传给 total_order，
        隐藏的维度仍计入副标题与分表里的 PMC 指数。缺省沿用 order，
        与旧版本行为一致。

    Returns
    -------
    (figure, axes)
        非拼版时返回单根三维轴，拼版时返回轴列表。
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from ._surface import surface

    conf = _style.colors(style)
    sz = _sizes(fontsize)
    cmap = cmap or conf['surface']
    note_size = sz['base'] * 0.96 if footer_size is None else float(footer_size)
    note_color = conf['ink'] if footer_color is None else footer_color
    res = surface(scores, order=order)
    docs = [str(d) for d in res['doc_ids']]
    if not docs:
        raise ValueError('得分表为空')
    dims = res['order']
    names = _names_of(scores)
    if total_order is not None:
        total_dims = list(total_order)
        total_set = {str(d) for d in total_dims}
        missing_vis = [str(d) for d in dims if str(d) not in total_set]
        if missing_vis:
            raise ValueError('total_order 缺少正在可视化的维度 %s'
                             % '、'.join(missing_vis))
    else:
        total_dims = order
    marks = _index_map(scores, order=total_dims) if (
        subtitle or table or faceted) else {}
    preset = _VIEWS.get(view, _VIEWS['iso'])
    elev_v = preset[0] if elev is None else float(elev)
    azim_v = preset[1] if azim is None else float(azim)
    if faceted and len(docs) > 1 and labels is None:
        labels = True
        stack = True
    else:
        stack = False
    opts = {'cmap': cmap, 'factor': int(factor), 'mesh': bool(mesh),
            'mesh_color': conf['faint'] if _style._is_dark(conf) else conf['ink'],
            'mesh_alpha': 0.34 if _style._is_dark(conf) else 0.16,
            'floor': bool(floor), 'contour': bool(contour), 'levels': int(levels),
            'markers': bool(markers), 'labels': bool(labels),
            'label_id': bool(label_id), 'fmt': label_fmt, 'stack': stack,
            'zlim': (float(zlim[0]), float(zlim[1]))}

    if faceted and len(docs) > 1:
        if ax is not None:
            raise ValueError('拼版按文档数自建画布，不能再传入 ax')
        return _faceted_3d(res, docs, dims, names, marks, conf, sz, lang, opts,
                           figsize, elev_v, azim_v, colorbar, footer, subtitle,
                           panel, dpi, note_size, note_color)

    target = 0 if doc is None else docs.index(str(doc))
    label = docs[target]
    grid = res['grid'][target]
    own_fig = ax is None
    show_footer = own_fig if footer == 'auto' else bool(footer)
    banner = None
    if own_fig:
        plt = _plt()
        fig = plt.figure(figsize=figsize)
        fig.set_dpi(_style.cfg()['dpi'])
        # 分表单独占左栏，三维轴只能从栏右侧起。三维轴的纵横比在绘制时
        # 会重算位置，靠 set_position 让不开，必须一开始就把轴放在右半边
        if names and show_footer:
            foot_rows = _footnote_rows(dims, names, note_size * _scale(),
                                       max_width=fig.get_figwidth() * 72.0 * 0.92,
                                       per_line=len(dims))
            foot_h = len(foot_rows) * note_size * _scale() * 1.45
            foot_top = 0.022 + foot_h / (fig.get_figheight() * 72.0)
            ax_bottom = max(0.09, foot_top + 0.018)
        else:
            ax_bottom = 0.09
        ax_height = max(0.55, 0.89 - ax_bottom)
        if table:
            ax = fig.add_axes([0.30, ax_bottom, 0.56, ax_height], projection='3d')
            # 分表下移一点，给上方标题与副标题留出完整行高
            banner = [0.025, 0.52, 0.26, 0.28]
        else:
            ax = fig.add_axes([0.05, ax_bottom, 0.80, ax_height], projection='3d')
    else:
        if not hasattr(ax, 'plot_surface'):
            raise ValueError('plot_surface3d 需要三维轴，二维轴无法画曲面')
        fig = ax.figure
    if dpi:
        fig.set_dpi(dpi)
    if _style._is_dark(conf):
        # 深色方案只换前景色不换底，浅字落白底读不出来
        _style._paint_dark(ax, conf)
    ax.view_init(elev=elev_v, azim=azim_v)
    try:
        ax.set_box_aspect((1.0, 1.0, 0.85))
    except AttributeError:
        pass

    surf = _draw3d(ax, grid, dims, conf, sz, opts, lang, label_offset)
    if colorbar:
        cax = None
        if own_fig:
            # 色条另起一轴，不压缩三维轴；高度取三维轴大半，垂直居中
            p = ax.get_position()
            cax = fig.add_axes([p.x1 + 0.026, p.y0 + p.height * 0.20,
                                0.018, p.height * 0.62])
        _colorbar3d(fig, surf, ax, conf, sz, lang, own_fig=own_fig, cax=cax)
    head = title if title is not None else '%s %s' % (
        _style.t('pmc.surface3d', lang), label)
    # 主副标题都按三维轴实际包围盒定位，三维轴会按等比例居中收缩，
    # 用收缩前的位置标题会离曲面很远
    ax.set_title('')
    pos = ax.get_position()
    fig.text(pos.x0 + pos.width / 2.0, pos.y1 + 0.048, head, ha='center',
             va='bottom', fontsize=sz['title'], color=conf['ink'],
             fontproperties=_font(sz['title'], 'bold'))
    mark = marks.get(label, (None, '', ''))
    if subtitle and mark[0] is not None:
        fig.text(pos.x0 + pos.width / 2.0, pos.y1 + 0.014,
                 '%s %.2f  %s' % (
                     _style.t('pmc.index', lang), mark[0], _grade_text(mark, lang)),
                 ha='center', va='bottom', fontsize=sz['small'],
                 color=conf['muted'], fontproperties=_font(sz['small']))
    if table:
        # 副标题已经写了指数与等级，表底再写一遍是重复，只在没有副标题时补
        _dim_table(fig, banner or [pos.x0 + 0.012, pos.y1 - 0.34 * pos.height,
                                  0.26 * pos.width, 0.26 * pos.height],
                   grid, dims, conf, sz, lang, None if subtitle else mark,
                   label_fmt)
    if panel:
        fig.text(pos.x0 + pos.width / 2.0, pos.y0 - 0.02, '(%s)' % panel,
                 ha='center', va='top', fontsize=sz['label'], color=conf['ink'],
                 fontproperties=_font(sz['label']))

    if names and show_footer:
        # 有左栏分表时维度对照跟着分表排在左栏下方，利用曲面左侧本来就
        # 空出来的位置，画布底边随即收紧；没有分表才在整幅图底部居中排
        if table and banner is not None:
            bx, by, bw, bh = banner
            max_w = bw * fig.get_figwidth() * 72.0 * 0.94
            rows = _footnote_rows(dims, names, note_size * _scale(),
                                  max_width=max_w, per_line=len(dims))
            foot_h = len(rows) * note_size * _scale() * 1.45
            foot_y = max(0.02, by - 0.018 - foot_h / (fig.get_figheight() * 72.0))
            _fig_footnote(fig, dims, names, note_size, note_color, y=foot_y,
                          max_width=max_w, per_line=len(dims),
                          x=bx + bw / 2.0, ha='center')
        else:
            # 九个维度名贴在三根轴上必然互相压，统一放图底按宽折行
            _fig_footnote(fig, dims, names, note_size, note_color, y=0.022,
                          max_width=fig.get_figwidth() * 72.0 * 0.92,
                          per_line=len(dims))
    return fig, ax


def plot_radar(scores, doc=None, order=None, ax=None, title=None,
               figsize=(4.6, 4.4), fill=0.12, gridlines=4, labelpad=14,
               lang=None, style=None, fontsize=None, dpi=None,
               values=False, labels=True, value_fmt='%.2f'):
    """单份文档的一级得分雷达图。

    维度数不限，曲面要求九个而雷达不要求，四维、六维、九维都能看形状。分值
    落在 0 到 1，径向轴固定这一区间，不按最大值缩放，否则单份文档永远画成
    满格，跨文档没法比。

    Parameters
    ----------
    scores : DataFrame
        得分表。
    doc : str, optional
        文档编号，缺省取第一份。
    order : list of str
        维度顺序，决定扇区次序。
    ax : matplotlib Axes, optional
        给定则画在该轴，需为极坐标轴或由本函数创建。
    title : str, optional
    figsize : tuple
    fill : float
        填充透明度，0 表示只画折线。
    gridlines : int
        径向网格环数。
    labelpad : float
        维度名与圆周的间距，单位点。
    values : bool
        是否在每个顶点标出分值。维度少时标数更直观，维度多时与维度名抢地方。
    labels : bool
        是否画维度名。只要形状、把图当图标用时关掉。
    value_fmt : str
        顶点分值的格式串。

    Returns
    -------
    (figure, axes)
    """
    import pandas as pd

    conf = _style.colors(style)
    sz = _sizes(fontsize)
    table = pd.DataFrame(scores)
    dims = list(order) if order else list(dict.fromkeys(table['dim_id'].tolist()))
    wide = table.pivot_table(index='doc_id', columns='dim_id', values='score',
                             aggfunc='first').reindex(columns=dims)
    docs = wide.index.tolist()
    if not docs:
        raise ValueError('得分表为空')
    target = 0 if doc is None else docs.index(str(doc))
    vals = wide.iloc[target].to_numpy(dtype='float64')
    names = _names_of(table)

    if ax is None:
        fig = _plt().figure(figsize=figsize)
        fig.set_dpi(_style.cfg()['dpi'])
        fig_w, fig_h = fig.get_size_inches()
        label_list = ['%s %s' % (d, names.get(d, '')) if names.get(d) else d
                      for d in dims] if labels else [''] * len(dims)
        max_em = max([_text_em(s) for s in label_list] or [0.0])
        # 标签字号与间距固定按点算，留白也跟着按点算，换画布尺寸不跑位
        side_in = min(0.22 * fig_w,
                      (labelpad + max_em * sz['tick'] * 0.95 + 4.0) / 72.0)
        title_pad = 6.0
        top_in = (title_pad + sz['title'] * 1.25 + 4.0) / 72.0
        bottom_in = (labelpad + sz['tick'] * 1.15 + 4.0) / 72.0
        diam = max(1.2, min(fig_w - 2.0 * side_in,
                            fig_h - top_in - bottom_in))
        ax = fig.add_axes([(fig_w - diam) / 2.0 / fig_w, bottom_in / fig_h,
                           diam / fig_w, diam / fig_h], polar=True)
    else:
        fig = ax.figure
        title_pad = 42
    if dpi:
        fig.set_dpi(dpi)

    n = len(dims)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    closed = np.concatenate([ang, ang[:1]])
    y = np.nan_to_num(vals, nan=0.0)
    yc = np.concatenate([y, y[:1]])

    color = conf['radar']
    ax.set_axisbelow(True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.linspace(0, 1, gridlines + 1)[1:])
    ax.grid(color=conf['faint'], linewidth=0.7)
    ax.spines['polar'].set_color(conf['spine'])
    ax.spines['polar'].set_linewidth(0.8)
    ax.set_xticks(ang)

    # 先画填充、折线、顶点和网格，文字统一最后画并抬到数据层之上
    if fill:
        ax.fill(closed, yc, color=color, alpha=fill, zorder=2)
    ax.plot(closed, yc, color=color, linewidth=conf['line_w'], zorder=3)
    ax.scatter(ang, y, s=22, color=color, edgecolors='white', linewidths=0.8,
               zorder=4)

    # 环上要标数值，否则读者不知道最外圈是一还是别的量纲
    ax.set_yticklabels(['%.1f' % v for v in np.linspace(0, 1, gridlines + 1)[1:]])
    ax.set_rlabel_position(18)
    for lab in ax.get_yticklabels():
        lab.set_fontproperties(_font(sz['small'] - 1.2))
        lab.set_color(conf['muted'])
        lab.set_zorder(10)
    labels_ = (['%s %s' % (d, names.get(d, '')) if names.get(d) else d for d in dims]
               if labels else [''] * n)
    ax.set_xticklabels(labels_)
    ax.tick_params(axis='x', pad=labelpad)
    for lab in ax.get_xticklabels():
        lab.set_fontproperties(_font(sz['tick']))
        lab.set_color(conf['ink'])
        lab.set_zorder(10)

    if values:
        # 顶点标数用与折线相同的色，稍向外推，避免压在点上
        for a, v in zip(ang, y):
            ax.text(a, min(v + 0.07, 1.0), value_fmt % v, ha='center', va='center',
                    fontproperties=_font(sz['small']), color=color, zorder=12)

    head = title if title is not None else '%s %s' % (
        _style.t('pmc.radar', lang), docs[target])
    # 极坐标的顶部维度标签从圆外伸出，标题由轴自动避开标签再留一点小间距
    ax.set_title(head, fontproperties=_font(sz['title'], 'bold'),
                 color=conf['ink'], pad=title_pad, zorder=12)
    return fig, ax


_RADAR_DASHES = ('-', '--', '-.', ':')
_RADAR_MARKERS = ('o', 's', '^', 'D', 'v', 'P', 'X')


def _radar_series_styles(count, conf):
    """多条政策曲线的颜色、线型和标记，按顺序自动错开。"""
    palette = conf.get('categorical') or (conf['radar'],)
    out = []
    for i in range(count):
        out.append((palette[i % len(palette)],
                    _RADAR_DASHES[i % len(_RADAR_DASHES)],
                    _RADAR_MARKERS[i % len(_RADAR_MARKERS)]))
    return out


def plot_radar_compare(scores, docs=None, order=None, ax=None, title=None,
                       figsize=(7.2, 4.8), fill=0.0, gridlines=4, labelpad=14,
                       lang=None, style=None, fontsize=None, dpi=None,
                       values=False, labels=True, value_fmt='%.2f',
                       legend=True, markers=True):
    """多份政策叠加在同一张雷达图上比较维度差异。

    每份政策自动分配颜色、线型与顶点标记，颜色取主题分类色板，线型按
    实线、虚线、点划线、点线循环，标记也循环，政策较多时凭组合仍可分。
    径向轴固定0到1，不按单个政策最大值缩放，跨政策比较才成立。

    Parameters
    ----------
    scores : DataFrame
        得分表，含 doc_id、dim_id、score 列。
    docs : list of str, optional
        要比较的政策编号。缺省取得分表里全部政策；传单个字符串时只画
        这一份。未知编号直接报错，不静默跳过。
    order : list of str, optional
        维度顺序，决定扇区次序。
    ax : matplotlib Axes, optional
        给定则画在该极坐标轴上。
    title : str, optional
        缺省为当前语言的“PMC雷达图对比”。
    figsize : tuple
        自建画布尺寸，多政策时在圆下方横向排布图例。
    fill : float
        每条曲线填充透明度，缺省0不填充，避免多条半透明面叠在一起。
    gridlines : int
        径向网格环数。
    labelpad : float
        维度名与圆周的间距，单位点。
    values : bool
        是否在每个顶点标分值。多政策时数值容易互相压住，缺省关闭。
    labels : bool
        是否画维度名。
    value_fmt : str
        顶点分值格式串。
    legend : bool
        是否画政策图例，缺省开启。
    markers : bool
        是否在顶点画标记，缺省开启。

    Returns
    -------
    (figure, axes)
    """
    import pandas as pd

    conf = _style.colors(style)
    sz = _sizes(fontsize)
    table = pd.DataFrame(scores)
    dims = list(order) if order else list(dict.fromkeys(table['dim_id'].tolist()))
    wide = table.pivot_table(index='doc_id', columns='dim_id', values='score',
                             aggfunc='first').reindex(columns=dims)
    all_docs = wide.index.tolist()
    if not dims or not all_docs:
        raise ValueError('得分表为空')
    if docs is None:
        selected = all_docs
    else:
        req = [docs] if isinstance(docs, str) else list(docs)
        if not req:
            raise ValueError('没有可比较的政策')
        by_doc = {str(d): d for d in all_docs}
        missing = [str(d) for d in req if str(d) not in by_doc]
        if missing:
            raise ValueError('得分表缺少政策 %s' % '、'.join(missing))
        selected = [by_doc[str(d)] for d in req]
    names = _names_of(table)

    own_fig = ax is None
    leg_cols = 0
    leg_y = 0.0
    if own_fig:
        fig = _plt().figure(figsize=figsize)
        fig.set_dpi(_style.cfg()['dpi'])
        fig_w, fig_h = fig.get_size_inches()
        label_list = ['%s %s' % (d, names.get(d, '')) if names.get(d) else d
                      for d in dims] if labels else [''] * len(dims)
        max_em = max([_text_em(s) for s in label_list] or [0.0])
        side_in = min(0.22 * fig_w,
                      (labelpad + max_em * sz['tick'] * 0.95 + 4.0) / 72.0)
        title_pad = 6.0
        top_in = (title_pad + sz['title'] * 1.25 + 4.0) / 72.0
        bottom_label_in = (labelpad + sz['tick'] * 1.15 + 4.0) / 72.0
        if legend:
            # 图例移到圆下方横排，多系列按每行最多四个折行
            leg_cols = len(selected) if len(selected) <= 4 else 3
            leg_rows = int(np.ceil(len(selected) / float(leg_cols)))
            leg_h = (leg_rows * (sz['small'] * 1.65 + 4.0) + 4.0) / 72.0
            bottom_in = bottom_label_in + 0.06 + leg_h
        else:
            leg_h = 0.0
            bottom_in = bottom_label_in + 0.04
        avail_w = max(1.2, fig_w - 2.0 * side_in)
        avail_h = max(1.2, fig_h - top_in - bottom_in)
        # 横向对比图给圆形定一个宽度上限，避免为了填满宽画布把图撑得散
        cap = fig_w * (0.48 if legend else 0.56)
        diam = max(1.2, min(avail_w, avail_h, cap))
        x0 = (fig_w - diam) / 2.0 / fig_w
        y0 = bottom_in / fig_h
        ax = fig.add_axes([x0, y0, diam / fig_w, diam / fig_h], polar=True)
        leg_y = (y0 * fig_h - bottom_label_in - 0.03) / fig_h
    else:
        fig = ax.figure
        title_pad = 42
    if dpi:
        fig.set_dpi(dpi)

    n = len(dims)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    closed = np.concatenate([ang, ang[:1]])

    ax.set_axisbelow(True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.linspace(0, 1, gridlines + 1)[1:])
    ax.grid(color=conf['faint'], linewidth=0.7)
    ax.spines['polar'].set_color(conf['spine'])
    ax.spines['polar'].set_linewidth(0.8)
    ax.set_xticks(ang)

    styles = _radar_series_styles(len(selected), conf)
    for doc_id, (color, ls, marker) in zip(selected, styles):
        vals = wide.loc[doc_id].to_numpy(dtype='float64')
        y = np.nan_to_num(vals, nan=0.0)
        yc = np.concatenate([y, y[:1]])
        if fill:
            ax.fill(closed, yc, color=color, alpha=fill, zorder=2)
        ax.plot(closed, yc, color=color, linestyle=ls,
                linewidth=conf['line_w'], marker=marker if markers else None,
                markersize=4.5, markerfacecolor=color,
                markeredgecolor='white', markeredgewidth=0.7,
                markevery=list(range(n)), label=str(doc_id),
                zorder=3, clip_on=False)
        if values:
            for a, v in zip(ang, y):
                ax.text(a, min(v + 0.07, 1.0), value_fmt % v, ha='center',
                        va='center', fontproperties=_font(sz['small']),
                        color=color, zorder=15)

    ax.set_yticklabels(['%.1f' % v for v in np.linspace(0, 1, gridlines + 1)[1:]])
    ax.set_rlabel_position(18)
    for lab in ax.get_yticklabels():
        lab.set_fontproperties(_font(sz['small'] - 1.2))
        lab.set_color(conf['muted'])
        lab.set_zorder(10)
    labels_ = (['%s %s' % (d, names.get(d, '')) if names.get(d) else d for d in dims]
               if labels else [''] * n)
    ax.set_xticklabels(labels_)
    ax.tick_params(axis='x', pad=labelpad)
    for lab in ax.get_xticklabels():
        lab.set_fontproperties(_font(sz['tick']))
        lab.set_color(conf['ink'])
        lab.set_zorder(10)

    if legend:
        handles, texts = ax.get_legend_handles_labels()
        if own_fig:
            leg = fig.legend(handles, texts, loc='upper center',
                             bbox_to_anchor=(0.5, leg_y), ncol=leg_cols,
                             frameon=False, prop=_font(sz['small']),
                             labelspacing=0.4, handlelength=2.4,
                             handletextpad=0.6, columnspacing=1.8,
                             borderaxespad=0.0)
        else:
            leg = ax.legend(handles, texts, loc='center left',
                            bbox_to_anchor=(1.12, 0.5), frameon=False,
                            prop=_font(sz['small']), labelspacing=0.6,
                            handlelength=2.6, borderaxespad=0.0)
        for text in leg.get_texts():
            text.set_color(conf['ink'])

    head = title if title is not None else _style.t('pmc.radar_compare', lang)
    ax.set_title(head, fontproperties=_font(sz['title'], 'bold'),
                 color=conf['ink'], pad=title_pad, zorder=12)
    return fig, ax


def plot_scores(scores, order=None, ax=None, cmap=None, annotate=True,
                title=None, figsize=None, names=True, lang=None, style=None,
                fontsize=None, dpi=None, footnote_size=None, footnote_color=None):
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
    cmap : str, optional
    annotate : bool
        是否写格内分值。
    title : str, optional
    figsize : tuple, optional
    names : bool
        轴下是否给变量编号与维度名的对照行。刻度本身只放编号，九个四字
        维度名横排会挤成一串；不需要对照时关掉，省一行留白。
    footnote_size : float, optional
        对照行字号，单位点。缺省按基准字号的一点不到派生，比刻度略大，
        和格内数字形成主次。
    footnote_color : str, optional
        对照行文字颜色。缺省取当前配色的主文字色，不随次要说明一起压灰。
    """
    conf = _style.colors(style)
    sz = _sizes(fontsize)
    cmap = cmap or conf['div']
    table = scores.copy() if hasattr(scores, 'copy') else scores
    dims = list(order) if order else list(dict.fromkeys(table['dim_id'].tolist()))
    wide = table.pivot_table(index='doc_id', columns='dim_id', values='score',
                             aggfunc='first').reindex(columns=dims)
    total = wide.sum(axis=1, min_count=1)
    wide = wide.loc[total.sort_values(ascending=False).index]

    dim_names = _names_of(table) if names else {}
    note_active = bool(dim_names) and any(
        str(dim_names.get(d, '') or '').strip() for d in dims)
    note_size = sz['base'] * 0.96 if footnote_size is None else float(footnote_size)
    note_color = conf['ink'] if footnote_color is None else footnote_color
    note_space = 1.45
    scale = _scale()
    pad_pt = 1.25 * (sz['tick'] + sz['label']) * scale + 12.0

    own_fig = ax is None
    base_h = max(2.4, 0.34 * len(wide) + 1.2)
    width = float(figsize[0]) if figsize else 5.0
    height = float(figsize[1]) if figsize else base_h
    fig, ax = _canvas(ax, (width, height))

    avail_w = _available_width(ax)
    rows = _footnote_rows(dims, dim_names, note_size * scale,
                          max_width=avail_w, per_line=5) if note_active else []
    n_rows = len(rows)
    note_h_pt = n_rows * note_size * scale * note_space
    bottom_pt = pad_pt + note_h_pt + 6.0 if n_rows else 0.0
    if own_fig and n_rows:
        if figsize is None:
            # 保住热力图本身的格子高度，只把脚注需要的空间加到画布底部
            new_h = (0.77 * base_h + bottom_pt / 72.0) / 0.88
            fig.set_size_inches(width, new_h)
        h_pt = fig.get_figheight() * 72.0
        fig.subplots_adjust(bottom=min(0.68, max(0.08, bottom_pt / h_pt)))
    if dpi:
        fig.set_dpi(dpi)

    arr = wide.to_numpy(dtype=float)
    im = ax.imshow(arr, cmap=cmap, vmin=0.0, vmax=1.0, aspect='auto')
    if annotate:
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                v = arr[i, j]
                if not np.isfinite(v):
                    continue
                ax.text(j, i, '%.2f' % v, ha='center', va='center',
                        fontsize=sz['annot'],
                        color=matrix_text_color(im.cmap, v, 0.0, 1.0,
                                                dark=conf['ink']),
                        fontproperties=_font(sz['annot']))

    _grid_lines(ax, arr.shape[0], arr.shape[1], lw=0.9)
    _mark_missing(ax, arr, conf)
    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels([str(d) for d in dims])
    ax.set_yticks(range(len(wide)))
    ax.set_yticklabels([str(d) for d in wide.index])
    ax.tick_params(length=0)
    _tick_font(ax, sz['tick'])
    ax.set_xlabel(_style.t('pmc.dim', lang), fontproperties=_font(sz['tick']),
                  labelpad=5, color=conf['muted'])
    ax.set_title(title or _style.t('pmc.dim_score', lang),
                 fontproperties=_font(sz['title'], 'bold'), color=conf['ink'],
                 pad=9)
    for spine in ax.spines.values():
        spine.set_color(conf['spine'])
        spine.set_linewidth(0.8)
    cb = _style.colorbar(fig, im, ax=ax, label=_style.t('common.score', lang),
                         size=sz['small'], fraction=0.035, pad=0.02, lang=lang)
    if note_active:
        _dim_footnote(ax, dims, dim_names, size=note_size, color=note_color,
                      pad=-pad_pt, linespacing=note_space, max_width=avail_w,
                      align='center')
    return fig, ax


def plot_pmc(index, ax=None, annotate=True, title=None, figsize=None, ref=True,
             lang=None, style=None, fontsize=None, dpi=None, xlim=None):
    """指数条形图，条按分级着色。

    条形从0起，不从最小值起，截断起点会把微小差异画成巨大落差。三条分级
    阈值线按维度数换算到指数刻度：九个维度时 0.9、0.7、0.5 分别落在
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
    xlim : tuple, optional
        横轴范围，缺省按最高值留出注释宽度。
    """
    from ._index import grade

    conf = _style.colors(style)
    sz = _sizes(fontsize)
    frame = index if 'grade' in getattr(index, 'columns', []) else grade(index)
    frame = frame.sort_values('pmc', ascending=True)

    fig, ax = _canvas(ax, figsize or (6.0, max(2.6, 0.46 * len(frame) + 1.4)))
    if dpi:
        fig.set_dpi(dpi)

    bar_colors = [GRADE_COLOR.get(g, '#9A9A9A') for g in frame['grade']]
    bars = ax.barh([str(d) for d in frame['doc_id']], frame['pmc'].fillna(0.0),
                   color=bar_colors, height=0.55, edgecolor='none', zorder=3)
    if annotate:
        for rect, v, g, lab in zip(bars, frame['pmc'].tolist(),
                                   frame['grade'].tolist(), frame['label'].tolist()):
            if not np.isfinite(v):
                continue
            tail = _style.t('pmc.grade.%s' % g, lang) if g in _GRADE_KEY else (lab or '')
            text = ('%.2f' % v) + (' ' + tail if tail else '')
            ax.text(rect.get_width() + 0.06, rect.get_y() + rect.get_height() / 2,
                    text, va='center', ha='left', fontsize=sz['small'],
                    fontproperties=_font(sz['small']), color=conf['ink'],
                    zorder=4)

    vals = frame['pmc'].to_numpy(dtype=float)
    top = float(np.nanmax(vals)) if len(vals) and np.isfinite(vals).any() else 1.0
    dims = frame['n_dims'].dropna().unique() if 'n_dims' in frame.columns else []
    k = float(dims[0]) if len(dims) == 1 else None
    # 条末要写「数值 等级」，右端留够注释的宽，不然字贴轴框
    xhi = max(top * 1.20, top + 1.0, 1.05)
    if ref and k:
        xhi = max(xhi, k * 0.9 * 1.02)
    ax.set_xlim(*xlim) if xlim else ax.set_xlim(0, xhi)
    if ref and k:
        marks = ((0.9, 'pmc.grade.perfect'), (0.7, 'pmc.grade.good'),
                 (0.5, 'pmc.grade.acceptable'))
        for r, key in marks:
            y = r * k
            ax.axvline(y, color=conf['faint'], linestyle=(0, (2, 2)),
                       linewidth=0.9, zorder=1)
            ax.text(y, 1.012, '%s %.1f' % (_style.t(key, lang), y),
                    transform=ax.get_xaxis_transform(),
                    ha='right' if y > 0.86 * xhi else 'center', va='bottom',
                    fontsize=sz['small'] - 0.6, color=conf['muted'],
                    fontproperties=_font(sz['small'] - 0.6))
    ax.set_xlabel(_style.t('pmc.index_value', lang), fontproperties=_font(sz['label']))
    ax.tick_params(axis='y', length=0)
    _tick_font(ax, sz['tick'])
    ax.set_title(title or _style.t('pmc.index', lang),
                 fontproperties=_font(sz['title'], 'bold'), pad=21)
    _style.decorate(ax, style, spines=('top', 'right'))
    return fig, ax


def plot_compare(result, ax=None, title=None, figsize=None, annotate=True,
                 lang=None, style=None, fontsize=None, dpi=None):
    """机器编码对参照的精确率、召回率、F1，分组条形。

    三项一起画，因为单看任何一项都能被操纵：全判1召回率满分，全判0精确
    率满分。三根条并排，短板立刻显现。图例放到画布上方，压在柱子上会挡
    住最高的那根。
    """
    conf = _style.colors(style)
    sz = _sizes(fontsize)
    own = ax is None
    table = result['table'] if isinstance(result, dict) else result
    if table is None or len(table) == 0:
        raise ValueError('没有可比对的指标')
    metrics = ['precision', 'recall', 'f1']
    labels = [_style.t('pmc.%s' % m, lang) for m in metrics]
    palette = conf['categorical']
    colors = list(palette[:3])

    fig, ax = _canvas(ax, figsize or (5.0, 3.1))
    if dpi:
        fig.set_dpi(dpi)

    x = np.arange(len(table))
    width = 0.26
    for i, (m, lab, c) in enumerate(zip(metrics, labels, colors)):
        vals = table[m].to_numpy(dtype=float)
        bars = ax.bar(x + (i - 1) * width, vals, width, label=lab, color=c,
                      edgecolor='none', zorder=3)
        for rect, v in zip(bars, vals):
            if np.isfinite(v):
                if annotate:
                    ax.text(rect.get_x() + rect.get_width() / 2, v + 0.02,
                            '%.2f' % v, ha='center', va='bottom',
                            fontsize=sz['small'],
                            fontproperties=_font(sz['small']), color=conf['muted'])
                continue
            # 分母为零时精确率、F1 没有定义，NaN 的柱高画不出来，位置照样
            # 留出来标个短横，免得读图的人以为是程序漏画了一根柱。
            ax.text(rect.get_x() + rect.get_width() / 2, 0.02, '—',
                    ha='center', va='bottom', fontsize=sz['annot'],
                    fontproperties=_font(sz['annot']), color=conf['muted'])

    ax.set_xticks(x)
    # 横向按分组数钉死，NaN 的柱不参与自动缩放，否则整组柱被裁到轴外。
    ax.set_xlim(-0.55, len(table) - 0.45)
    names = [_style.t('pmc.method.%s' % str(v), lang) for v in table['method']]
    if 'kappa' in table.columns:
        # kappa 修掉了水平一致，光看精确率会被常判某一类刷高分。
        names = ['%s\n%s=%.2f' % (n, _style.t('assess.kappa', lang), k)
                 if np.isfinite(k) else n
                 for n, k in zip(names, table['kappa'].to_numpy(dtype=float))]
    ax.set_xticklabels(names)
    _tick_font(ax, sz['tick'] + 0.4)
    ax.set_ylim(0, 1.10)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel(_style.t('pmc.metric', lang), fontproperties=_font(sz['label']))
    # 图例放右侧图外：柱高顶到 1.0，横排图例压在柱子上；标题也要让位，
    # 三者叠在顶部时读者分不清哪行是什么
    ax.legend(prop=_font(sz['small']), frameon=False, ncol=1, loc='center left',
              bbox_to_anchor=(1.01, 0.5), borderaxespad=0.0, handlelength=1.1,
              handletextpad=0.4, labelspacing=0.6)
    ax.set_title(title or _style.t('pmc.compare', lang),
                 fontproperties=_font(sz['title'], 'bold'), pad=12)
    _style.decorate(ax, style, spines=('top', 'right'))
    if 'n_cells' in table.columns:
        n = int(table['n_cells'].iloc[0])
        ax.annotate(_style.t('pmc.cells', lang).replace('%d', str(n)),
                    xy=(0.5, 0.0), xycoords='axes fraction',
                    xytext=(0, -46), textcoords='offset points',
                    ha='center', va='top', fontsize=sz['small'],
                    color=conf['muted'], annotation_clip=False,
                    fontproperties=_font(sz['small']))
    if own:
        # 图例在轴外右侧，脚注在轴下，两者都要靠边距让出来，否则
        # notebook 内联显示时按轴框裁切，脚注和图例直接看不见
        fig.subplots_adjust(left=0.13, right=0.80, top=0.87, bottom=0.30)
    return fig, ax