# -*- coding: utf-8 -*-
"""静态与交互出图。

出版图一律走 matplotlib，交互与三维走 plotly。所有函数都接受
外部 ax 或 fig，方便嵌进子图或已有版式；不调 show，也不改全局
字体与 rcParams，避免影响调用方自己的图。

多边形用 Path 拼环，外环正向、内环反向，靠 nonzero 规则留洞，
行政区带飞地或湖泊时不会被整块填死。
"""

import numpy as np

from .._draw import luminance as _luminance
from .._draw import text_ink  # 对外仍从 geo.viz 暴露，保持既有调用不变
from ._deps import require


def _plt():
    return require('matplotlib.pyplot', extra='geo')


CHINESE_FONTS = [
    'Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC',
    'PingFang SC', 'WenQuanYi Zen Hei', 'Heiti SC',
]

# 主题只管底板、墨色与字号，不改数据色。数据色由 cmap 决定，
# 主题换掉 cmap 会让同一批数据在不同图里读出不同含义
THEMES = {
    'paper': {
        'face': '#ffffff', 'ink': '#1a1a1a', 'muted': '#8a8a8a',
        'font_scale': 1.0, 'frame': False,
    },
    'ink': {
        'face': '#ffffff', 'ink': '#111111', 'muted': '#767676',
        'font_scale': 1.0, 'frame': True,
    },
    'dark': {
        'face': '#111820', 'ink': '#f2f2f2', 'muted': '#b6bfc8',
        'font_scale': 1.0, 'frame': False,
    },
    'warm': {
        'face': '#fbf7f0', 'ink': '#2b2018', 'muted': '#8d7a66',
        'font_scale': 1.0, 'frame': False,
    },
}


def get_theme(name='paper'):
    """取主题配置，接受名字或直接传一份配置。

    未知名字按 paper 处理并给出警告式的静默回退，出图脚本不该
    因为主题名拼错就中断整条流程。
    """
    if isinstance(name, dict):
        base = dict(THEMES['paper'])
        base.update(name)
        return base
    return dict(THEMES.get(name or 'paper', THEMES['paper']))


def _apply_theme(fig, ax, theme):
    """把主题铺到画布上，返回配置供后续取墨色。"""
    th = get_theme(theme)
    fig.patch.set_facecolor(th['face'])
    ax.set_facecolor(th['face'])
    for side, spine in ax.spines.items():
        spine.set_visible(th['frame'])
        if th['frame']:
            spine.set_color(th['muted'])
            spine.set_linewidth(0.6)
    ax.tick_params(colors=th['ink'], labelsize=8 * th['font_scale'])
    for text in (ax.title, ax.xaxis.label, ax.yaxis.label):
        text.set_color(th['ink'])
    return th


def _th(fig, ax, theme=None, style=None, fontsize=None, lang=None):
    """取底板配置，并把主题层的配色与字号接进来。

    geo 自带一套底板主题，主题层管的是墨色、字号与语言。两者不冲突：
    theme 决定底色与是否画框，style 只覆盖墨色与参考线色，fontsize 直接
    给出基准磅数，缺省沿用 theme 的 8 磅基准。
    """
    from .. import _style

    _style.ensure_minus(lang)
    frame = get_theme(theme)
    if theme is not None:
        frame = _apply_theme(fig, ax, theme)
    if style is not None:
        conf = _style.colors(style)
        frame = dict(frame)
        frame['ink'] = conf['ink']
        frame['muted'] = conf['muted']
    if fontsize is not None:
        frame = dict(frame)
        frame['font_scale'] = float(fontsize) / 8.0
    return frame


def _fp(lang, size, weight='normal'):
    """按当前语言取字体属性，逐文本对象挂上，不靠全局 rcParams。"""
    from .. import _style

    return _style.font(size, weight, lang=lang)


def use_chinese_font(family=None):
    """把中文字体放到 sans-serif 首位，解决图上中文变方框。

    只改字体族与负号字形，其余 rcParams 不动。找不到候选字体时
    返回 None 并保持原设置，由调用方决定是否提示安装字体。
    """
    plt = _plt()
    font_manager = require('matplotlib.font_manager', extra='geo')

    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = [family] if family else CHINESE_FONTS
    picked = next((name for name in candidates if name and name in available), None)
    if picked is None:
        return None

    current = list(plt.rcParams.get('font.sans-serif', []))
    if picked in current:
        current.remove(picked)
    plt.rcParams['font.sans-serif'] = [picked] + current
    plt.rcParams['axes.unicode_minus'] = False
    return picked


def _patches():
    return require('matplotlib.patches', extra='geo')


def _colors():
    return require('matplotlib.colors', extra='geo')


def _signed_area(ring):
    x = ring[:, 0]
    y = ring[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _orient_ring(ring, ccw=True):
    if (_signed_area(ring) > 0) != ccw:
        return ring[::-1]
    return ring


def _polygons_of(geom):
    """摊平几何里的所有面，飞地与集合都按面处理。"""
    if geom is None:
        return []
    kind = geom.geom_type
    if kind == 'Polygon':
        return [geom]
    if kind == 'MultiPolygon':
        return list(geom.geoms)
    if kind == 'GeometryCollection':
        out = []
        for part in geom.geoms:
            out.extend(_polygons_of(part))
        return out
    return []


def _polygon_rings(poly):
    rings = [_orient_ring(np.asarray(poly.exterior.coords, dtype='float64'), True)]
    for interior in poly.interiors:
        rings.append(_orient_ring(np.asarray(interior.coords, dtype='float64'), False))
    return rings


def _rings_to_path(rings):
    path_cls = require('matplotlib.path', extra='geo').Path
    verts = []
    codes = []
    for ring in rings:
        ring = np.asarray(ring, dtype='float64')
        if ring.shape[0] < 3:
            continue
        if not np.allclose(ring[0], ring[-1]):
            ring = np.vstack([ring, ring[0]])
        code = np.full(ring.shape[0], path_cls.LINETO, dtype=np.uint8)
        code[0] = path_cls.MOVETO
        code[-1] = path_cls.CLOSEPOLY
        verts.append(ring)
        codes.append(code)
    if not verts:
        return None
    return path_cls(np.vstack(verts), np.concatenate(codes))


def _unit_frame(units, id_field=None):
    """把单元数据统一成带 unit_id 与 geometry 两列的表。"""
    pandas = require('pandas')

    if hasattr(units, 'columns') and 'geometry' in list(units.columns):
        frame = units
        if id_field is not None and id_field in frame.columns:
            key = id_field
        elif 'unit_id' in frame.columns:
            key = 'unit_id'
        else:
            frame = frame.copy()
            frame['unit_id'] = np.arange(len(frame))
            key = 'unit_id'
        if key != 'unit_id':
            frame = frame.rename(columns={key: 'unit_id'})
        return frame

    from .units import _normalize_units

    ids, geoms = _normalize_units(units, id_field)
    return pandas.DataFrame({'unit_id': ids, 'geometry': geoms})


def _value_map(table, value_col, id_field=None, time=None):
    """取单元编号到数值的映射，多级索引时按时间切一刀。"""
    frame = table
    if not hasattr(frame, 'columns'):
        raise TypeError('table 需要是表')

    frame = frame.reset_index()
    if 'time' in frame.columns:
        if time is None:
            slices = frame['time'].dropna().unique()
            if len(slices) > 1:
                raise ValueError('表含 %d 个时间切片，请用 time 指定其中一期' % len(slices))
        else:
            frame = frame[frame['time'] == time]
    if frame.empty:
        raise ValueError('按给定时间切片后没有数据')

    key = id_field if id_field is not None and id_field in frame.columns else None
    if key is None:
        key = 'unit_id' if 'unit_id' in frame.columns else None
    if key is None:
        raise ValueError('表里找不到单元编号列')

    if value_col not in frame.columns:
        raise KeyError(value_col)

    return dict(zip(frame[key].tolist(), frame[value_col].tolist()))


def _unit_bounds(uframe):
    minx = np.inf
    miny = np.inf
    maxx = -np.inf
    maxy = -np.inf
    for geom in uframe['geometry']:
        if geom is None:
            continue
        bx0, by0, bx1, by1 = geom.bounds
        minx = min(minx, bx0)
        miny = min(miny, by0)
        maxx = max(maxx, bx1)
        maxy = max(maxy, by1)
    if not np.isfinite(minx):
        raise ValueError('单元没有有效范围')
    return minx, miny, maxx, maxy


def _setup_map_axes(ax, bounds, aspect):
    minx, miny, maxx, maxy = bounds
    padx = (maxx - minx) * 0.02
    pady = (maxy - miny) * 0.02
    ax.set_xlim(minx - padx, maxx + padx)
    ax.set_ylim(miny - pady, maxy + pady)
    if aspect == 'equal':
        ax.set_aspect('equal', adjustable='box')
    ax.set_axis_off()


def plot_outline(units, ax=None, facecolor='#f1f2f4', edgecolor='#9aa3ad',
                 linewidth=0.7, theme=None, figsize=None, title=None,
                 id_field=None, missing_color=None, lang=None, style=None,
                 fontsize=None, dpi=None):
    """只画轮廓的底图，供散点、气泡、缓冲图垫在下面。

    不填数值时不走填色图，因为填色图要求每单元都有值；这里把
    行政区当作背景板，边界线用来读点位落在哪个区。
    """
    plt = _plt()
    patches = _patches()

    uframe = _unit_frame(units, id_field)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    th = _th(fig, ax, theme, style, fontsize, lang)

    for _, row in uframe.iterrows():
        geom = row['geometry']
        for poly in _polygons_of(geom):
            path = _rings_to_path(_polygon_rings(poly))
            if path is None:
                continue
            ax.add_patch(patches.PathPatch(path, facecolor=facecolor,
                                           edgecolor=edgecolor,
                                           linewidth=linewidth, zorder=1))

    _setup_map_axes(ax, _unit_bounds(uframe), 'equal')
    if title:
        ax.set_title(title, color=th['ink'],
                     fontproperties=_fp(lang, 13 * th['font_scale'], 'bold'))
    if dpi:
        fig.set_dpi(dpi)
    return fig, ax


def _annotate_mode(flag):
    """把 annotate 的几种写法统一成 value / name / both / none。

    布尔是旧接口，True 等价 value，保持默认行为不变；字符串是增量，
    区名与数值两行压在同一格里时用 both。
    """
    if flag is True:
        return 'value'
    if not flag:
        return 'none'
    text = str(flag).lower()
    if text in ('value', 'name', 'both', 'none'):
        return text
    raise ValueError('annotate 只接受 True、False、value、name、both')


def plot_choropleth(table, units, value_col, ax=None, cmap='viridis',
                    vmin=None, vmax=None, edgecolor='white', linewidth=0.4,
                    missing_color='#ececec', title=None, colorbar=True,
                    id_field=None, time=None, aspect='equal', figsize=None,
                    label=None, theme=None, annotate=False,
                    annotate_fmt='{:.2f}', annotate_fontsize=8,
                    annotate_min_area=0.0, annotate_stroke=False, outline=None,
                    outline_color='#8c96a0', outline_width=1.0, alpha=1.0,
                    lang=None, style=None, fontsize=None, dpi=None):
    """单元填色图，用于单期主题占比、情感均值或热点分级。

    没有数值的单元用浅灰填充，和真实低值区分开；这比把空值当
    零更能骗过眼睛，所以缺失一律单独上色。
    """
    plt = _plt()
    patches = _patches()
    colors_m = _colors()

    uframe = _unit_frame(units, id_field)
    vmap = _value_map(table, value_col, id_field, time)

    values = np.array([v for v in vmap.values() if v is not None and np.isfinite(v)], dtype='float64')
    if values.size == 0:
        raise ValueError('没有可画的数值')
    lo = float(np.nanmin(values)) if vmin is None else float(vmin)
    hi = float(np.nanmax(values)) if vmax is None else float(vmax)
    if hi <= lo:
        hi = lo + 1e-9

    norm = colors_m.Normalize(vmin=lo, vmax=hi)
    cmap_obj = plt.get_cmap(cmap)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    th = _th(fig, ax, theme, style, fontsize, lang)

    for _, row in uframe.iterrows():
        geom = row['geometry']
        value = vmap.get(row['unit_id'])
        if value is None or not np.isfinite(value):
            face = missing_color
        else:
            face = cmap_obj(norm(value))
        for poly in _polygons_of(geom):
            path = _rings_to_path(_polygon_rings(poly))
            if path is None:
                continue
            ax.add_patch(patches.PathPatch(path, facecolor=face,
                                           edgecolor=edgecolor,
                                           linewidth=linewidth, alpha=alpha))
        # 文字压在色块上，字色跟面走，深色块用白字，浅色块用黑字
        mode = _annotate_mode(annotate)
        if mode != 'none' and geom.area >= annotate_min_area:
            parts = []
            if mode in ('value', 'both') and value is not None and np.isfinite(value):
                parts.append(annotate_fmt.format(value))
            if mode in ('name', 'both'):
                parts.append(str(row['unit_id']))
            if parts:
                point = geom.centroid
                ink = text_ink(face)
                extra = {}
                if annotate_stroke:
                    # 描边只能配深色字，白字加白边会糊成一团；
                    # 白描边同时把黑字从色块里拎出来，深红块上也读得清
                    peff = require('matplotlib.patheffects', extra='geo')
                    ink = '#1a1a1a'
                    extra['path_effects'] = [
                        peff.withStroke(linewidth=2.4, foreground='white')]
                ax.text(point.x, point.y, '\n'.join(parts),
                        ha='center', va='center',
                        fontproperties=_fp(lang, annotate_fontsize * th['font_scale']),
                        color=ink, zorder=6, **extra)

    # 底图只描边，叠在单元之上，格网越出行政区时能看出边界在哪
    bounds = _unit_bounds(uframe)
    if outline is not None:
        pandas = require('pandas')
        from .units import _normalize_units

        _, out_geoms = _normalize_units(outline)
        for geom in out_geoms:
            for poly in _polygons_of(geom):
                path = _rings_to_path(_polygon_rings(poly))
                if path is None:
                    continue
                ax.add_patch(patches.PathPatch(path, facecolor='none',
                                               edgecolor=outline_color,
                                               linewidth=outline_width,
                                               zorder=5))
        # 视野取格网与底图的并集，否则底图被裁掉一半
        ob = _unit_bounds(pandas.DataFrame({'unit_id': list(range(len(out_geoms))),
                                            'geometry': out_geoms}))
        bounds = (min(bounds[0], ob[0]), min(bounds[1], ob[1]),
                  max(bounds[2], ob[2]), max(bounds[3], ob[3]))

    _setup_map_axes(ax, bounds, aspect)
    if title:
        ax.set_title(title, color=th['ink'],
                     fontproperties=_fp(lang, 13 * th['font_scale'], 'bold'))

    if colorbar:
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap_obj)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, shrink=0.68)
        cb.ax.tick_params(colors=th['ink'], labelsize=8 * th['font_scale'])
        cb.ax.set_title(label or value_col, color=th['ink'], pad=6,
                        fontproperties=_fp(lang, 8 * th['font_scale']))
    if dpi:
        fig.set_dpi(dpi)
    return fig, ax


def plot_kde(grid, ax=None, cmap='magma', levels=12, title=None,
             figsize=None, colorbar=True, linewidths=0.3, mask_ratio=0.0,
             theme=None, coords='lonlat', lang=None, style=None, fontsize=None,
             dpi=None, cbar_label=None):
    """核密度等值线或热力，输入直接用 kde_grid 的结果。

    kde_grid 同时返回米制网格 x、y 与经纬度网格 lon、lat。画在边界底图
    上必须用经纬度，否则两侧坐标系不同个单位，底图会被压成原点附近一个
    点。coords 默认 lonlat，画纯米制剖面时才改成 xy。

    经纬度网格按度数画，不做投影变换，形状会随纬度有轻微拉伸；
    要严格等面积请先把坐标转成米制再调 kde_grid。

    mask_ratio 低于峰值该比例的区域不填色。密度为零的格子如果
    参加分级，会被涂成最低色，看起来像一块黑底，等值线也会在
    空白处绕出与数据无关的轮廓。
    """
    plt = _plt()

    if coords not in ('lonlat', 'xy'):
        raise ValueError("coords 只接受 'lonlat' 与 'xy'，收到 %r" % (coords,))
    if coords == 'lonlat':
        if 'lon' not in grid or 'lat' not in grid:
            raise ValueError('coords=lonlat 需要 grid 里有 lon 与 lat')
        x = np.asarray(grid['lon'], dtype='float64')
        y = np.asarray(grid['lat'], dtype='float64')
    elif 'x' in grid:
        x = np.asarray(grid['x'], dtype='float64')
        y = np.asarray(grid['y'], dtype='float64')
    else:
        x = np.asarray(grid['lon'], dtype='float64')
        y = np.asarray(grid['lat'], dtype='float64')
    z = np.asarray(grid['density'], dtype='float64')
    if z.ndim != 2 or z.shape != (x.size, y.size):
        z = z.T

    xx, yy = np.meshgrid(x, y, indexing='ij')

    peak = float(np.nanmax(z)) if z.size else 0.0
    cut = peak * float(mask_ratio)
    if cut > 0:
        z = np.ma.masked_less_equal(z, cut)
    else:
        z = np.ma.masked_less_equal(z, 0.0)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    th = _th(fig, ax, theme, style, fontsize, lang)

    mesh = ax.contourf(xx, yy, z, levels=levels, cmap=cmap)
    if linewidths and linewidths > 0:
        ax.contour(xx, yy, z, levels=levels, colors='white',
                   linewidths=linewidths, alpha=0.5)

    ax.set_aspect('equal', adjustable='box')
    ax.set_axis_off()
    if title:
        ax.set_title(title, color=th['ink'],
                     fontproperties=_fp(lang, 13 * th['font_scale'], 'bold'))
    if colorbar:
        from .. import _style

        cb = fig.colorbar(mesh, ax=ax, shrink=0.68)
        cb.ax.tick_params(colors=th['ink'], labelsize=8 * th['font_scale'])
        cb.ax.set_title(cbar_label or _style.t('geo.density_unit', lang),
                        color=th['ink'], pad=6,
                        fontproperties=_fp(lang, 8 * th['font_scale']))
    if dpi:
        fig.set_dpi(dpi)
    return fig, ax


HOTSPOT_COLORS = [
    ('极显著热点', '#b2182b'),
    ('显著热点', '#ef8a62'),
    ('边缘热点', '#fddbc7'),
    ('不显著', '#dcdcdc'),
    ('边缘冷点', '#d1e5f0'),
    ('显著冷点', '#67a9cf'),
    ('极显著冷点', '#2166ac'),
]

# 档位中文名到文案键的映射，出图时按语言取词，数据里的标签保持中文不变
_HOTSPOT_KEY = {
    '极显著热点': 'geo.hot.ext_hot', '显著热点': 'geo.hot.sig_hot',
    '边缘热点': 'geo.hot.marg_hot', '不显著': 'geo.hot.ns',
    '边缘冷点': 'geo.hot.marg_cold', '显著冷点': 'geo.hot.sig_cold',
    '极显著冷点': 'geo.hot.ext_cold',
}


def classify_hotspot(z, alpha=0.05):
    """把 z 分数切成七级，返回标签数组与临界值。

    边缘一档固定取 10% 双尾，显著与极显著随 alpha 走，这样出图
    图例与统计检验的口径一致，不会出现图上标红但 p 大于阈值。
    """
    from scipy import stats as sps

    arr = np.asarray(z, dtype='float64')
    crit = float(sps.norm.ppf(1.0 - alpha / 2.0))
    crit_mid = float(sps.norm.ppf(1.0 - 0.10 / 2.0))
    crit_ext = float(sps.norm.ppf(1.0 - alpha / 20.0))
    # alpha 大于 0.1 时边缘档会宽过显著档，压到同一临界，避免档位交叉
    crit_mid = min(crit_mid, crit)

    labels = np.array(['不显著'] * arr.size, dtype=object)
    finite = np.isfinite(arr)
    labels[finite & (arr >= crit_mid)] = '边缘热点'
    labels[finite & (arr >= crit)] = '显著热点'
    labels[finite & (arr >= crit_ext)] = '极显著热点'
    labels[finite & (arr <= -crit_mid)] = '边缘冷点'
    labels[finite & (arr <= -crit)] = '显著冷点'
    labels[finite & (arr <= -crit_ext)] = '极显著冷点'
    return labels, {'crit': crit, 'crit_mid': crit_mid, 'crit_ext': crit_ext}


def plot_hotspot(table, units, z_col='z', ax=None, alpha=0.05,
                 edgecolor='white', linewidth=0.4, title=None,
                 id_field=None, time=None, figsize=None, legend=True,
                 aspect='equal', theme=None, legend_outside=True,
                 annotate=False, annotate_fontsize=7,
                 annotate_min_area=0.0, lang=None, style=None, fontsize=None,
                 dpi=None, ncol=1):
    """按 Gi* 的 z 分数画七级热点图，图例固定颜色顺序。

    图例默认挂在画布右侧外面：七档加一档无数据共八个条目，放在
    图内要么压住边缘单元，要么缩成两列挤在角落，都看不清。
    """
    plt = _plt()
    patches = _patches()
    colors_m = _colors()
    mpatches = require('matplotlib.patches', extra='geo')

    uframe = _unit_frame(units, id_field)
    vmap = _value_map(table, z_col, id_field, time)

    ids = list(vmap.keys())
    zvals = np.array([vmap[k] for k in ids], dtype='float64')
    labels, _ = classify_hotspot(zvals, alpha=alpha)
    label_map = dict(zip(ids, labels.tolist()))

    color_map = dict(HOTSPOT_COLORS)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    th = _th(fig, ax, theme, style, fontsize, lang)

    for _, row in uframe.iterrows():
        geom = row['geometry']
        label = label_map.get(row['unit_id'])
        face = color_map.get(label, '#ffffff')
        for poly in _polygons_of(geom):
            path = _rings_to_path(_polygon_rings(poly))
            if path is None:
                continue
            ax.add_patch(patches.PathPatch(path, facecolor=face,
                                           edgecolor=edgecolor,
                                           linewidth=linewidth))
        if annotate and row['unit_id'] in vmap:
            value = vmap[row['unit_id']]
            # 中心城区面积小，标注会互相压住，按面积门槛略过
            if (value is not None and np.isfinite(value)
                    and float(geom.area) >= float(annotate_min_area)):
                point = geom.centroid
                ax.text(point.x, point.y, '%+.2f' % float(value),
                        ha='center', va='center',
                        fontproperties=_fp(lang, annotate_fontsize * th['font_scale']),
                        color=text_ink(face), zorder=6)

    _setup_map_axes(ax, _unit_bounds(uframe), aspect)
    if title:
        ax.set_title(title, color=th['ink'],
                     fontproperties=_fp(lang, 13 * th['font_scale'], 'bold'))

    if legend:
        from .. import _style

        handles = [mpatches.Patch(facecolor=c, edgecolor=edgecolor,
                                  label=_style.t(_HOTSPOT_KEY.get(n, n), lang))
                   for n, c in HOTSPOT_COLORS]
        handles.append(mpatches.Patch(facecolor='#e8e8e8', edgecolor='#bbbbbb',
                                      label=_style.t('geo.no_data', lang)))
        if legend_outside:
            ax.legend(handles=handles, loc='upper left',
                      bbox_to_anchor=(1.01, 1.0), frameon=False,
                      prop=_fp(lang, 8 * th['font_scale']), ncol=ncol,
                      borderaxespad=0.0)
        else:
            ax.legend(handles=handles, loc='lower left', frameon=False,
                      prop=_fp(lang, 8 * th['font_scale']), ncol=ncol or 2)
    if dpi:
        fig.set_dpi(dpi)
    return fig, ax


def plot_labels(units, ax=None, id_field=None, fontsize=8, color='#1a1a1a',
                theme=None, stroke=True, fmt=None, values=None, lang=None,
                style=None, dpi=None):
    """在单元代表点上写名字，可选带数值。

    填色会盖住底图上的地名，文字必须单独叠一层；白描边让名字压在
    深色块上也读得清。底图与格网同时出现时用这个，不必在调用方
    再写一遍逐行 text。
    """
    plt = _plt()

    uframe = _unit_frame(units, id_field)
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    th = _th(fig, ax, theme, style, None, lang)

    vmap = {}
    if values is not None:
        if hasattr(values, 'items'):
            vmap = dict(values)
        else:
            vmap = dict(zip(uframe['unit_id'], values))

    for _, row in uframe.iterrows():
        geom = row['geometry']
        if geom is None:
            continue
        point = geom.representative_point()
        parts = []
        if fmt is not None:
            v = vmap.get(row['unit_id'])
            if v is not None and np.isfinite(v):
                parts.append(fmt.format(v))
        parts.append(str(row['unit_id']))
        extra = {}
        if stroke:
            peff = require('matplotlib.patheffects', extra='geo')
            extra['path_effects'] = [
                peff.withStroke(linewidth=2.4, foreground='white')]
        ax.text(point.x, point.y, '\n'.join(parts), ha='center', va='center',
                fontproperties=_fp(lang, fontsize * th['font_scale']), color=color,
                zorder=7, **extra)
    if dpi:
        fig.set_dpi(dpi)
    return fig, ax


def plot_matrix(values, row_labels=None, col_labels=None, ax=None,
                cmap='YlGnBu', vmin=None, vmax=None, annotate=True,
                annotate_fmt='{:.2f}', annotate_fontsize=9, title=None,
                cbar_label=None, colorbar=True, theme=None, figsize=None,
                linewidth=1.4, gridcolor='white', aspect='auto', lang=None,
                style=None, fontsize=None, dpi=None, labels=True):
    """矩阵热力图，行是单元或分组，列是主题、议题或年份。

    与填色图共用一套标注口径：数值压格，字色按底色反色。行列标签
    与色标文案一起收进来，区县乘议题、校区乘年份这类表不用每次
    手写一遍 imshow 加双重循环。
    """
    plt = _plt()
    colors_m = _colors()

    vals = np.asarray(values, dtype='float64')
    if vals.ndim != 2:
        raise ValueError('values 需要二维')
    ny, nx = vals.shape
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        raise ValueError('没有可画的数值')
    lo = float(finite.min()) if vmin is None else float(vmin)
    hi = float(finite.max()) if vmax is None else float(vmax)
    if hi <= lo:
        hi = lo + 1e-9
    norm = colors_m.Normalize(vmin=lo, vmax=hi)
    cmap_obj = plt.get_cmap(cmap)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    th = _th(fig, ax, theme, style, fontsize, lang)

    # pcolormesh 能直接给格子描边，比 imshow 再画白线省事
    mesh = ax.pcolormesh(np.arange(nx + 1), np.arange(ny + 1),
                         np.ma.masked_invalid(vals), cmap=cmap,
                         vmin=lo, vmax=hi, edgecolors=gridcolor,
                         linewidth=linewidth)
    mesh.set_clim(lo, hi)
    ax.set_xlim(0, nx)
    ax.set_ylim(ny, 0)

    if col_labels is not None and labels:
        ax.set_xticks(np.arange(nx) + 0.5)
        ax.set_xticklabels([str(c) for c in col_labels],
                           fontproperties=_fp(lang, 9 * th['font_scale']))
    else:
        ax.set_xticks([])
    if row_labels is not None and labels:
        ax.set_yticks(np.arange(ny) + 0.5)
        ax.set_yticklabels([str(r) for r in row_labels],
                           fontproperties=_fp(lang, 9 * th['font_scale']))
    else:
        ax.set_yticks([])
    ax.tick_params(length=0, colors=th['ink'])
    ax.set_aspect(aspect)
    for side in ('top', 'right', 'left', 'bottom'):
        ax.spines[side].set_visible(False)

    if annotate:
        for i in range(ny):
            for j in range(nx):
                v = vals[i, j]
                if not np.isfinite(v):
                    continue
                ax.text(j + 0.5, i + 0.5, annotate_fmt.format(v),
                        ha='center', va='center',
                        fontproperties=_fp(lang, annotate_fontsize * th['font_scale']),
                        color=text_ink(cmap_obj(norm(v))))

    if colorbar:
        cb = fig.colorbar(mesh, ax=ax, shrink=0.8)
        cb.ax.tick_params(colors=th['ink'], labelsize=8 * th['font_scale'])
        if cbar_label:
            # 窄图的竖排 label 会被 tight bbox 裁掉半截，改成横排压在色标顶端
            cb.ax.set_title(cbar_label, color=th['ink'], pad=6,
                            fontproperties=_fp(lang, 8 * th['font_scale']))
    if title:
        ax.set_title(title, color=th['ink'],
                     fontproperties=_fp(lang, 13 * th['font_scale'], 'bold'))
    if dpi:
        fig.set_dpi(dpi)
    return fig, ax


def plot_stack(shares, ax=None, colors=None, cmap='tab10', x=None,
               xticklabels=None, annotate=True, annotate_min=0.10,
               annotate_fmt='{:.0f}%', annotate_fontsize=8, title=None,
               ylabel=None, theme=None, legend_outside=True,
               figsize=None, alpha=0.92, lang=None, style=None, fontsize=None,
               dpi=None, yticks=True):
    """百分百堆叠带，行是横轴位置，列是构成类别。

    份额此消彼长不是流量，所以用堆叠带不用桑基：桑基要求两端守恒，
    拿它画份额变化会长出大量交叉带，读起来像个体在类别间迁移。
    每行先归一到一，段内标百分比，首末两期文字向内对齐。
    """
    plt = _plt()

    if hasattr(shares, 'columns'):
        names = [str(c) for c in shares.columns]
        vals = np.asarray(shares, dtype='float64')
    else:
        vals = np.asarray(shares, dtype='float64')
        if vals.ndim != 2:
            raise ValueError('shares 需要二维')
        names = ['s%d' % i for i in range(vals.shape[1])]

    totals = vals.sum(axis=1, keepdims=True)
    vals = vals / np.where(totals > 0, totals, 1.0)

    if x is None:
        x = np.arange(vals.shape[0])
    x = np.asarray(x, dtype='float64')

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    th = _th(fig, ax, theme, style, fontsize, lang)

    if colors is None:
        cmap_obj = plt.get_cmap(cmap)
        colors = [cmap_obj(i % cmap_obj.N) for i in range(vals.shape[1])]

    ax.stackplot(x, [vals[:, j] for j in range(vals.shape[1])],
                 labels=names, colors=colors, alpha=alpha)

    if annotate:
        cum = np.cumsum(vals, axis=1)
        last = vals.shape[0] - 1
        # 首末文字要落在色带内，贴边会让白字压到白底上看不见
        pad = 0.03 * (x[-1] - x[0]) if x.size > 1 else 0.0
        for j in range(vals.shape[1]):
            for i in range(vals.shape[0]):
                v = vals[i, j]
                if v < annotate_min:
                    continue
                bottom = cum[i, j - 1] if j else 0.0
                ha = 'left' if i == 0 else 'right' if i == last else 'center'
                xx = x[i] + pad if i == 0 else x[i] - pad if i == last else x[i]
                ax.text(xx, bottom + v / 2.0, annotate_fmt.format(v * 100.0),
                        ha=ha, va='center',
                        fontproperties=_fp(lang, annotate_fontsize * th['font_scale'],
                                           'semibold'),
                        color='white', zorder=5)

    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    if yticks:
        ax.set_yticklabels(['0', '25%', '50%', '75%', '100%'],
                           fontproperties=_fp(lang, 8 * th['font_scale']))
    else:
        ax.set_yticklabels([])
    if xticklabels is not None:
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(t) for t in xticklabels],
                           fontproperties=_fp(lang, 9 * th['font_scale']))
    ax.tick_params(length=0, colors=th['ink'])
    if ylabel is None:
        from .. import _style

        ylabel = _style.t('geo.share', lang)
    if ylabel:
        ax.set_ylabel(ylabel, color=th['ink'],
                      fontproperties=_fp(lang, 9 * th['font_scale']))
    for side in ('top', 'right', 'left', 'bottom'):
        ax.spines[side].set_visible(False)
    # 首末两期留边，文字才有地方落脚
    if x.size > 1:
        ax.set_xlim(x[0] - 0.22, x[-1] + 0.22)

    if legend_outside:
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=False,
                  prop=_fp(lang, 8 * th['font_scale']), ncol=1,
                  borderaxespad=0.0, handlelength=1.2, handletextpad=0.5)
    else:
        ax.legend(frameon=False, prop=_fp(lang, 8 * th['font_scale']),
                  handlelength=1.2, handletextpad=0.5)
    if title:
        ax.set_title(title, color=th['ink'],
                     fontproperties=_fp(lang, 13 * th['font_scale'], 'bold'))
    if dpi:
        fig.set_dpi(dpi)
    return fig, ax


def plot_panels(tables, units, value_col, ncols=2, cmap='viridis',
                vmin=None, vmax=None, titles=None, figsize=None,
                edgecolor='white', linewidth=0.3, missing_color='#ececec',
                id_field=None, suptitle=None, colorbar=True,
                theme=None, annotate=False, annotate_fontsize=7,
                annotate_fmt='{:.2f}', annotate_min_area=0.0,
                cbar_label=None, aspect='equal', lang=None, style=None, fontsize=None,
                dpi=None):
    """多期并列面板，色标跨面板统一。

    统一色标是多期对比的前提，各图各自归一会让读者以为格局变了
    其实只是量级不同。vmin 与 vmax 不给时由全部面板一起决定。

    视野也统一，四期若各自按自己的单元集合自适应，投影缩放会不一致，
    读者会把缩放差误读成格局变化。
    """
    plt = _plt()

    if isinstance(tables, dict):
        keys = list(tables.keys())
        frames = list(tables.values())
    else:
        keys = list(range(len(tables)))
        frames = list(tables)

    all_vals = []
    for frame in frames:
        vmap = _value_map(frame, value_col, id_field)
        all_vals.extend([v for v in vmap.values() if v is not None and np.isfinite(v)])
    if not all_vals:
        raise ValueError('没有可画的数值')
    lo = float(np.nanmin(all_vals)) if vmin is None else float(vmin)
    hi = float(np.nanmax(all_vals)) if vmax is None else float(vmax)

    n = len(frames)
    ncols = max(int(ncols), 1)
    nrows = int(np.ceil(n / float(ncols)))
    if figsize is None:
        figsize = (4.2 * ncols, 3.6 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False,
                             gridspec_kw={'wspace': 0.04, 'hspace': 0.10})
    axes = axes.ravel()

    for i, frame in enumerate(frames):
        ax = axes[i]
        ttl = titles[i] if titles is not None else str(keys[i])
        plot_choropleth(frame, units, value_col, ax=ax, cmap=cmap,
                        vmin=lo, vmax=hi, edgecolor=edgecolor,
                        linewidth=linewidth, missing_color=missing_color,
                        id_field=id_field, title=ttl, colorbar=False,
                        theme=theme, annotate=annotate,
                        annotate_fontsize=annotate_fontsize,
                        annotate_fmt=annotate_fmt,
                        annotate_min_area=annotate_min_area,
                        aspect=aspect, lang=lang, style=style,
                        fontsize=fontsize)

    # 各格重新按同一视野锚定，避免某一期缺单元时被拉远拉近
    ub = _unit_bounds(units)
    for i in range(n):
        _setup_map_axes(axes[i], ub, aspect)

    for j in range(n, axes.size):
        axes[j].set_axis_off()

    th = _th(fig, axes[0], theme, style, fontsize, lang)
    for i in range(n):
        if axes[i].get_title():
            axes[i].title.set_fontproperties(
                _fp(lang, 13 * th['font_scale'], 'bold'))
    if colorbar:
        colors_m = _colors()
        sm = plt.cm.ScalarMappable(norm=colors_m.Normalize(vmin=lo, vmax=hi),
                                   cmap=plt.get_cmap(cmap))
        sm.set_array([])
        cb = fig.colorbar(sm, ax=axes.tolist(), shrink=0.75)
        cb.ax.tick_params(colors=th['ink'], labelsize=8 * th['font_scale'])
        cb.ax.set_title(cbar_label or value_col, color=th['ink'], pad=8,
                        fontproperties=_fp(lang, 9 * th['font_scale']))
    if suptitle:
        fig.suptitle(suptitle, color=th['ink'],
                     fontproperties=_fp(lang, 15 * th['font_scale'], 'bold'))
    fig.patch.set_facecolor(th['face'])
    if dpi:
        fig.set_dpi(dpi)
    return fig, axes


def plot_series(data, ax=None, x=None, cmap='tab10', marker=None,
                title=None, ylabel=None, legend=True, figsize=None,
                linewidth=1.8, theme=None, legend_outside=True,
                colors=None, xticklabels=None, lang=None, style=None,
                fontsize=None, dpi=None):
    """时序折线，输入表按列画，或字典按主题画。

    colors 用来与堆叠带、桑基图共用一套类别色，同一份主题在多张图里
    颜色一致，读者不用每次重对图例。
    """
    plt = _plt()

    if isinstance(data, dict):
        keys = list(data.keys())
        series = [np.asarray(data[k], dtype='float64') for k in keys]
    else:
        keys = list(data.columns)
        series = [np.asarray(data[k], dtype='float64') for k in keys]
        if x is None:
            x = np.asarray(data.index)

    if x is None:
        x = np.arange(len(series[0]))

    if ax is None:
        own_fig = True
        fig, ax = plt.subplots(figsize=figsize)
    else:
        own_fig = False
        fig = ax.figure

    cmap_obj = plt.get_cmap(cmap)
    seq = list(colors) if colors is not None else None
    for i, values in enumerate(series):
        color = seq[i % len(seq)] if seq else cmap_obj(i % cmap_obj.N)
        ax.plot(x, values, color=color,
                label=str(keys[i]), marker=marker, linewidth=linewidth)

    if xticklabels is not None:
        ax.set_xticks(list(x))
        ax.set_xticklabels(list(xticklabels))

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    th = _th(fig, ax, theme, style, fontsize, lang)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(th['muted'])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=th['ink'], labelsize=8 * th['font_scale'])
    if title:
        ax.set_title(title, color=th['ink'],
                     fontproperties=_fp(lang, 13 * th['font_scale'], 'bold'))
    if ylabel:
        ax.set_ylabel(ylabel, color=th['ink'],
                      fontproperties=_fp(lang, 9 * th['font_scale']))
    if legend:
        if legend_outside:
            ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0),
                      frameon=False, prop=_fp(lang, 8 * th['font_scale']),
                      borderaxespad=0.0, handlelength=1.6, handletextpad=0.5)
        else:
            ax.legend(frameon=False, prop=_fp(lang, 8 * th['font_scale']),
                      handlelength=1.6, handletextpad=0.5)
    if own_fig:
        fig.tight_layout()
    if dpi:
        fig.set_dpi(dpi)
    return fig, ax


def _stack_nodes(totals, gap):
    """按总量把节点排成一列，返回每个节点的下沿与高度。"""
    total = float(sum(value for _, value in totals)) or 1.0
    usable = 1.0 - gap * max(len(totals) - 1, 0)
    pos = {}
    cursor = 1.0
    for key, value in totals:
        height = usable * (float(value) / total)
        pos[key] = (cursor - height, height)
        cursor -= height + gap
    return pos


def plot_sankey(flows, ax=None, cmap='tab20', node_width=0.06, gap=0.015,
                alpha=0.55, title=None, figsize=(9.0, 6.0), label=True,
                fontsize=8, order=None, theme=None, lang=None, style=None, dpi=None,
                node_color=None):
    """两阶段流向图，左列来源右列去向。

    只做两阶段是刻意的：三阶段以上该用 alluvial 或时间轴叠加，
    这个函数的任务是让主题构成的首末变化一眼可读，不是通用库。

    order 给出节点名的先后时，两列都按它排，不在其中的排在末尾。
    同一批主题比较首末份额时，若不指定顺序，两列各自按总量降序
    会得到不同次序，连线大面积交叉。
    """
    plt = _plt()
    patches = _patches()
    path_cls = require('matplotlib.path', extra='geo').Path

    if hasattr(flows, 'columns'):
        cols = [c for c in flows.columns]
        src = flows[cols[0]].tolist()
        dst = flows[cols[1]].tolist()
        val = flows[cols[2]].tolist()
    elif isinstance(flows, dict):
        src = [k[0] for k in flows.keys()]
        dst = [k[1] for k in flows.keys()]
        val = list(flows.values())
    else:
        # 只接受行式输入，每行是来源、去向、数值三元组；
        # 三条并列序列容易和三条流混淆，不再猜
        rows = list(flows)
        src = [r[0] for r in rows]
        dst = [r[1] for r in rows]
        val = [r[2] for r in rows]

    val = [float(v) for v in val]
    left_total = {}
    right_total = {}
    for s, d, v in zip(src, dst, val):
        left_total[s] = left_total.get(s, 0.0) + v
        right_total[d] = right_total.get(d, 0.0) + v

    left_order = sorted(left_total.items(), key=lambda kv: -kv[1])
    right_order = sorted(right_total.items(), key=lambda kv: -kv[1])
    if order is not None:
        rank = {key: i for i, key in enumerate(order)}
        tail = len(rank)
        left_order.sort(key=lambda kv: (rank.get(kv[0], tail), -kv[1]))
        right_order.sort(key=lambda kv: (rank.get(kv[0], tail), -kv[1]))
    left_pos = _stack_nodes(left_order, gap)
    right_pos = _stack_nodes(right_order, gap)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    th = _th(fig, ax, theme, style, fontsize, lang)

    cmap_obj = plt.get_cmap(cmap)
    if node_color is None:
        node_color = {}
        for i, (key, _) in enumerate(left_order):
            node_color[key] = cmap_obj(i % cmap_obj.N)
    else:
        node_color = dict(node_color)

    left_cursor = {k: v[0] + v[1] for k, v in left_pos.items()}
    right_cursor = {k: v[0] + v[1] for k, v in right_pos.items()}

    x0 = 0.0
    x1 = 1.0 - node_width
    xm = (x0 + node_width + x1) / 2.0

    for s, d, v in zip(src, dst, val):
        h_left = left_pos[s][1] * (v / left_total[s]) if left_total[s] else 0.0
        h_right = right_pos[d][1] * (v / right_total[d]) if right_total[d] else 0.0

        ly0 = left_cursor[s] - h_left
        ry0 = right_cursor[d] - h_right
        left_cursor[s] = ly0
        right_cursor[d] = ry0

        y0t, y0b = ly0 + h_left, ly0
        y1t, y1b = ry0 + h_right, ry0

        verts = [
            (x0 + node_width, y0t),
            (xm, y0t), (xm, y1t), (x1, y1t),
            (x1, y1b),
            (xm, y1b), (xm, y0b), (x0 + node_width, y0b),
            (x0 + node_width, y0t),
        ]
        codes = [path_cls.MOVETO,
                 path_cls.CURVE4, path_cls.CURVE4, path_cls.CURVE4,
                 path_cls.LINETO,
                 path_cls.CURVE4, path_cls.CURVE4, path_cls.CURVE4,
                 path_cls.CLOSEPOLY]
        ax.add_patch(patches.PathPatch(path_cls(verts, codes),
                                       facecolor=node_color[s],
                                       edgecolor='none',
                                       alpha=alpha))

    for key, (y0, h) in left_pos.items():
        ax.add_patch(patches.Rectangle((x0, y0), node_width, h,
                                       facecolor=node_color[key],
                                       edgecolor='none'))
        if label:
            ax.text(x0 - 0.01, y0 + h / 2.0, str(key), ha='right',
                    va='center', fontproperties=_fp(lang, fontsize), color=th['ink'])
    for key, (y0, h) in right_pos.items():
        ax.add_patch(patches.Rectangle((x1, y0), node_width, h,
                                       facecolor='#888888', edgecolor='none'))
        if label:
            ax.text(x1 + node_width + 0.01, y0 + h / 2.0, str(key),
                    ha='left', va='center', fontproperties=_fp(lang, fontsize),
                    color=th['ink'])

    ax.set_xlim(-0.18, 1.18)
    ax.set_ylim(-0.02, 1.02)
    ax.set_axis_off()
    if title:
        ax.set_title(title, color=th['ink'],
                     fontproperties=_fp(lang, 13 * th['font_scale'], 'bold'))
    if dpi:
        fig.set_dpi(dpi)
    return fig, ax


def plot_cube(coords, values_by_time, times=None, cmap='Viridis',
              size=3.0, title=None, opacity=0.85, figsize=(9.0, 7.0),
              z_label=None, lang=None, style=None, fontsize=None, dpi=None,
              cbar_label=None):
    """时空立方体，横纵为经纬度，竖向为时间。

    有 plotly 就用 3D 散点，能旋转缩放并导出 HTML；没有则回退
    matplotlib 的 3D 散点，静态可用但不能交互。轴名与色标文案
    按 lang 取词，中文环境与英文环境出的图不混排。
    """
    from .. import _style

    _style.ensure_minus(lang)
    z_label = z_label or _style.t('geo.time', lang)
    arr = np.asarray(coords, dtype='float64')
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError('coords 需要 n 行 2 列')
    values = np.asarray(values_by_time, dtype='float64')
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or values.shape[1] != arr.shape[0]:
        raise ValueError('values_by_time 需要 T 行 n 列')

    n_time = values.shape[0]
    if times is None:
        times = ['T%d' % i for i in range(n_time)]
    if len(times) != n_time:
        raise ValueError('times 长度与时间切片数不一致')

    lon = arr[:, 0]
    lat = arr[:, 1]

    try:
        plotly_go = require('plotly.graph_objects', extra='geo3d')

        z_axis = np.repeat(np.arange(n_time), arr.shape[0])
        flat_value = values.reshape(-1)
        xs = np.tile(lon, n_time)
        ys = np.tile(lat, n_time)

        fig = plotly_go.Figure(data=[plotly_go.Scatter3d(
            x=xs, y=ys, z=z_axis, mode='markers',
            marker=dict(size=size, color=flat_value, colorscale=cmap,
                        opacity=opacity,
                        colorbar=dict(title=cbar_label or z_label)),
        )])
        fig.update_layout(
            scene=dict(
                xaxis_title=_style.t('geo.lon', lang),
                yaxis_title=_style.t('geo.lat', lang),
                zaxis=dict(title=z_label, tickvals=list(range(n_time)),
                           ticktext=[str(t) for t in times]),
            ),
            title=title,
        )
        return fig, None
    except ImportError:
        plt = _plt()
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')

        z_axis = np.repeat(np.arange(n_time), arr.shape[0])
        flat_value = values.reshape(-1)
        xs = np.tile(lon, n_time)
        ys = np.tile(lat, n_time)
        sc = ax.scatter(xs, ys, z_axis, c=flat_value, cmap=cmap.lower(),
                        s=size * 4, alpha=opacity)
        base = 10.0 if fontsize is None else float(fontsize)
        ax.set_zticks(list(range(n_time)))
        ax.set_zticklabels([str(t) for t in times],
                           fontproperties=_fp(lang, base * 0.7))
        ax.set_xlabel(_style.t('geo.lon', lang), fontproperties=_fp(lang, base * 0.8))
        ax.set_ylabel(_style.t('geo.lat', lang), fontproperties=_fp(lang, base * 0.8))
        ax.set_zlabel(z_label, fontproperties=_fp(lang, base * 0.8))
        if title:
            ax.set_title(title, fontproperties=_fp(lang, base * 1.1, 'bold'))
        cb = fig.colorbar(sc, ax=ax, shrink=0.6)
        cb.ax.set_title(cbar_label or z_label, pad=6,
                        fontproperties=_fp(lang, base * 0.7))
        if dpi:
            fig.set_dpi(dpi)
        return fig, ax
