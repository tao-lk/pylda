# -*- coding: utf-8 -*-
"""点位到空间单元的映射。

单元可以是行政区面、规则格网或缓冲圆。面数据走 shapely 的
STRtree，一个点落在多个面时默认取第一个，并给出候选数量，
调用方据此判断是否存在跨区或边界重叠。
"""

import numpy as np

from ._deps import require


def _to_geometry(value):
    """把 GeoJSON dict、WKT 或已有的几何对象统一成 shapely 几何。"""
    shapely = require('shapely')
    if isinstance(value, shapely.geometry.base.BaseGeometry):
        return value
    if isinstance(value, dict):
        return shapely.geometry.shape(value)
    if isinstance(value, str):
        return shapely.wkt.loads(value)
    raise TypeError('无法识别的几何类型 %r' % (type(value),))


def _normalize_units(units, id_field=None):
    """把多种面数据写法摊平成单元编号与几何的并列列表。

    支持 GeoJSON FeatureCollection、Feature、{编号: 几何}、带
    geometry 列的表，以及几何列表。未给编号时用原始顺序号，
    保证返回的 unit_id 与输入顺序一一对应。
    """
    ids = []
    geoms = []

    if isinstance(units, dict) and units.get('type') == 'FeatureCollection':
        for i, feat in enumerate(units.get('features') or []):
            props = feat.get('properties') or {}
            uid = props.get(id_field) if id_field is not None else None
            if uid is None:
                uid = props.get('id', feat.get('id', i))
            geometry = feat.get('geometry')
            if geometry is None:
                continue
            ids.append(uid)
            geoms.append(_to_geometry(geometry))
    elif isinstance(units, dict) and units.get('type') == 'Feature':
        props = units.get('properties') or {}
        uid = props.get(id_field) if id_field is not None else None
        if uid is None:
            uid = props.get('id', units.get('id', 0))
        ids.append(uid)
        geoms.append(_to_geometry(units['geometry']))
    elif isinstance(units, dict):
        for key, value in units.items():
            ids.append(key)
            geoms.append(_to_geometry(value))
    elif hasattr(units, 'columns') and 'geometry' in list(units.columns):
        # 优先用调用方指定的编号列，其次认 unit_id，都没有才退回行号
        if id_field is not None and id_field in units.columns:
            key = id_field
        elif 'unit_id' in units.columns:
            key = 'unit_id'
        else:
            key = None
        for pos, row in enumerate(units.itertuples(index=False)):
            uid = getattr(row, key) if key is not None else pos
            ids.append(uid)
            geoms.append(_to_geometry(getattr(row, 'geometry')))
    else:
        for i, value in enumerate(units):
            ids.append(i)
            geoms.append(_to_geometry(value))

    if not geoms:
        raise ValueError('没有可用的空间单元')
    return ids, geoms


def assign_units(coords, units, id_field=None, predicate='intersects', mode='first'):
    """把点位落到空间单元，返回每个点的单元编号。

    coords 是 n 行 2 列，顺序为经度、纬度或投影后的 x、y。
    predicate 默认 intersects，落在边界的点不会被丢掉；只在
    明确要严格内部时才改 contains。

    mode='first' 时每个点返回一行，落在多个面时取编号最小的
    那个，同时给出候选数；mode='all' 返回长表，边界重叠的数据
    可以据此二次判定。
    """
    pandas = require('pandas')
    shapely = require('shapely')

    arr = np.asarray(coords, dtype='float64')
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError('coords 需要 n 行 2 列')
    arr = arr[:, :2]
    ids, geoms = _normalize_units(units, id_field)
    n = arr.shape[0]

    major = int(shapely.__version__.split('.')[0])
    if major >= 2:
        points = shapely.points(arr[:, 0], arr[:, 1])
        tree = shapely.STRtree(geoms)
        pairs = np.asarray(tree.query(points, predicate=predicate))
    else:
        # 1.x 的 STRtree 不接数组，逐面判定，单元多时明显更慢
        rows = []
        cols = []
        for gi, geom in enumerate(geoms):
            pts = [shapely.geometry.Point(x, y) for x, y in arr]
            hit = np.array([geom.intersects(p) for p in pts])
            idx = np.nonzero(hit)[0]
            rows.append(idx)
            cols.append(np.full(idx.size, gi))
        pairs = np.vstack([np.concatenate(rows), np.concatenate(cols)]) if rows else np.zeros((2, 0), dtype=int)

    if pairs.size == 0:
        empty = pandas.DataFrame({
            'unit_id': pandas.Series([None] * n, dtype=object),
            'n_matches': np.zeros(n, dtype=int),
            'matched': np.zeros(n, dtype=bool),
        })
        return empty if mode == 'first' else pandas.DataFrame(columns=['unit_id', 'row'])

    point_idx = pairs[0].astype(int)
    geom_idx = pairs[1].astype(int)

    if mode == 'all':
        return pandas.DataFrame({
            'unit_id': [ids[g] for g in geom_idx],
            'row': point_idx,
        })

    # 同一个点命中多个面时固定取编号小的，避免依赖 STRtree 的返回顺序
    order = np.lexsort((geom_idx, point_idx))
    point_sorted = point_idx[order]
    geom_sorted = geom_idx[order]
    first = np.ones(point_sorted.size, dtype=bool)
    first[1:] = point_sorted[1:] != point_sorted[:-1]
    best_point = point_sorted[first]
    best_geom = geom_sorted[first]

    unit_id = np.empty(n, dtype=object)
    unit_id[:] = None
    unit_id[best_point] = [ids[g] for g in best_geom]
    n_matches = np.bincount(point_idx, minlength=n)

    return pandas.DataFrame({
        'unit_id': unit_id,
        'n_matches': n_matches,
        'matched': n_matches > 0,
    })


def grid_units(bbox, cell_size, crs=None, prefix='g'):
    """按矩形范围生成规则格网。

    bbox 为 minx, miny, maxx, maxy；cell_size 与 bbox 同单位，
    经纬度数据就是度，投影数据就是米。返回的表带四个边界列与
    geometry，可直接喂给 assign_units 或 plot_choropleth。
    """
    pandas = require('pandas')
    shapely = require('shapely')

    minx, miny, maxx, maxy = [float(v) for v in bbox]
    if cell_size <= 0:
        raise ValueError('cell_size 必须为正')
    xs = np.arange(minx, maxx, cell_size)
    ys = np.arange(miny, maxy, cell_size)
    if xs.size == 0 or ys.size == 0:
        raise ValueError('bbox 小于一个格子')

    rows = []
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            x1 = min(x + cell_size, maxx)
            y1 = min(y + cell_size, maxy)
            rows.append({
                'unit_id': '%s%d_%d' % (prefix, iy, ix),
                'minx': x,
                'miny': y,
                'maxx': x1,
                'maxy': y1,
                'geometry': shapely.box(x, y, x1, y1),
            })
    out = pandas.DataFrame(rows)
    if crs is not None:
        out.attrs['crs'] = crs
    return out


def buffer_units(coords, radius_m, sides=64, prefix='b'):
    """在点位周围生成近似圆缓冲面。

    经纬度下经度方向按纬度余弦缩放，半径换算成度，属于局部
    等距近似，几十公里内误差可控，跨大范围应先把坐标投影到米制。
    """
    pandas = require('pandas')
    shapely = require('shapely')

    arr = np.asarray(coords, dtype='float64')
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError('coords 需要 n 行 2 列')
    if radius_m <= 0:
        raise ValueError('radius_m 必须为正')

    earth_r = 6371008.8
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    rows = []
    for i, (lon, lat) in enumerate(arr[:, :2]):
        # 半径先换成弧度，再转成度，直接拿弧度当度加会小 57 倍
        dlat = np.rad2deg(radius_m / earth_r)
        dlon = np.rad2deg(radius_m / (earth_r * max(np.cos(np.deg2rad(lat)), 1e-6)))
        ring = np.column_stack([lon + dlon * cos_a, lat + dlat * sin_a])
        rows.append({
            'unit_id': '%s%d' % (prefix, i),
            'lon': lon,
            'lat': lat,
            'radius_m': radius_m,
            'geometry': shapely.geometry.Polygon(ring),
        })
    return pandas.DataFrame(rows)


def unit_centroids(units, id_field=None, on_surface=False):
    """取每个单元的代表点坐标，供空间权重与核密度使用。

    凹形单元的重心可能落在区外，行政区狭长时会把两个单元的距离
    算得过近；on_surface=True 改用保证落在面内的代表点，代价是
    同一个面每次取样都要重新计算。
    """
    pandas = require('pandas')

    ids, geoms = _normalize_units(units, id_field)
    xs = []
    ys = []
    for geom in geoms:
        point = geom.representative_point() if on_surface else geom.centroid
        xs.append(float(point.x))
        ys.append(float(point.y))
    return pandas.DataFrame({'unit_id': ids, 'x': xs, 'y': ys})
