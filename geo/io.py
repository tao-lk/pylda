# -*- coding: utf-8 -*-
"""空间单元的读写。

GeoJSON 用标准库解析，不引额外依赖；Shapefile 与 GPKG 需要
pyogrio 或 fiona，没装时给出明确提示而不是在深层报错。
"""

import json
import os

from ._deps import require


def read_units(path, layer=None, as_frame=False):
    """读取面数据，默认返回 GeoJSON FeatureCollection。

    返回值可以直接作为 assign_units、plot_choropleth 的 units 参数。
    as_frame=True 时返回带 unit_id 与 geometry 两列的表，便于先做
    编号清洗再使用。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    ext = os.path.splitext(path)[1].lower()
    if ext in ('.geojson', '.json'):
        with open(path, 'r', encoding='utf-8') as fh:
            data = json.load(fh)
        if data.get('type') == 'Feature':
            data = {'type': 'FeatureCollection', 'features': [data]}
    elif ext in ('.gpkg', '.shp', '.zip', '.fgb'):
        data = _read_vector(path, layer)
    else:
        raise ValueError('不支持的文件类型 %s' % ext)

    if not as_frame:
        return data

    pandas = require('pandas')
    from .units import _normalize_units, _to_geometry

    if isinstance(data, dict) and data.get('type') == 'FeatureCollection':
        records = []
        for i, feat in enumerate(data.get('features') or []):
            props = dict(feat.get('properties') or {})
            props.setdefault('unit_id', feat.get('id', i))
            geometry = feat.get('geometry')
            props['geometry'] = _to_geometry(geometry) if geometry is not None else None
            records.append(props)
        if not records:
            raise ValueError('文件里没有要素')
        frame = pandas.DataFrame(records)
        cols = ['unit_id'] + [c for c in frame.columns if c not in ('unit_id', 'geometry')] + ['geometry']
        return frame[cols]

    ids, geoms = _normalize_units(data)
    return pandas.DataFrame({'unit_id': ids, 'geometry': geoms})


def _read_vector(path, layer=None):
    """矢量文件走 pyogrio，其次 fiona，两者都没有就提示安装。"""
    try:
        import pyogrio

        frame = pyogrio.read_dataframe(path, layer=layer)
    except ImportError:
        try:
            import fiona
            from shapely.geometry import shape

            with fiona.open(path, layer=layer) as src:
                features = [
                    {
                        'type': 'Feature',
                        'properties': dict(feat['properties']),
                        'geometry': shape(feat['geometry']),
                    }
                    for feat in src
                ]
            frame = None
            return {'type': 'FeatureCollection', 'features': features}
        except ImportError as err:
            raise ImportError(
                '读取 %s 需要 pyogrio 或 fiona，安装方式 pip install pyogrio' % os.path.basename(path)
            ) from err

    return json.loads(frame.to_json())


def to_geojson(table, units, value_cols=None, id_field=None):
    """把单元表写成 GeoJSON，属性里带上要出图的数值列。

    units 与 table 的单元编号要对得上。value_cols 不给时，把表里
    除编号外的数值列全部带上，方便直接丢给 plotly 或前端。
    """
    import math

    from .units import _normalize_units

    ids, geoms = _normalize_units(units, id_field)
    position = {uid: i for i, uid in enumerate(ids)}

    if value_cols is None:
        value_cols = [c for c in table.columns if c not in ('unit_id', 'geometry')]

    features = []
    for uid, row in table.iterrows():
        key = row['unit_id'] if 'unit_id' in table.columns else uid
        idx = position.get(key)
        if idx is None:
            continue
        props = {}
        for col in value_cols:
            value = row[col]
            if hasattr(value, 'item'):
                value = value.item()
            # NaN 在 JSON 里不合法，统一转成空值
            if isinstance(value, float) and math.isnan(value):
                props[col] = None
            else:
                props[col] = value
        features.append({
            'type': 'Feature',
            'properties': props,
            'geometry': geoms[idx].__geo_interface__,
        })

    return {'type': 'FeatureCollection', 'features': features}
