# -*- coding: utf-8 -*-
"""空间单元的读写。

GeoJSON 用标准库解析，不引额外依赖；Shapefile 与 GPKG 需要
pyogrio 或 fiona，没装时给出明确提示而不是在深层报错。
"""

import hashlib
import json
import os

from ._deps import require


DATAV_BOUND = 'https://geo.datav.aliyun.com/areas_v3/bound/'


def cache_dir(path=None):
    """缓存目录，默认放在用户目录下的 .pylda/cache/geo。"""
    if path:
        return path
    env = os.environ.get('PYLDA_CACHE')
    root = env if env else os.path.join(os.path.expanduser('~'), '.pylda', 'cache')
    return os.path.join(root, 'geo')


def fetch_units(adcode, full=True, cache_dir_path=None, timeout=20,
                refresh=False, as_frame=False):
    """按行政区代码取边界，下载后缓存到本地，重复调用不再走网络。

    adcode 是六位行政区代码，510100 为成都市。full=True 取下级
    全部单元，返回的 FeatureCollection 每个要素是一个区县；False
    只取该行政区本身的轮廓，适合当底图。

    数据来自阿里 DataV GeoAtlas，按其页面说明仅供参考，不随包
    分发。对外发布的地图请改用标准地图服务并标注审图号。
    """
    if not adcode:
        raise ValueError('adcode 不能为空')
    code = str(adcode).strip()
    if not code.isdigit():
        raise ValueError('adcode 需要是数字代码')

    folder = cache_dir(cache_dir_path)
    name = '%s%s.json' % (code, '_full' if full else '')
    path = os.path.join(folder, name)
    source = DATAV_BOUND + name

    if refresh or not os.path.exists(path):
        data = _download(source, timeout=timeout)
        if not os.path.isdir(folder):
            os.makedirs(folder)
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(data, fh, ensure_ascii=False)
    else:
        with open(path, 'r', encoding='utf-8') as fh:
            data = json.load(fh)

    if data.get('type') != 'FeatureCollection':
        raise ValueError('%s 返回的不是要素集合' % source)
    features = data.get('features') or []
    if not features:
        raise ValueError('%s 没有要素，可能代码或层级不对' % source)

    if as_frame:
        frame = read_units(path, as_frame=True)
        # 要素没有顶层 id，行号当编号没有意义，用区县名做单元编号
        if 'name' in frame.columns:
            frame['unit_id'] = frame['name'].astype(str)
        return frame
    return data


def _download(url, timeout=20):
    """下载并解析 JSON，失败时带上来源地址便于排查网络问题。"""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.URLError as err:
        raise ConnectionError('下载边界失败 %s: %s' % (url, err)) from err
    try:
        return json.loads(raw.decode('utf-8'))
    except ValueError as err:
        raise ValueError('边界文件不是合法 JSON %s' % url) from err


def unit_digest(units):
    """给单元集合算一个短哈希，用来在报告里固定数据版本。"""
    from .units import _normalize_units

    ids, geoms = _normalize_units(units)
    h = hashlib.sha256()
    for uid, geom in zip(ids, geoms):
        h.update(str(uid).encode('utf-8'))
        h.update(geom.wkb)
    return h.hexdigest()[:12]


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
