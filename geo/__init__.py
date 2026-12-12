# -*- coding: utf-8 -*-
"""LDA 结果的地理聚合、空间统计与出图。

这一层只消费已有对象，不改 models 与 vis 的任何接口：
主题分布来自 LdaModel 或 vis 的中间结果，情感与坐标由调用方
提供，本包负责点位落单元、单元聚合、空间统计与可视化。

重依赖全部延迟导入，裸装 pylda 的 import 不受影响。
"""

_EXPORTS = {
    # 单元化
    'assign_units': 'units',
    'grid_units': 'units',
    'buffer_units': 'units',
    'unit_centroids': 'units',
    # 聚合
    'unit_table': 'aggregate',
    'topic_shares': 'aggregate',
    # 主题编号对齐
    'topic_vectors': 'topics',
    'align_topics': 'topics',
    'match_topics': 'topics',
    'similarity': 'topics',
    # 空间统计
    'weights_knn': 'stats',
    'weights_radius': 'stats',
    'row_standardize': 'stats',
    'morans_i': 'stats',
    'getis_ord_gi': 'stats',
    'kde_grid': 'stats',
    # 聚类
    'cluster_topics': 'cluster',
    'cluster_spatiotemporal': 'cluster',
    # 时序
    'mann_kendall': 'trend',
    'emerging_hotspot': 'trend',
    # 出图
    'plot_choropleth': 'viz',
    'plot_outline': 'viz',
    'plot_labels': 'viz',
    'plot_kde': 'viz',
    'plot_hotspot': 'viz',
    'classify_hotspot': 'viz',
    'plot_panels': 'viz',
    'plot_series': 'viz',
    'plot_matrix': 'viz',
    'plot_stack': 'viz',
    'plot_sankey': 'viz',
    'plot_cube': 'viz',
    'use_chinese_font': 'viz',
    'get_theme': 'viz',
    'text_ink': 'viz',
    # 读写
    'read_units': 'io',
    'fetch_units': 'io',
    'cache_dir': 'io',
    'unit_digest': 'io',
    'to_geojson': 'io',
    # 与现有对象对接
    'topics_from_model': 'adapters',
    'topics_from_prepared': 'adapters',
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    """按需加载子模块，import pylda.geo 本身不触发任何重依赖。"""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    import importlib

    mod = importlib.import_module('.' + module, __name__)
    value = getattr(mod, name)
    globals()[name] = value
    return value


def __dir__():
    return __all__
