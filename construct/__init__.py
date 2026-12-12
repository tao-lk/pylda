# -*- coding: utf-8 -*-
"""主题到理论构念的映射与案例级得分。

数据驱动的主题名与理论维度之间没有天然对应。这一层用种子词把主题
归到构念，本质是内容效度的操作化，不是统计推断，所以每个映射都要
输出可复核的表：命中了多少、份额多少、次优维度是谁、差距多大。

不依赖 geo：只吃文档主题矩阵与键数组，需要落到空间单元时把结果交给
geo.unit_table。
"""

_EXPORTS = {
    # 映射
    'seed_mapping': '_mapping',
    'label_topics': '_mapping',
    'merge_topics': '_mapping',
    # 文档级得分
    'dim_scores': '_scores',
    # 案例级聚合
    'case_scores': '_aggregate',
    'coverage': '_aggregate',
    # 映射质量
    'mapping_quality': '_validity',
    # 出图
    'plot_mapping': '_plot',
    'plot_radar': '_plot',
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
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
