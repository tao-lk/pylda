# -*- coding: utf-8 -*-
"""主题结果的评价、排序与稳健性。

这一层回答「哪些主题该先改」：把文档主题矩阵与每文档一个情感标签或
绩效标量交叉，得到关注度、负面占比、正负失衡三类指标，再做加权与
权重扰动。所有函数只吃矩阵与标签，不依赖 geo，也不绑定某一种情感
来源，情感分、星级、评分都按同一套接口进入。

不做 KANO：标准 KANO 需要正反向两道题交叉判定，用评论星级分箱只能
得到满意度分布，套上 Better 与 Worse 公式会被误读成属性分类。
"""

_EXPORTS = {
    # K 寻优
    'k_scan': '_kscan',
    'pick_k': '_kscan',
    # 主题与情感交叉
    'sentiment_cross': '_cross',
    'polarity_from_score': '_cross',
    'polarity_profile': '_cross',
    # 象限
    'quadrant': '_grid',
    'ipa': '_grid',
    # 三维指标与排序
    'rf_table': '_priority',
    'weighted_score': '_priority',
    'weight_perturb': '_priority',
    'classify': '_priority',
    # 出图
    'plot_kscan': '_plot',
    'plot_quadrant': '_plot',
    'plot_priority': '_plot',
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
