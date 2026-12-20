# -*- coding: utf-8 -*-
"""主题结果的评价、排序与稳健性。

这一层回答四个问题：哪些主题该先改，主题之间的情感构成差在哪，情感
随时间怎么走，加权排序这份结论本身站不站得住。把文档主题矩阵与每文档
一个情感标签或绩效标量交叉，得到关注度、负面占比、正负失衡三类指标，
再做加权与权重扰动；情感侧给出构成、极化度、卡方残差与演化曲线；融合
侧给出指标冗余、归一化敏感性与多基线对比。所有函数只吃矩阵与标签，不
依赖 geo，也不绑定某一种情感来源。

权重扰动只是稳健性检验。加权相加是否成立还要看指标是否同向、量纲是否
可比、指标间是否冗余、融合后是否还有区分度，以及换一种融合方式结论是否
还一样。这四件事各有独立函数，不要让扰动结果替它们作答。

不做 KANO：标准 KANO 需要正反向两道题交叉判定，用评论星级分箱只能
得到满意度分布，套上 Better 与 Worse 公式会被误读成属性分类。
"""

_EXPORTS = {
    # K 寻优
    'perplexity': '_perplexity',
    'predictive_perplexity': '_perplexity',
    'k_scan': '_kscan',
    'pick_k': '_kscan',
    # 主题与情感交叉
    'sentiment_cross': '_cross',
    'polarity_from_score': '_cross',
    'polarity_profile': '_cross',
    # 情感结构、差异与演化
    'polarization': '_sentiment',
    'sentiment_profile': '_sentiment',
    'sentiment_test': '_sentiment',
    'sentiment_trend': '_sentiment',
    'fit_sentiment_dist': '_sentiment',
    'detect_sentiment_scale': '_sentiment',
    'normalize_sentiment': '_sentiment',
    # 象限
    'quadrant': '_grid',
    'ipa': '_grid',
    # 三维指标与排序
    'rf_table': '_priority',
    'weighted_score': '_priority',
    'weight_perturb': '_priority',
    'classify': '_priority',
    # 融合前提与基线
    'indicator_diagnostics': '_fusion',
    'normalization_sensitivity': '_fusion',
    'fusion_baseline': '_fusion',
    'entropy_weights': '_fusion',
    'critic_weights': '_fusion',
    'plot_fusion': '_fusion',
    'plot_perturb': '_fusion',
    # 出图
    'plot_kscan': '_plot',
    'plot_quadrant': '_plot',
    'plot_priority': '_plot',
    'plot_sentiment_cloud': '_sentplot',
    'plot_sentiment_hist': '_sentplot',
    'plot_topic_pie': '_sentplot',
    'plot_sentiment_diff': '_sentplot',
    'plot_sentiment_trend': '_sentplot',
    'plot_polarization': '_sentplot',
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
