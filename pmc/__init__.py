# -*- coding: utf-8 -*-
"""PMC指数模型：政策文本二值编码、一级得分、指数与3×3曲面。

模型本体只有五条可原样引用的规定：K个一级变量，每个一级变量下若干
二级变量取0或1，一级得分为其二级变量的算术平均，指数为各一级得分之
和，九个一级变量按列填入3×3方阵。维度不能照搬原文献，原文献的十维
测的是政策建模类论文的质量，不是政策文本内容，直接搬来会把「有没有
用某个模型」当成「政策有没有某性质」。维度要按研究问题自建，变量表
的校验只查结构与边界，不预设领域。

三种编码法共用一张编码长表，这是整个包的结构决定。长表以文档乘二级
变量为格，method列区分词典、人工、LLM，measure列区分「有没有提到」
与「支持还是反对」。比较、合并、复核、信度全部只认这一张表，换方法
不必换下游代码，也不必为每种方法各写一套口径。

三法的分工不是替代关系，各自的失效方式不同，所以互补点也不同：

词典法可复现、可审计、成本近零，失效在反讽、条件句与省略，以及同一
表述在不同语境下含义相反。定位是给样本打底、给出可举证的命中位置、
支撑全量初筛与敏感性分析。

人工编码是唯一能判语境、能给出效度证据的方法，失效在成本、在编码者
漂移、在无法全量。定位是建立金标准、校准词表、复核机器分歧、写进方
法节的信度报告。

LLM编码处在中间，读得懂语境且能全量跑，失效在不可复现与幻觉，尤其
是会编出听起来像原文的句子。定位是扩样本与做预标注，前提是证据必须
回原文校验，多轮采样必须报稳定性。

互补机制有四条。其一是词典给LLM做边界：词表全样本零命中的变量，往
往说明判据写得太抽象，先改判据再看模型输出。其二是LLM给词典做扩词：
模型命中的表述而词表没有，是人扩充词表的候选，不必全量人读。其三是
人工只裁分歧：词典与LLM相反的格、LLM多轮不稳的格、证据回原文找不到
的格，这三类必进复核队列，其余由机器定案并留痕。其四是分层报信度：
人工内部用alpha，机器对人工用精确率召回率F1，两套数字分开写，混在一
张表里会被高一致率拉高，看上去很好而实际什么都没测。

三层解耦是刻意的设计。编码层缺哪一种方法只影响那张表缺一种来源，合
并、指数与曲面只认矩阵。没有词表就用人工表出矩阵，没有人工就用词典
加抽样复核出矩阵，没有LLM不影响前两层。缺方法不是错误，是这一批数
据没做那一步，所以各函数在缺列时不编造默认值，缺就是缺，缺失会一路
带到指数层的complete列与imputed计数里。

不做文本清洗与分词，输入按原样处理；不内置网络调用，LLM只接受调用者
给的backend可调用对象，凭据与模型选择留在包外；不做自动维度发现，维
度是理论选择不是统计输出；不做KANO式加权，一级变量等权是原模型的口
径，加权会把指数变成自定义指标，与文献不可比。

典型流程：variable_table 建表并校验，lexicon_encode 与 llm_encode 各
出一张长表，manual_sheet 出人工骨架，manual_check 查表，consensus 合
成矩阵，score_table 出得分，pmc_index 出指数，grade 分级，surface 出
曲面，alpha 与 compare 报信度。每一步的中间表都可直接落盘复核。
"""

_EXPORTS = {
    # 变量体系
    'variable_table': '_schema',
    'screen_dimensions': '_schema',
    'dims_of': '_schema',
    'vars_of': '_schema',
    'schema_hash': '_schema',
    # 词典法
    'lexicon_encode': '_lexicon',
    'lexicon_matrix': '_lexicon',
    'lexicon_audit': '_lexicon',
    'normalize': '_lexicon',
    # 编码长表、人工表与合并
    'make_long': '_sheet',
    'to_matrix': '_sheet',
    'manual_sheet': '_sheet',
    'manual_check': '_sheet',
    'consensus': '_sheet',
    'review_queue': '_sheet',
    'LONG_COLUMNS': '_sheet',
    'METHODS': '_sheet',
    # LLM法
    'llm_encode': '_llm',
    'llm_stability': '_llm',
    'build_prompt': '_llm',
    'parse_llm_output': '_llm',
    'validate_items': '_llm',
    # 指数
    'score_table': '_index',
    'pmc_index': '_index',
    'grade': '_index',
    'compare_dimensions': '_index',
    # 曲面
    'surface': '_surface',
    'surface_gap': '_surface',
    'polarity': '_surface',
    'concavity': '_surface',
    'surface_summary': '_surface',
    # 信度
    'alpha': '_reliability',
    'compare': '_reliability',
    'agreement_table': '_reliability',
    # 出图
    'plot_surface': '_plot',
    'plot_surface3d': '_plot',
    'plot_radar': '_plot',
    'plot_radar_compare': '_plot',
    'plot_scores': '_plot',
    'plot_pmc': '_plot',
    'plot_compare': '_plot',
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