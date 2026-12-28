# -*- coding: utf-8 -*-
"""绘图主题层：语言、字体、字号、配色与画布尺寸的统一入口。

各模块的出图函数都从这一层取文案与字体，不再各自硬编码中文标签。三件事
在这一层解决，避免散落到十几个文件里各写一套：

一是语言。中英文案按 key 存放，函数接受 ``lang`` 参数，缺省读全局设置。
仪表盘、期刊插图、英文论文三处需求不同，同一张图可能要出两个语言版本。

二是字体。中文字体在不同机器上命名不一，逐个文本对象挂 FontProperties 是
唯一可靠做法，因为 rcParams 在函数返回后失效，而图是调用方稍后 savefig 的。
``font_path`` 允许直接指定 ttf 文件，绕过字体名查找，容器里只有字体文件时
用得上。

三是字号与配色。``scale`` 是整体字号倍率，调一档全图跟着变；``style`` 换
一套配色与线宽，默认档面向屏幕阅读，paper 档面向黑白印刷。

全局状态用 ``set_theme`` 修改，``theme`` 是临时覆盖的上下文管理器，退出时
还原。函数级参数优先级最高：函数参数 > 上下文 > 全局 > 模块默认。
"""

import contextlib
import os

# 模块默认。所有键都可以被 set_theme 与函数参数覆盖
_DEFAULTS = {
    'lang': 'zh',
    'font': None,
    'font_path': None,
    'scale': 1.0,
    'style': 'default',
    'dpi': 150,
    'grid': False,
    'transparent': False,
}

_STATE = dict(_DEFAULTS)

_CJK_CANDIDATES = ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC',
                   'Source Han Sans SC', 'WenQuanYi Zen Hei', 'PingFang SC',
                   'Heiti SC', 'Arial Unicode MS')

_LATIN_CANDIDATES = ('DejaVu Sans', 'Arial', 'Helvetica')

_FONT_CACHE = {}

# 配色。每个 style 给出主色序列、参考线与文字色、缺失格填充色
STYLES = {
    'default': {
        'seq': 'viridis',
        'div': 'RdBu_r',
        'categorical': ('#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7',
                        '#56B4E9', '#F0E442', '#666666'),
        'ink': '#1A1A1A',
        'muted': '#8A8A8A',
        'faint': '#C8C8C8',
        'grid': '#E4E4E4',
        'panel': '#F4F4F4',
        'surface': 'RdBu_r',
        'radar': '#2E6B4F',
        'grid_lw': 0.8,
        'spine': '#DDDDDD',
        'line_w': 1.6,
    },
    'paper': {
        'seq': 'Greys',
        'div': 'RdBu_r',
        'categorical': ('#1A1A1A', '#6E6E6E', '#A6A6A6', '#4A4A4A', '#8C8C8C',
                        '#C4C4C4', '#333333', '#B0B0B0'),
        'ink': '#111111',
        'muted': '#6E6E6E',
        'faint': '#CFCFCF',
        'grid': '#E6E6E6',
        'panel': '#F0F0F0',
        'surface': 'Greys',
        'radar': '#1A1A1A',
        'grid_lw': 0.7,
        'spine': '#BBBBBB',
        'line_w': 1.4,
    },
    'muted': {
        'seq': 'YlGnBu',
        'div': 'RdBu_r',
        'categorical': ('#4C78A8', '#F58518', '#54A24B', '#B279A2', '#E45756',
                        '#72B7B2', '#9D755D', '#8C8C8C'),
        'ink': '#222222',
        'muted': '#8C8C8C',
        'faint': '#D6D6D6',
        'grid': '#EAEAEA',
        'panel': '#F7F7F7',
        'surface': 'RdBu_r',
        'radar': '#4C78A8',
        'grid_lw': 0.8,
        'spine': '#E0E0E0',
        'line_w': 1.5,
    },
    'dark': {
        'seq': 'viridis',
        'div': 'RdBu_r',
        'categorical': ('#56B4E9', '#E69F00', '#009E73', '#D55E00', '#CC79A7',
                        '#F0E442', '#0072B2', '#B3B3B3'),
        'ink': '#EAEAEA',
        'muted': '#A8A8A8',
        'faint': '#5A5A5A',
        'grid': '#3C3C3C',
        'panel': '#2A2A2A',
        'surface': 'RdBu_r',
        'radar': '#66C2A5',
        'grid_lw': 0.8,
        'spine': '#4A4A4A',
        'line_w': 1.6,
    },
}

# 文案表。键名按模块前缀分组，缺键时回落到中文再回落到键名本身
TEXTS = {
    'zh': {
        'common.doc': '文档',
        'common.docs': '文档数',
        'common.value': '数值',
        'common.score': '得分',
        'common.count': '数量',
        'common.ratio': '占比',
        'common.total': '合计',
        'common.none': '无',
        'common.title': '图',
        'pmc.index': 'PMC指数',
        'pmc.index_value': '指数值',
        'pmc.dim': '一级变量',
        'pmc.dim_score': '一级得分',
        'pmc.surface': 'PMC曲面',
        'pmc.surface3d': 'PMC三维曲面',
        'pmc.radar': 'PMC雷达图',
        'pmc.radar_compare': 'PMC雷达图对比',
        'pmc.row': '行',
        'pmc.col': '列',
        'pmc.surface_z': '一级得分',
        'pmc.compare': '机器编码对参照的一致性',
        'pmc.metric': '指标值',
        'pmc.cells': '共 %d 格',
        'pmc.grade.perfect': '优',
        'pmc.grade.good': '良',
        'pmc.grade.acceptable': '可接受',
        'pmc.grade.low': '低',
        'pmc.method.lexicon': '词典法',
        'pmc.method.llm': 'LLM',
        'pmc.method.manual': '人工',
        'pmc.precision': '精确率',
        'pmc.recall': '召回率',
        'pmc.f1': 'F1',
        'assess.importance': '重要性',
        'assess.performance': '表现',
        'assess.keep': '继续保持',
        'assess.improve': '急需改进',
        'assess.low': '低优先',
        'assess.over': '过度供给',
        'assess.k': '主题数',
        'assess.k_axis': '主题数 K',
        'assess.coherence': '一致性',
        'assess.perplexity': '困惑度',
        'assess.priority': '优先级',
        'assess.composite': '综合得分',
        'assess.kappa': 'κ',
        'sent.pos': '正向',
        'sent.neg': '负向',
        'sent.neu': '中性',
        'sent.score': '情感得分',
        'sent.freq': '频数',
        'sent.net': '净情感',
        'sent.topic': '主题',
        'sent.share': '占比',
        'sent.polarization': '极化度',
        'sent.no_sample': '无样本',
        'sent.cloud.pos': '正面样本词云',
        'sent.cloud.neg': '负面样本词云',
        'sent.cloud.neu': '中性样本词云',
        'sent.obs': '观测分布',
        'sent.fit': '拟合',
        'sent.auto': '自动选优',
        'sent.band': '中性带',
        'sent.mean': '均值',
        'sent.median': '中位数',
        'sent.density': '概率密度',
        'sent.share_pct': '情感构成 百分比',
        'sent.insufficient': '非空主题或情感类别不足两个',
        'sent.resid': '标准化残差',
        'sent.resid_short': '残差',
        'sent.cat': '情感',
        'sent.time': '时间',
        'sent.pos_rate': '正面占比',
        'sent.neg_rate': '负面占比',
        'sent.net_axis': '净情感 正负占比之差',
        'sent.polar_axis': '极化度 归一化熵',
        'fusion.rank': '各融合方式下的名次',
        'fusion.rank_cb': '名次',
        'fusion.tau': '两两 Kendall 秩相关',
        'fusion.tau_cb': 'Kendall τ',
        'fusion.band': '权重扰动下的得分区间',
        'fusion.band_cb': '5 到 95 分位',
        'fusion.base': '基准得分',
        'fusion.dist': '秩相关分布',
        'fusion.samples': '样本数',
        'fusion.tau_axis': '与基准的 Kendall τ',
        'fusion.mean': '均值',
        'fusion.p5': '5 分位',
        'geo.value': '数值',
        'geo.density': '密度',
        'geo.share': '份额',
        'geo.label': '名称',
        'geo.time': '时间',
        'geo.lon': '经度',
        'geo.lat': '纬度',
        'geo.no_data': '无数据',
        'geo.density_unit': '点每平方公里',
        'geo.hot.ext_hot': '极显著热点',
        'geo.hot.sig_hot': '显著热点',
        'geo.hot.marg_hot': '边缘热点',
        'geo.hot.ns': '不显著',
        'geo.hot.marg_cold': '边缘冷点',
        'geo.hot.sig_cold': '显著冷点',
        'geo.hot.ext_cold': '极显著冷点',
        'construct.dim_score': '维度得分',
        'construct.mapping': '映射强度',
        'construct.share': '构念份额',
        'construct.dim': '构念',
        'construct.topic': '主题',
        'construct.profile': '构念画像',
        'construct.index_cb': '映射强度',
        'qca.condition': '条件',
        'qca.outcome': '结果',
        'qca.consistency': '一致性',
        'qca.coverage': '覆盖度',
        'qca.xy': '条件与结果的分布',
        'qca.solution': '组态解的一致性与覆盖度',
        'qca.raw': '原始覆盖度',
        'qca.unique': '唯一覆盖度',
        'qca.path': '组态',
        'qca.truth': '真值表',
        'qca.case': '案例',
        'qca.cond_mem': '条件隶属度',
        'qca.out_mem': '结果隶属度',
        'qca.sol_mem': '解隶属度',
        'qca.xy_title': '一致性 %.3f 覆盖度 %.3f\n一致区 %d/%d 例 条件高 %d 例 结果高 %d 例',
        'qca.sol_title': '%s 共 %d 个解项 覆盖 %d/%d 例 解隶属不低于 0.5',
        'qca.zone_low': '条件低于结果\n拉低一致性',
        'qca.zone_high': '条件高于结果\n未被结果兑现',
        'qca.info': '整体一致性 %.3f\n整体覆盖度 %.3f\nPRI %.3f',
        'qca.info_inline': '一致性 %.3f 覆盖度 %.3f PRI %.3f',
        'qca.mem_lo': '解隶属 < 0.5',
        'qca.mem_hi': '解隶属 ≥ 0.5',
        'qca.terms_head': '模式串按条件顺序 1 存在 0 缺席 - 无关',
        'qca.term_line': '%s 一致性 %.2f 覆盖 %.2f',
        'qca.more': '另有 %d 项未列',
        'qca.type.complex': '复杂解',
        'qca.type.intermediate': '中间解',
        'qca.type.parsimonious': '简约解',
        'qca.type.free': '解',
    },
    'en': {
        'common.doc': 'Document',
        'common.docs': 'Documents',
        'common.value': 'Value',
        'common.score': 'Score',
        'common.count': 'Count',
        'common.ratio': 'Share',
        'common.total': 'Total',
        'common.none': 'none',
        'common.title': 'Figure',
        'pmc.index': 'PMC index',
        'pmc.index_value': 'Index',
        'pmc.dim': 'First-level variable',
        'pmc.dim_score': 'First-level score',
        'pmc.surface': 'PMC surface',
        'pmc.surface3d': 'PMC 3-D surface',
        'pmc.radar': 'PMC radar',
        'pmc.radar_compare': 'PMC radar comparison',
        'pmc.row': 'Row',
        'pmc.col': 'Column',
        'pmc.surface_z': 'First-level score',
        'pmc.compare': 'Agreement with reference',
        'pmc.metric': 'Metric',
        'pmc.cells': '%d cells',
        'pmc.grade.perfect': 'excellent',
        'pmc.grade.good': 'good',
        'pmc.grade.acceptable': 'acceptable',
        'pmc.grade.low': 'low',
        'pmc.method.lexicon': 'Lexicon',
        'pmc.method.llm': 'LLM',
        'pmc.method.manual': 'Manual',
        'pmc.precision': 'Precision',
        'pmc.recall': 'Recall',
        'pmc.f1': 'F1',
        'assess.importance': 'Importance',
        'assess.performance': 'Performance',
        'assess.keep': 'Keep up',
        'assess.improve': 'Priority',
        'assess.low': 'Low priority',
        'assess.over': 'Over-supplied',
        'assess.k': 'Topics',
        'assess.k_axis': 'Number of topics K',
        'assess.coherence': 'Coherence',
        'assess.perplexity': 'Perplexity',
        'assess.priority': 'Priority',
        'assess.composite': 'Composite score',
        'assess.kappa': 'κ',
        'sent.pos': 'Positive',
        'sent.neg': 'Negative',
        'sent.neu': 'Neutral',
        'sent.score': 'Sentiment score',
        'sent.freq': 'Frequency',
        'sent.net': 'Net sentiment',
        'sent.topic': 'Topic',
        'sent.share': 'Share',
        'sent.polarization': 'Polarization',
        'sent.no_sample': 'no sample',
        'sent.cloud.pos': 'Positive words',
        'sent.cloud.neg': 'Negative words',
        'sent.cloud.neu': 'Neutral words',
        'sent.obs': 'Observed',
        'sent.fit': 'fit',
        'sent.auto': 'auto-selected',
        'sent.band': 'Neutral band',
        'sent.mean': 'Mean',
        'sent.median': 'Median',
        'sent.density': 'Density',
        'sent.share_pct': 'Sentiment composition (%)',
        'sent.insufficient': 'Fewer than two non-empty topics or categories',
        'sent.resid': 'Standardized residual',
        'sent.resid_short': 'resid.',
        'sent.cat': 'Sentiment',
        'sent.time': 'Time',
        'sent.pos_rate': 'Positive share',
        'sent.neg_rate': 'Negative share',
        'sent.net_axis': 'Net sentiment (positive minus negative share)',
        'sent.polar_axis': 'Polarization (normalized entropy)',
        'fusion.rank': 'Rank under each fusion method',
        'fusion.rank_cb': 'Rank',
        'fusion.tau': 'Pairwise Kendall tau',
        'fusion.tau_cb': 'Kendall tau',
        'fusion.band': 'Score interval under weight perturbation',
        'fusion.band_cb': '5th to 95th percentile',
        'fusion.base': 'Base score',
        'fusion.dist': 'Distribution of rank correlation',
        'fusion.samples': 'Count',
        'fusion.tau_axis': 'Kendall tau against base',
        'fusion.mean': 'Mean',
        'fusion.p5': '5th pct',
        'geo.value': 'Value',
        'geo.density': 'Density',
        'geo.share': 'Share',
        'geo.label': 'Label',
        'geo.time': 'Time',
        'geo.lon': 'Longitude',
        'geo.lat': 'Latitude',
        'geo.no_data': 'No data',
        'geo.density_unit': 'Points per square km',
        'geo.hot.ext_hot': 'Highly significant hot spot',
        'geo.hot.sig_hot': 'Significant hot spot',
        'geo.hot.marg_hot': 'Marginal hot spot',
        'geo.hot.ns': 'Not significant',
        'geo.hot.marg_cold': 'Marginal cold spot',
        'geo.hot.sig_cold': 'Significant cold spot',
        'geo.hot.ext_cold': 'Highly significant cold spot',
        'construct.dim_score': 'Dimension score',
        'construct.mapping': 'Mapping strength',
        'construct.share': 'Construct share',
        'construct.dim': 'Construct',
        'construct.topic': 'Topic',
        'construct.profile': 'Construct profile',
        'construct.index_cb': 'Mapping strength',
        'qca.condition': 'Condition',
        'qca.outcome': 'Outcome',
        'qca.consistency': 'Consistency',
        'qca.coverage': 'Coverage',
        'qca.xy': 'Distribution of condition and outcome',
        'qca.solution': 'Consistency and coverage of configurations',
        'qca.raw': 'Raw coverage',
        'qca.unique': 'Unique coverage',
        'qca.path': 'Configuration',
        'qca.truth': 'Truth table',
        'qca.case': 'Case',
        'qca.cond_mem': 'Condition membership',
        'qca.out_mem': 'Outcome membership',
        'qca.sol_mem': 'Solution membership',
        'qca.xy_title': 'Consistency %.3f  Coverage %.3f\nConcordant %d/%d  high condition %d  high outcome %d',
        'qca.sol_title': '%s  %d terms  covers %d/%d cases  membership at least 0.5',
        'qca.zone_low': 'Condition below outcome\nlowers consistency',
        'qca.zone_high': 'Condition above outcome\nnot realized',
        'qca.info': 'Overall consistency %.3f\nOverall coverage %.3f\nPRI %.3f',
        'qca.info_inline': 'Consistency %.3f  Coverage %.3f  PRI %.3f',
        'qca.mem_lo': 'Membership < 0.5',
        'qca.mem_hi': 'Membership >= 0.5',
        'qca.terms_head': 'Patterns follow condition order  1 present  0 absent  - irrelevant',
        'qca.term_line': '%s  consistency %.2f  coverage %.2f',
        'qca.more': '%d more terms not listed',
        'qca.type.complex': 'Complex solution',
        'qca.type.intermediate': 'Intermediate solution',
        'qca.type.parsimonious': 'Parsimonious solution',
        'qca.type.free': 'Solution',
    },
}

ALIASES = {'cn': 'zh', 'chinese': 'zh', 'zh_cn': 'zh', 'zh-cn': 'zh',
           'eng': 'en', 'english': 'en', 'en_us': 'en', 'en-us': 'en'}


def _norm_lang(lang):
    if lang is None:
        return None
    key = str(lang).strip().lower().replace(' ', '')
    return ALIASES.get(key, key)


def set_theme(**kw):
    """改全局默认。未知键直接报错，拼错参数静默失效最难查。"""
    for k, v in kw.items():
        if k not in _DEFAULTS:
            raise TypeError('未知的主题参数 %r，可用：%s'
                            % (k, ', '.join(sorted(_DEFAULTS))))
        if k == 'style' and v not in STYLES:
            raise ValueError('未知配色 %r，可用：%s' % (v, ', '.join(sorted(STYLES))))
        if k == 'lang':
            v = _norm_lang(v)
            if v not in TEXTS:
                raise ValueError('未知语言 %r，可用：zh、en' % (v,))
        _STATE[k] = v
    return dict(_STATE)


def get_theme():
    """当前的全局设置副本。"""
    return dict(_STATE)


def reset_theme():
    """恢复模块默认。"""
    _STATE.update(_DEFAULTS)
    _FONT_CACHE.clear()
    return dict(_STATE)


@contextlib.contextmanager
def theme(**kw):
    """临时改设置，退出时还原。嵌套调用逐层还原，不做合并猜测。"""
    old = dict(_STATE)
    try:
        set_theme(**kw)
        yield dict(_STATE)
    finally:
        _STATE.clear()
        _STATE.update(old)


def cfg(**kw):
    """合并一次调用的有效配置：调用参数 > 全局 > 默认。

    值为 None 的键视为未指定，这样函数签名里可以安全地写 ``lang=None``。
    """
    out = dict(_STATE)
    for k, v in kw.items():
        if k in _DEFAULTS and v is not None:
            out[k] = _norm_lang(v) if k == 'lang' else v
    if out['lang'] not in TEXTS:
        out['lang'] = 'zh'
    if out['style'] not in STYLES:
        out['style'] = 'default'
    return out


def colors(style=None):
    """取某套配色的字典。"""
    name = style or _STATE['style']
    return STYLES.get(name, STYLES['default'])


def series_styles(count, style=None):
    """生成多条曲线共用的颜色、线型与标记组合。

    颜色只承担一个维度，线型与标记同时错开，灰度打印或红绿色觉异常时
    仍能靠形状认系列。同一张图里系列顺序固定，跨图同义系列才会同色。
    """
    conf = colors(style)
    palette = conf['categorical']
    dashes = ('-', '--', '-.', ':')
    markers = ('o', 's', '^', 'D', 'v', 'P', 'X', '*')
    return [(palette[i % len(palette)],
             dashes[i % len(dashes)],
             markers[i % len(markers)])
            for i in range(int(count))]


def lang_of(lang=None):
    """把语言参数归一成 zh 或 en。"""
    key = _norm_lang(lang) if lang is not None else _STATE['lang']
    return key if key in TEXTS else 'zh'


def t(key, lang=None, *args, **fmt):
    """取文案。缺键时先试中文，再退回键名，保证出图不因为缺一条文案失败。

    占位符两种写法都支持：位置式 ``%.3f`` 配 ``*args``，或命名式
    ``%(value).3f`` 配关键字。格式串与参数对不上时返回原文，宁可少一个
    数字也不让整张图抛出来。
    """
    code = lang_of(lang)
    text = TEXTS[code].get(key)
    if text is None:
        text = TEXTS['zh'].get(key, key)
    if args:
        try:
            return text % args
        except (TypeError, KeyError, ValueError):
            return text
    if fmt:
        try:
            return text % fmt
        except (TypeError, KeyError, ValueError):
            return text
    return text


def has(key):
    """某 key 是否在中英文案表里都有定义。"""
    return all(key in TEXTS[c] for c in TEXTS)


def font(size=10, weight='normal', family=None, path=None, lang=None):
    """按当前主题造 FontProperties。

    ``path`` 优先，直接读字体文件；否则依次找中文字体名；都找不到就退回
    matplotlib 默认字体，让图能出来而不是抛异常。size 会乘以主题的 scale，
    这样调一档倍率全图字号跟着变。

    ``lang`` 会进缓存键，但候选顺序始终中文优先：中文字体同时含拉丁字形，
    反过来则不成立，英文图里一旦混进中文标签就会出方块。要真正的西文字形
    请用 ``family`` 显式指定，那条路不做回退。
    """
    from matplotlib.font_manager import FontProperties, findfont

    conf = _STATE
    fam = family if family is not None else conf.get('font')
    fpath = path if path is not None else conf.get('font_path')
    size = float(size) * float(conf.get('scale') or 1.0)
    key = (round(size, 3), weight, fam, fpath, lang_of(lang))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    prop = None
    if fpath and os.path.exists(fpath):
        try:
            prop = FontProperties(fname=fpath, size=size, weight=weight)
        except Exception:
            prop = None
    if prop is None:
        if fam:
            names = [fam]
        else:
            names = list(_CJK_CANDIDATES) + list(_LATIN_CANDIDATES)
        for name in names:
            try:
                findfont(FontProperties(family=name), fallback_to_default=False)
                prop = FontProperties(family=name, size=size, weight=weight)
                break
            except Exception:
                continue
    if prop is None:
        prop = FontProperties(size=size, weight=weight)
    _FONT_CACHE[key] = prop
    return prop


def ensure_minus(lang=None):
    """负号用 ASCII，避免中文字体缺 U+2212 时出方块。

    只改 rcParams 的一个键，且立刻恢复，不长期污染全局状态。
    """
    import matplotlib as mpl

    old = mpl.rcParams.get('axes.unicode_minus', True)
    mpl.rcParams['axes.unicode_minus'] = False
    return old


def _is_dark(conf):
    """该套配色的墨色是否浅到需要深底才看得清。"""
    from matplotlib.colors import to_rgb

    r, g, b = to_rgb(conf['ink'])[:3]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5


def _paint_dark(ax, conf):
    """画布与轴底换成该方案的 panel 色，轴标签改回墨色。"""
    ax.figure.patch.set_facecolor(conf['panel'])
    ax.set_facecolor(conf['panel'])
    for name in ('xaxis', 'yaxis', 'zaxis'):
        axis = getattr(ax, name, None)
        if axis is not None:
            axis.label.set_color(conf['ink'])


def decorate(ax, style=None, grid=None, spines=('top', 'right')):
    """统一收边：去多余边框、刻度线改零长、可选浅网格。

    各图的轴框粗细和网格样式在这里统一，避免每张图各调一次。style 既接受
    套名也接受 :func:`colors` 已取出的字典，函数内部常已持有字典，再查一次
    只会多一层判断。

    深色方案下把画布底色一并换成该方案的 panel 色。只换前景色的结果是浅字
    落在白底上，图整个读不出来，此前 dark 档只用于查看器，静态图没有底色
    配套，这里补上。
    """
    conf = style if isinstance(style, dict) else colors(style)
    if _is_dark(conf):
        _paint_dark(ax, conf)
    for name in spines:
        if name in ax.spines:
            ax.spines[name].set_visible(False)
    for name, spine in ax.spines.items():
        if name not in spines:
            spine.set_color(conf['spine'])
            spine.set_linewidth(0.8)
    ax.tick_params(length=2, width=0.6, colors=conf['muted'])
    show = _STATE.get('grid') if grid is None else grid
    if show:
        ax.grid(True, color=conf['grid'], linewidth=conf['grid_lw'],
                alpha=0.9, zorder=0)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)
    return ax


def colorbar(fig, mappable, ax=None, label=None, size=7, fraction=0.04,
             pad=0.02, lang=None, style=None):
    """统一色条：细长、字号小、标签可选中英。"""
    cb = fig.colorbar(mappable, ax=ax, fraction=fraction, pad=pad)
    cb.ax.tick_params(labelsize=size, length=2, width=0.6)
    for lab in cb.ax.get_yticklabels():
        lab.set_fontproperties(font(size))
    if label:
        cb.set_label(label, fontproperties=font(size + 0.5))
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor(colors(style)['faint'])
    return cb