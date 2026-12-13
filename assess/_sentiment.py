# -*- coding: utf-8 -*-
"""情感结构、差异与演化。

这一层把「每文档一个极性标签」扩展成三组问题：主题之间的情感构成有
没有差异，差异有多大；单个主题内部是意见一致还是两极分化；情感构成
随时间怎么走。所有输入仍是文档主题矩阵与标签，不引入新的情感推断。

卡方检验只用于判断构成是否独立，不替代效应量。样本量一大，微小的
构成差异也会显著，所以同时给 Cramér's V 与最小期望频数，让调用方
自己判断这个差异值不值得解释。
"""

import warnings

import numpy as np
import pandas as pd


def _hard_topic(doc_topic):
    theta = np.asarray(doc_topic, dtype=float)
    if theta.ndim == 1:
        return theta.astype(int), int(theta.max()) + 1 if theta.size else 0
    if theta.ndim == 2:
        return theta.argmax(axis=1), theta.shape[1]
    raise ValueError('doc_topic 必须是一维或二维')


# 各家情感模型的输出区间互不相同：VADER 与 TextBlob 给 -1 到 1，
# SnowNLP、多个中文分类器给 0 到 1 的概率，大模型打通常给 1 到 5
# 或 0 到 10。本包把连续分统一到 0 到 1、中性 0.5，所有拟合、聚合
# 与出图都按这个口径，外部输出先过一遍 normalize_sentiment。
_SCALE_RANGE = {
    'neg11': (-1.0, 1.0),
    '01': (0.0, 1.0),
    '1_5': (1.0, 5.0),
    '0_10': (0.0, 10.0),
    '0_100': (0.0, 100.0),
}
_SCALE_CN = {
    'neg11': '-1 到 1',
    '01': '0 到 1',
    '1_5': '1 到 5',
    '0_10': '0 到 10',
    '0_100': '0 到 100',
}


def detect_sentiment_scale(score):
    """按取值范围判断外部情感分属于哪种尺度。

    只看最小与最大值：出现负值即 -1 到 1，不超过 1 即 0 到 1，再往上
    依次按 1 到 5、0 到 10、0 到 100 判。判断可能失手，例如 1 到 5 的
    打分恰好都落在 1 到 2 之间会被认成 0 到 1，此时显式给 source。

    Returns
    -------
    str
        neg11、01、1_5、0_10、0_100 之一。
    """
    s = np.asarray(score, dtype=float).ravel()
    s = s[np.isfinite(s)]
    if s.size == 0:
        raise ValueError('情感分为空')
    lo, hi = float(s.min()), float(s.max())
    if lo < -1e-9:
        if hi <= 1.0 + 1e-9:
            # 有负值但低于 -1，说明不是零对称的余弦或词典得分，不能猜
            if lo < -1.0 - 1e-9:
                raise ValueError('最小值 %.3f 低于 -1，不在已知尺度内' % lo)
            return 'neg11'
        raise ValueError('最小值 %.3f 为负而最大值 %.3f 超过 1，不在已知尺度内' % (lo, hi))
    if hi <= 1.0 + 1e-9:
        return '01'
    if hi <= 5.0 + 1e-9:
        return '1_5'
    if hi <= 10.0 + 1e-9:
        return '0_10'
    if hi <= 100.0 + 1e-9:
        return '0_100'
    raise ValueError('最大值 %.3f 超出已知尺度，请显式给 source' % hi)


def normalize_sentiment(score, source='auto', target='01'):
    """把不同模型的情感分映射到本库统一尺度。

    Parameters
    ----------
    score : array_like
        外部模型给出的情感分。
    source : {'auto', 'neg11', '01', '1_5', '0_10', '0_100'}
        输入尺度。auto 交给 :func:`detect_sentiment_scale` 判断。
    target : {'01', 'neg11'}
        输出尺度。拟合、聚合与出图按 0 到 1，中性 0.5；要喂给按零对称
        判正负的旧代码时取 neg11。

    Returns
    -------
    numpy.ndarray
        与输入等长的浮点数组，截断在输出区间内。映射后的中性点：
        target 为 01 时 0.5，为 neg11 时 0。

    Notes
    -----
    线性映射，不改变分布形状，因此拟合、KS 检验与秩相关的结果不受影响，
    受影响的是「正负各占多少」这类依赖中性点的统计量。
    """
    s = np.asarray(score, dtype=float)
    flat = s.ravel()
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        raise ValueError('情感分为空')
    src = detect_sentiment_scale(finite) if source == 'auto' else str(source)
    if src not in _SCALE_RANGE:
        raise ValueError('source 只接受 auto 与 %s，收到 %r'
                         % ('、'.join(_SCALE_RANGE), source))
    if target not in ('01', 'neg11'):
        raise ValueError("target 只接受 '01' 与 'neg11'，收到 %r" % (target,))
    lo, hi = _SCALE_RANGE[src]
    if finite.min() < lo - 1e-9 or finite.max() > hi + 1e-9:
        raise ValueError('取值 %.3f 到 %.3f 超出 %s 的区间 %s，检查 source'
                         % (finite.min(), finite.max(), src, _SCALE_CN[src]))
    unit = (flat - lo) / (hi - lo)
    out = unit if target == '01' else 2.0 * unit - 1.0
    return np.clip(out, 0.0, 1.0) if target == '01' else np.clip(out, -1.0, 1.0)


def polarization(labels, positive=1, negative=-1, neutral=0):
    """极性分布的归一化熵，衡量意见是否两极分化。

    全样本同向时为 0，在标签体系上均匀分布时为 1。分母取标签体系的
    类别数，由 neutral 是否为 None 决定二类或三类，不看样本里是否真的
    出现中性。缺一类时分子自然变小，表示该主题比均匀分布更集中，不是
    被放大。
    """
    arr = np.asarray(labels).ravel()
    total = arr.size
    if total == 0:
        return np.nan
    counts = [int((arr == positive).sum()), int((arr == negative).sum())]
    if neutral is not None:
        counts.append(int((arr == neutral).sum()))
    p = np.array([c for c in counts if c > 0], dtype=float) / total
    if p.size <= 1:
        return 0.0
    # 分母按标签体系定，不按样本出现的类别定。某主题恰好没有中性样本
    # 时，它的正负分布仍与三类体系的最大熵相比，跨主题才可横向比较。
    n_cat = 2 if neutral is None else 3
    return float(-(p * np.log(p)).sum() / np.log(n_cat))


def sentiment_profile(doc_topic, labels, topic_names=None, scores=None,
                      positive=1, negative=-1, neutral=0, weight='hard',
                      min_docs=1):
    """每主题的情感构成、净情感与极化度。

    Parameters
    ----------
    doc_topic : array_like
        二维主题分布或一维硬标签。
    labels : array_like
        每文档的情感极性。
    topic_names : list of str, optional
        主题名。
    scores : array_like, optional
        连续情感分，给了就多算一列 mean_score，便于和极性对照。
    weight : {'hard', 'soft'}
        与 sentiment_cross 一致。
    min_docs : int, default 1
        文档数低于该值的主题标记为样本不足，排序时应排除。

    Returns
    -------
    pandas.DataFrame
        每主题一行，列为 topic、name、n、pos、neg、neu、pos_rate、
        neg_rate、neu_rate、net、polar、mean_score、enough。
    """
    from ._cross import sentiment_cross

    theta = np.asarray(doc_topic, dtype=float)
    lab = np.asarray(labels).ravel()
    cross = sentiment_cross(theta, lab, topic_names=topic_names, positive=positive,
                            negative=negative, neutral=neutral, weight=weight,
                            num_topics=None if theta.ndim == 2 else _hard_topic(theta)[1])

    hard, _k = _hard_topic(theta)
    if len(hard) != len(lab):
        raise ValueError('文档数 %d 与情感标签数 %d 不一致' % (len(hard), len(lab)))

    if scores is not None:
        sc = np.asarray(scores, dtype=float).ravel()
        if len(sc) != len(lab):
            raise ValueError('情感分数长度 %d 与标签长度 %d 不一致' % (len(sc), len(lab)))

    rows = []
    for _, r in cross.iterrows():
        t = int(r['topic'])
        mask = hard == t
        if weight == 'soft' and theta.ndim == 2:
            w = theta[:, t]
            n_eff = float(w.sum())
            mean_score = float((w * sc).sum() / n_eff) if scores is not None and n_eff > 0 else np.nan
            # 软分配下文档不对应唯一主题，主题内极化度没有定义
            polar = np.nan
        else:
            mean_score = float(sc[mask].mean()) if scores is not None and mask.any() else np.nan
            polar = polarization(lab[mask], positive, negative, neutral)
        net = (r['pos_rate'] - r['neg_rate']) if r['n'] > 0 else np.nan
        rows.append({
            'topic': t,
            'name': r['name'],
            'n': r['n'],
            'pos': r['pos'],
            'neg': r['neg'],
            'neu': r['neu'],
            'pos_rate': r['pos_rate'],
            'neg_rate': r['neg_rate'],
            'neu_rate': r['neu'] / r['n'] if r['n'] > 0 else np.nan,
            'net': net,
            'polar': polar,
            'mean_score': mean_score,
            'enough': bool(r['n'] >= min_docs),
        })

    out = pd.DataFrame(rows)
    out.attrs['weight'] = weight
    out.attrs['neutral_used'] = bool((lab == neutral).any()) if neutral is not None else False
    return out


def sentiment_test(profile_or_cross, labels=None, positive=1, negative=-1, neutral=0):
    """主题与情感的独立性检验。

    返回卡方统计量、p 值、自由度、Cramér's V 与最小期望频数。期望频数
    小于 5 的格子占比超过两成时给出提示，此时卡方近似不可靠，应改用
    精确检验或合并类别，库不替调用方做这个决定。
    """
    from scipy import stats

    if labels is None:
        table = profile_or_cross
        if not {'pos', 'neg'}.issubset(set(table.columns)):
            raise ValueError('传入表需要包含 pos 与 neg 列，或同时给 labels')
        cols = ['pos', 'neg']
        if 'neu' in table.columns and float(table['neu'].sum()) > 0:
            cols.append('neu')
        observed = table[cols].to_numpy(dtype=float)
    else:
        from ._cross import sentiment_cross

        cross = sentiment_cross(profile_or_cross, labels, positive=positive,
                                negative=negative, neutral=neutral)
        cols = ['pos', 'neg']
        if float(cross['neu'].sum()) > 0:
            cols.append('neu')
        observed = cross[cols].to_numpy(dtype=float)

    observed = observed[observed.sum(axis=1) > 0]
    if observed.shape[0] < 2 or observed.shape[1] < 2:
        raise ValueError('至少需要两个非空主题与两类情感才能做独立性检验')

    chi2, p, dof, expected = stats.chi2_contingency(observed, correction=False)
    n = observed.sum()
    cramers_v = float(np.sqrt(chi2 / (n * min(observed.shape[0] - 1, observed.shape[1] - 1))))
    small = float((expected < 5).mean())
    if small > 0.2:
        warnings.warn('期望频数小于 5 的格子占 %.0f%%，卡方近似不可靠' % (small * 100),
                      RuntimeWarning, stacklevel=2)

    return pd.Series({
        'chi2': float(chi2),
        'p': float(p),
        'dof': int(dof),
        'cramers_v': cramers_v,
        'n': float(n),
        'min_expected': float(expected.min()),
        'small_cell_share': small,
    })


def sentiment_trend(doc_topic, labels, times, topic_names=None, freq='Q',
                    bins=None, positive=1, negative=-1, neutral=0, weight='hard'):
    """按时间分箱的主题情感演化。

    Parameters
    ----------
    times : array_like
        时间戳或可排序的数值。能转成日期的按 freq 分箱，转不了的按
        bins 等宽切分。
    freq : {'M', 'Q', 'Y'}
        日期分箱粒度，仅对可转日期的输入生效。
    bins : int, optional
        数值型时间的等宽箱数，缺省 6。

    Returns
    -------
    pandas.DataFrame
        长表，每主题每期一行，列为 topic、name、period、n、pos、neg、
        neu、pos_rate、neg_rate、net。
    """
    from ._cross import sentiment_cross

    theta = np.asarray(doc_topic, dtype=float)
    lab = np.asarray(labels).ravel()
    hard, k = _hard_topic(theta)
    if len(hard) != len(times):
        raise ValueError('时间长度 %d 与文档数 %d 不一致' % (len(times), len(hard)))
    if len(lab) != len(hard):
        raise ValueError('情感标签长度 %d 与文档数 %d 不一致' % (len(lab), len(hard)))

    names = topic_names or ['T%d' % t for t in range(k)]

    num_bins = None
    raw = pd.Series(list(times))
    # 整数时间戳会被 pandas 当成纳秒日期，判断必须落在原始类型上，
    # 否则年份、季度序号这类数值时间会被压成同一期
    is_time_like = (pd.api.types.is_datetime64_any_dtype(raw)
                    or pd.api.types.is_object_dtype(raw)
                    or pd.api.types.is_string_dtype(raw))
    parsed = pd.to_datetime(raw, errors='coerce') if is_time_like else pd.Series(pd.NaT, index=raw.index)
    if is_time_like and parsed.notna().all():
        key = parsed.dt.to_period(freq).astype(str)
        order = sorted(key.unique())
    else:
        numeric = pd.to_numeric(raw, errors='coerce')
        if numeric.isna().any():
            raise ValueError('时间列既不能全部转成日期，也不能全部转成数值')
        n_bins = int(bins or 6)
        cut = pd.cut(numeric, bins=n_bins)
        # 区间字符串在横轴上太长，改用 P1 到 Pn，边界另存进 attrs
        codes = cut.cat.codes
        uniq = sorted(set(int(c) for c in codes if c >= 0))
        code_to_label = {c: 'P%d' % (i + 1) for i, c in enumerate(uniq)}
        key = pd.Series([code_to_label.get(int(c), 'NA') for c in codes], index=raw.index)
        order = [code_to_label[c] for c in uniq]
        num_bins = {code_to_label[c]: (float(cut.cat.categories[c].left),
                                       float(cut.cat.categories[c].right)) for c in uniq}

    frame = pd.DataFrame({'topic': hard, 'label': lab, 'period': key})
    rows = []
    for period in order:
        sub = frame[frame['period'] == period]
        if sub.empty:
            continue
        cross = sentiment_cross(sub['topic'].to_numpy(), sub['label'].to_numpy(),
                                topic_names=names, positive=positive,
                                negative=negative, neutral=neutral, weight='hard',
                                num_topics=k)
        for _, r in cross.iterrows():
            rows.append({
                'topic': int(r['topic']),
                'name': r['name'],
                'period': period,
                'n': r['n'],
                'pos': r['pos'],
                'neg': r['neg'],
                'neu': r['neu'],
                'pos_rate': r['pos_rate'],
                'neg_rate': r['neg_rate'],
                'net': (r['pos_rate'] - r['neg_rate']) if r['n'] > 0 else np.nan,
            })

    out = pd.DataFrame(rows)
    out.attrs['freq'] = freq
    out.attrs['periods'] = order
    out.attrs['bins'] = num_bins
    return out


# 0 到 1 的连续分数天然有界，但情感数据的形状不止一种：两端堆积的用
# 有界族，单边堆积的用右偏族，无界分布只作对照。分四档，默认档覆盖
# 常见形状，扩展档把重尾与卡方也放进来，代价是拟合时间翻倍。
_POOL = {
    'core': ('beta', 'truncnorm', 'arcsine', 'uniform', 'norm'),
    'bounded': ('beta', 'truncnorm', 'johnsonsb', 'triang',
                'arcsine', 'uniform'),
    'default': ('beta', 'truncnorm', 'johnsonsb', 'triang',
                'arcsine', 'uniform',
                'lognorm', 'gamma', 'expon', 'weibull_min',
                'skewnorm', 'norm'),
    'extended': ('beta', 'truncnorm', 'johnsonsb', 'triang',
                 'arcsine', 'uniform',
                 'lognorm', 'gamma', 'expon', 'weibull_min',
                 'skewnorm', 'norm',
                 'chi2', 'invgamma', 't', 'laplace', 'logistic'),
}
_CANDIDATE_PRIOR = _POOL['default']

# 位置与尺度固定到定义域的分布，自由参数只剩形状
_FIXED_LOCSCALE = ('beta', 'truncnorm', 'johnsonsb', 'triang')
# 只把左端钉在 0 的右偏分布，右端交给 scale 去拉
_FIXED_LOC = ('lognorm', 'gamma', 'expon', 'weibull_min', 'chi2', 'invgamma')
# 离散分布不适合连续的情感分，传进来直接点名报错，不静默当作拟合失败
_DISCRETE = ('binom', 'poisson', 'nbinom', 'geom', 'hypergeom')

# scipy 的分布名是缩写，用户口头说的是全称，收下常见的几种写法再去查表
_ALIAS = {
    'normal': 'norm', 'gaussian': 'norm',
    'beta分布': 'beta', '正态': 'norm',
    'lognormal': 'lognorm', 'exponential': 'expon',
    'johnson_sb': 'johnsonsb', 'Johnson SB': 'johnsonsb',
    'student_t': 't', '学生t': 't', '卡方': 'chi2',
    '韦布尔': 'weibull_min', '伽马': 'gamma', '三角': 'triang',
}


def _fit_one(name, s, stats, bounds):
    lo, hi = bounds
    if name in ('arcsine', 'uniform'):
        # 两者在 0 到 1 上没有自由参数，fit 会因参数全被固定而报错
        return (lo, hi - lo), 0
    if name in _DISCRETE:
        raise ValueError('%s 是离散分布，情感分是连续值，不能直接拟合' % name)
    dist = getattr(stats, name, None)
    if dist is None or not hasattr(dist, 'fit'):
        raise ValueError('scipy.stats 里没有可拟合的分布 %r' % (name,))
    if name in _FIXED_LOCSCALE:
        params = dist.fit(s, floc=lo, fscale=hi - lo)
        fixed = 2
    elif name in _FIXED_LOC:
        params = dist.fit(s, floc=lo)
        fixed = 1
    else:
        # 无界分布只作对照，位置与尺度都交给 fit
        params = dist.fit(s)
        fixed = 0
    # 被固定的参数不算自由度，否则 AIC 会把有界族系统性地判差
    return tuple(float(x) for x in params), len(params) - fixed


def _loglik(name, s, params, stats, bounds=(0.0, 1.0), eps=1e-6):
    lo, hi = bounds
    # 截断点跟着定义域走，写死 1.0 会在别的区间上把概率密度的边界切错
    x = np.clip(s, lo + eps, hi - eps)
    dist = getattr(stats, name)
    with np.errstate(divide='ignore', invalid='ignore'):
        lp = dist.logpdf(x, *params)
    lp = np.asarray(lp, dtype=float)
    if not np.all(np.isfinite(lp)):
        return np.nan
    return float(lp.sum())


def fit_sentiment_dist(score, candidates=None, criterion='aic', bounds=(0.0, 1.0),
                       pool='default'):
    """对 0 到 1 的连续分数拟合多个候选分布，按准则挑最优。

    Parameters
    ----------
    score : array_like
        情感分、满意度、概率一类有界连续值。
    candidates : sequence of str, optional
        scipy.stats 里的分布名，给了就忽略 ``pool``。
    criterion : {'aic', 'bic', 'ks'}
        aic 与 bic 取小，ks 取 KS 检验 p 值大者。样本量很大时 aic 与 bic
        都会偏向参数多的分布，此时用 ks 更稳。
    bounds : tuple
        分数的定义域，与 loc、scale 一起固定，避免 beta 把端点平移出界。
    pool : {'core', 'bounded', 'default', 'extended'}
        候选池。core 是原先的五个，bounded 补上 Johnson SB 与三角分布，
        default 再加对数正态、伽马、指数、韦布尔与偏态正态这类右偏族，
        extended 再加卡方、逆伽马、学生 t、拉普拉斯与逻辑斯谛。

    Returns
    -------
    pandas.DataFrame
        按准则排序的拟合表，列为 dist、k、loglik、aic、bic、ks、p、params。
        表上 ``attrs['chosen']`` 记选中的分布名，``attrs['note']`` 记退化原因。
    """
    from scipy import stats

    s = np.asarray(score, dtype=float).ravel()
    s = s[np.isfinite(s)]
    if s.size == 0:
        raise ValueError('输入为空')
    lo, hi = float(bounds[0]), float(bounds[1])
    if s.min() < lo or s.max() > hi:
        raise ValueError('取值必须落在 %g 到 %g 之间' % (lo, hi))
    if criterion not in ('aic', 'bic', 'ks'):
        raise ValueError("criterion 只接受 'aic'、'bic'、'ks'，收到 %r" % (criterion,))
    if candidates is None:
        if pool not in _POOL:
            raise ValueError('pool 只接受 %s，收到 %r'
                             % ('、'.join(sorted(_POOL)), pool))
        candidates = _POOL[pool]

    names = [_ALIAS.get(str(n), str(n)) for n in candidates]
    n = int(s.size)
    rows, skipped = [], []
    for name in names:
        try:
            params, k = _fit_one(name, s, stats, (lo, hi))
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            skipped.append('%s: %s' % (name, exc))
            continue
        ll = _loglik(name, s, params, stats, (lo, hi))
        if not np.isfinite(ll):
            skipped.append('%s: 似然不可计算' % name)
            continue
        ks = stats.kstest(s, name, args=params)
        rows.append({
            'dist': name, 'k': int(k), 'loglik': ll,
            'aic': 2.0 * k - 2.0 * ll,
            'bic': k * np.log(n) - 2.0 * ll if n > 1 else np.nan,
            'ks': float(ks.statistic), 'p': float(ks.pvalue),
            'params': params,
        })

    if not rows:
        raise ValueError('全部候选分布都拟合失败：%s' % '；'.join(skipped))

    table = pd.DataFrame(rows)
    if criterion == 'ks':
        table = table.sort_values(['p', 'aic'], ascending=[False, True])
    else:
        table = table.sort_values([criterion], ascending=True)
    table = table.reset_index(drop=True)
    table.attrs['chosen'] = str(table.loc[0, 'dist'])
    table.attrs['criterion'] = criterion
    table.attrs['n'] = n
    table.attrs['note'] = '；'.join(skipped) if skipped else ''
    if n < 20:
        table.attrs['note'] = (table.attrs['note'] + '；' if table.attrs['note'] else '') + \
            '样本仅 %d 条，拟合优度只作参考' % n
    return table


