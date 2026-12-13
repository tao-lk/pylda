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


def polarization(labels, positive=1, negative=-1, neutral=0):
    """极性分布的归一化熵，衡量意见是否两极分化。

    全样本同向或全中性时为 0，正负各占一半时为 1。中性标签只有在
    标签里真实出现时才计入分母，否则二分类样本永远到不了 1。
    """
    arr = np.asarray(labels).ravel()
    total = arr.size
    if total == 0:
        return np.nan
    counts = [int((arr == positive).sum()), int((arr == negative).sum())]
    has_neu = neutral is not None and bool((arr == neutral).any())
    if has_neu:
        counts.append(int((arr == neutral).sum()))
    p = np.array([c for c in counts if c > 0], dtype=float) / total
    if p.size <= 1:
        return 0.0
    # 分母用标签体系本身的类别数，不用实际出现的类别数，否则二分类
    # 样本缺一类时熵会被错误放大到 1
    n_cat = 3 if has_neu else 2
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


# 0 到 1 的连续分数天然有界，候选分布里只有 beta、截断正态、反正弦与
# 均匀分布满足定义域，正态仅作对照。用户指定其他分布时会照做，但越界
# 部分的概率密度为零，拟合结果要自己判断是否可接受。
_CANDIDATE_PRIOR = ('beta', 'truncnorm', 'arcsine', 'uniform', 'norm')

# scipy 的分布名是缩写，用户口头说的是全称，收下常见的几种写法再去查表
_ALIAS = {
    'normal': 'norm', 'gaussian': 'norm',
    'beta分布': 'beta', '正态': 'norm',
    'lognormal': 'lognorm', 'exponential': 'expon',
}


def _fit_one(name, s, stats, bounds):
    lo, hi = bounds
    if name == 'beta':
        params, k = stats.beta.fit(s, floc=lo, fscale=hi - lo), 2
    elif name == 'truncnorm':
        params, k = stats.truncnorm.fit(s, floc=lo, fscale=hi - lo), 2
    elif name == 'arcsine':
        params, k = stats.arcsine.fit(s, floc=lo, fscale=hi - lo), 0
    elif name == 'uniform':
        span = float(s.max() - s.min())
        params = stats.uniform.fit(s, floc=float(s.min()), fscale=span if span > 0 else 1.0)
        k = 2
    elif name == 'norm':
        params, k = stats.norm.fit(s), 2
    else:
        dist = getattr(stats, name, None)
        if dist is None or not hasattr(dist, 'fit'):
            raise ValueError('scipy.stats 里没有可拟合的分布 %r' % (name,))
        params = dist.fit(s)
        k = len(params)
    return tuple(float(x) for x in params), k


def _loglik(name, s, params, stats, eps=1e-6):
    dist = getattr(stats, name)
    x = np.clip(s, eps, 1.0 - eps)
    with np.errstate(divide='ignore', invalid='ignore'):
        lp = dist.logpdf(x, *params)
    lp = np.asarray(lp, dtype=float)
    if not np.all(np.isfinite(lp)):
        return np.nan
    return float(lp.sum())


def fit_sentiment_dist(score, candidates=None, criterion='aic', bounds=(0.0, 1.0)):
    """对 0 到 1 的连续分数拟合多个候选分布，按准则挑最优。

    Parameters
    ----------
    score : array_like
        情感分、满意度、概率一类有界连续值。
    candidates : sequence of str, optional
        scipy.stats 里的分布名。缺省在 beta、truncnorm、arcsine、uniform、
        norm 五个里挑，前四个在 0 到 1 上有定义，正态只作对照。
    criterion : {'aic', 'bic', 'ks'}
        aic 与 bic 取小，ks 取 KS 检验 p 值大者。样本量很大时 aic 与 bic
        都会偏向参数多的分布，此时用 ks 更稳。
    bounds : tuple
        分数的定义域，与 loc、scale 一起固定，避免 beta 把端点平移出界。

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

    names = [_ALIAS.get(str(n), str(n)) for n in (candidates or _CANDIDATE_PRIOR)]
    n = int(s.size)
    rows, skipped = [], []
    for name in names:
        try:
            params, k = _fit_one(name, s, stats, (lo, hi))
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            skipped.append('%s: %s' % (name, exc))
            continue
        ll = _loglik(name, s, params, stats)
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


