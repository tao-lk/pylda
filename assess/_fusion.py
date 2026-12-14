# -*- coding: utf-8 -*-
"""指标融合的前提诊断、归一化敏感性与基线对比。

权重扰动只能回答排序对权重是否敏感，不能回答加权相加是否成立。融合
成立至少还要过四关：指标同向、量纲可比、指标不冗余、融合后仍有区分度，
以及换一种融合方式结论是否还一样。本模块把这四件事拆成独立函数，各自
出结论，不互相代言。

本库的综合得分口径是优先级，R、P、F 三者都是越大越该先处理。若要用它
做绩效评价，须用 invert 把成本型指标翻过来，否则方向是反的。
"""

import warnings

import numpy as np
import pandas as pd

from .._draw import matrix_text_color

_NORMALIZERS = ('minmax', 'zscore', 'rank', 'max', 'sum', 'vector', 'log', 'none')


def _plt():
    from ._plot import _plt as base

    return base()


def _take(rf, indicators, min_docs, invert):
    """取出参与计算的指标矩阵，按 invert 反向后返回表与矩阵。"""
    if not isinstance(rf, pd.DataFrame):
        raise TypeError('需要 rf_table 的输出，收到 %r' % type(rf).__name__)
    missing = [c for c in indicators if c not in rf.columns]
    if missing:
        raise ValueError('rf 表缺少列 %s' % missing)

    table = rf
    if min_docs is not None:
        table = table[table['n'] >= min_docs]
    elif 'include' in table.columns:
        table = table[table['include']]
    table = table.copy()
    if table.empty:
        raise ValueError('没有满足条件的主题')

    mat = table[list(indicators)].to_numpy(dtype=float)
    for j, name in enumerate(indicators):
        if name in set(invert or ()):
            mat[:, j] = -mat[:, j]
    return table, mat


def _normalize(values, method, eps=1e-12):
    v = np.asarray(values, dtype=float)
    if method == 'minmax':
        lo, hi = np.nanmin(v), np.nanmax(v)
        if hi - lo <= eps:
            warnings.warn('指标在全部主题上取值相同，归一后统一记为 0.5', RuntimeWarning,
                          stacklevel=3)
            return np.full_like(v, 0.5)
        return (v - lo) / (hi - lo)
    if method == 'zscore':
        sd = np.nanstd(v, ddof=1) if len(v) > 1 else 0.0
        if sd <= eps:
            return np.zeros_like(v)
        return (v - np.nanmean(v)) / sd
    if method == 'rank':
        if len(v) < 2:
            return np.full_like(v, 0.5)
        order = np.argsort(np.argsort(v, kind='mergesort'), kind='mergesort')
        return order / float(len(v) - 1)
    if method == 'max':
        hi = np.nanmax(np.abs(v))
        return v / hi if hi > eps else np.zeros_like(v)
    if method == 'sum':
        s = np.nansum(v)
        return v / s if abs(s) > eps else np.zeros_like(v)
    if method == 'vector':
        nrm = float(np.sqrt(np.nansum(v ** 2)))
        return v / nrm if nrm > eps else np.zeros_like(v)
    if method == 'log':
        # 先平移到非负再取对数，负值来自 invert 后的绩效口径
        shifted = v - np.nanmin(v)
        hi = float(np.nanmax(shifted))
        return np.log1p(shifted) / np.log1p(hi) if hi > eps else np.zeros_like(v)
    if method == 'none':
        return v.astype(float)
    raise ValueError('归一化只接受 %s，收到 %r' % ('、'.join(_NORMALIZERS), method))


def _rank_of(score):
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind='mergesort')
    rank = np.empty(len(score), dtype=int)
    rank[order] = np.arange(1, len(score) + 1)
    return rank, order


def _standardize(mat):
    """按列 z 标准化，零方差列按标准差 1 处理，避免除零。"""
    m = np.asarray(mat, dtype=float)
    mu = m.mean(axis=0)
    sd = m.std(axis=0, ddof=1)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (m - mu) / sd


def _vif(mat):
    """用最小二乘算每个指标的方差膨胀因子，三列以内足够。"""
    n, k = mat.shape
    if k < 2 or n < 3:
        return np.full(k, np.nan)
    out = np.full(k, np.nan)
    for j in range(k):
        others = np.delete(mat, j, axis=1)
        design = np.column_stack([np.ones(n), others])
        coef, *_ = np.linalg.lstsq(design, mat[:, j], rcond=None)
        pred = design @ coef
        ss_res = float(np.sum((mat[:, j] - pred) ** 2))
        ss_tot = float(np.sum((mat[:, j] - mat[:, j].mean()) ** 2))
        if ss_tot <= 1e-12:
            out[j] = np.inf
            continue
        r2 = 1.0 - ss_res / ss_tot
        r2 = min(max(r2, 0.0), 1.0 - 1e-9)
        out[j] = 1.0 / (1.0 - r2)
    return out


def indicator_diagnostics(rf, indicators=('R', 'P', 'F'), weights=None,
                          min_docs=None, invert=(), corr_warn=0.9,
                          vif_warn=10.0, cv_warn=0.1):
    """指标相关性、冗余与区分度诊断。

    这一组回答加权相加能否成立的前置条件：指标是否高度冗余、权重会不会
    被相互抵消、融合后是否还有区分度。它不评价权重取值本身。

    Parameters
    ----------
    rf : pandas.DataFrame
        :func:`rf_table` 的输出。
    indicators : tuple of str
        参与融合的列名。
    weights : tuple, optional
        给了就一并给出该权重下的得分区分度，不给则跳过得分部分。
    min_docs, invert
        与 :func:`weighted_score` 同义，``invert`` 列出要改判为绩效口径的列。
    corr_warn, vif_warn, cv_warn : float
        告警阈值。相关绝对值、VIF、变异系数分别超过或低于它们时写入 notes。

    Returns
    -------
    dict
        corr_pearson、corr_spearman、vif、condition_number、dispersion、
        score_dispersion、notes。
    """
    table, mat = _take(rf, indicators, min_docs, invert)
    names = list(indicators)
    frame = pd.DataFrame(mat, columns=names, index=table.index)
    corr_p = frame.corr(method='pearson')
    corr_s = frame.corr(method='spearman')

    disp = pd.DataFrame({
        'mean': frame.mean(), 'std': frame.std(ddof=1), 'min': frame.min(),
        'max': frame.max(), 'range': frame.max() - frame.min(),
    })
    disp['cv'] = np.where(disp['mean'].abs() > 1e-12, disp['std'] / disp['mean'].abs(), np.nan)
    disp['unique_share'] = [frame[c].nunique(dropna=True) / float(len(frame)) for c in names]

    out = {
        'corr_pearson': corr_p,
        'corr_spearman': corr_s,
        'vif': pd.Series(_vif(mat), index=names),
        # 直接对原始矩阵求条件数会被量纲主导，R 的量级比 F 大两个数量级，
        # 得出的天文数字没有解释意义。按列标准化后再求，衡量的是共线程度
        'condition_number': float(np.linalg.cond(_standardize(mat))),
        'dispersion': disp,
        'table': table,
        'notes': [],
    }

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = float(corr_p.loc[a, b])
            if np.isfinite(r) and abs(r) >= corr_warn:
                out['notes'].append('%s 与 %s 相关 %.2f，权重可能相互抵消' % (a, b, r))
    for c in names:
        v = out['vif'][c]
        if np.isfinite(v) and v >= vif_warn:
            out['notes'].append('%s 的 VIF 为 %.1f，与其他指标高度共线' % (c, v))
        cv = disp.loc[c, 'cv']
        if np.isfinite(cv) and abs(cv) < cv_warn:
            out['notes'].append('%s 的变异系数 %.3f，区分度偏低' % (c, cv))

    if weights is not None:
        w = np.asarray(weights, dtype=float).ravel()
        if len(w) != len(names):
            raise ValueError('权重数量与指标数量不一致')
        norm = np.column_stack([_normalize(mat[:, j], 'minmax') for j in range(len(names))])
        score = norm @ w
        out['score_dispersion'] = {
            'std': float(np.std(score, ddof=1)) if len(score) > 1 else 0.0,
            'range': float(np.ptp(score)),
            'cv': float(np.std(score, ddof=1) / abs(np.mean(score)))
            if len(score) > 1 and abs(np.mean(score)) > 1e-12 else np.nan,
            'top_gap': float(np.sort(score)[-1] - np.sort(score)[-2]) if len(score) > 1 else np.nan,
        }
        if np.isfinite(out['score_dispersion']['cv']) and out['score_dispersion']['cv'] < cv_warn:
            out['notes'].append('融合得分的变异系数 %.3f，主题被压成近乎同分' % out['score_dispersion']['cv'])
    return out


def normalization_sensitivity(rf, weights=(0.5, 0.3, 0.2),
                              methods=('minmax', 'zscore', 'rank', 'vector', 'log'),
                              indicators=('R', 'P', 'F'), invert=(), min_docs=None):
    """换一种无量纲化方法，排序是否还一样。

    同一批权重下逐法重算，两两比 Kendall 秩相关，并给出相对第一法的最大
    位移。minmax、max、sum、zscore 都是逐指标的仿射变换，同一方法用于
    全部指标时排序完全不变，这是数学结论而不是稳健性的证据；真正会动排序
    的是 rank、vector、log 这类非线性缩放，它们改变指标间距。相关性低说明
    结论取决于归一方式，报告必须写明用的是哪一种。
    """
    from scipy.stats import kendalltau

    methods = list(methods)
    for m in methods:
        if m not in _NORMALIZERS:
            raise ValueError('归一化只接受 %s，收到 %r' % ('、'.join(_NORMALIZERS), m))
    table, mat = _take(rf, indicators, min_docs, invert)
    w = np.asarray(weights, dtype=float).ravel()
    if len(w) != mat.shape[1]:
        raise ValueError('权重数量与指标数量不一致')

    scores, ranks = {}, {}
    themes = table['name'].tolist()
    for m in methods:
        norm = np.column_stack([_normalize(mat[:, j], m) for j in range(mat.shape[1])])
        s = norm @ w
        scores[m] = s
        ranks[m] = _rank_of(s)[0]

    rank_df = pd.DataFrame(ranks, index=themes)
    score_df = pd.DataFrame(scores, index=themes)
    tau = pd.DataFrame(np.eye(len(methods)), index=methods, columns=methods)
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            t = kendalltau(rank_df[a], rank_df[b]).correlation
            tau.loc[a, b] = tau.loc[b, a] = float(t) if np.isfinite(t) else np.nan

    ref = methods[0]
    shift = (rank_df.sub(rank_df[ref], axis=0)).abs()
    return {
        'ranks': rank_df, 'scores': score_df, 'kendall': tau,
        'max_shift': shift.max(axis=0),
        'reference': ref,
    }


def entropy_weights(matrix, eps=1e-12):
    """熵权法。输入须非负，先 minmax 到 0 到 1 再平移 eps。

    熵权只看各指标自身的离散程度，不看指标之间关系，冗余指标会被重复
    计权，因此它只适合与相关系数矩阵一起读。
    """
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2:
        raise ValueError('需要二维矩阵')
    if np.any(m < 0):
        raise ValueError('熵权要求非负，请先归一化')
    n = m.shape[0]
    p = m + eps
    p = p / p.sum(axis=0, keepdims=True)
    e = -(p * np.log(p)).sum(axis=0) / np.log(n) if n > 1 else np.zeros(m.shape[1])
    d = np.clip(1.0 - e, 0.0, None)
    if d.sum() <= eps:
        return np.full(m.shape[1], 1.0 / m.shape[1])
    return d / d.sum()


def critic_weights(matrix):
    """CRITIC 法。权重正比于对比强度乘冲突性。

    对比强度取标准差，冲突性取与其他指标相关系数补数之和。与熵权相比
    它考虑冗余，因此两个强相关指标不会各拿一份完整权重。
    """
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2:
        raise ValueError('需要二维矩阵')
    if m.shape[1] == 1:
        return np.array([1.0])
    sd = np.std(m, axis=0, ddof=1) if m.shape[0] > 1 else np.ones(m.shape[1])
    corr = np.corrcoef(m, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    conflict = (1.0 - corr).sum(axis=0)
    info = np.clip(sd, 0.0, None) * np.clip(conflict, 0.0, None)
    if info.sum() <= 1e-12:
        return np.full(m.shape[1], 1.0 / m.shape[1])
    return info / info.sum()


def _topsis(norm, weights):
    v = norm * weights
    best = v.max(axis=0)
    worst = v.min(axis=0)
    d_best = np.sqrt(((v - best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((v - worst) ** 2).sum(axis=1))
    denom = d_best + d_worst
    return np.where(denom > 1e-12, d_worst / denom, 0.5)


def fusion_baseline(rf, weights=(0.5, 0.3, 0.2),
                    methods=('weighted', 'equal', 'topsis', 'geomean',
                             'entropy', 'critic', 'single'),
                    indicators=('R', 'P', 'F'), invert=(), min_docs=None,
                    eps=1e-6):
    """与等权、TOPSIS、几何平均等基线对比。

    各法共用同一份方向处理与同一批主题，只换融合方式。输出两两 Kendall
    相关与排名表，相关性高说明结论不依赖某一种融合，低则说明融合方式的
    选择本身就是结论的一部分，必须写进方法。

    Parameters
    ----------
    weights : tuple
        加权法的权重，同时作为熵权与 CRITIC 以外的对照。
    methods : tuple of str
        可取 weighted、equal、topsis、geomean、entropy、critic、single。
        给 single 时每个指标各出一列单指标排名。

    Returns
    -------
    dict
        ranks、scores、kendall、weights_used、table。
    """
    from scipy.stats import kendalltau

    table, mat = _take(rf, indicators, min_docs, invert)
    names = list(indicators)
    themes = table['name'].tolist()
    w = np.asarray(weights, dtype=float).ravel()
    if len(w) != len(names):
        raise ValueError('权重数量与指标数量不一致')

    norm = np.column_stack([_normalize(mat[:, j], 'minmax') for j in range(len(names))])
    known = ('weighted', 'equal', 'topsis', 'geomean', 'entropy', 'critic', 'single')
    bad = [m for m in methods if m not in known]
    if bad:
        raise ValueError('未知的融合方式 %s，可选 %s' % (bad, '、'.join(known)))

    scores, weights_used = {}, {'weighted': tuple(float(x) for x in w)}
    if 'weighted' in methods:
        scores['weighted'] = norm @ w
    if 'equal' in methods:
        eq = np.full(len(names), 1.0 / len(names))
        weights_used['equal'] = tuple(float(x) for x in eq)
        scores['equal'] = norm @ eq
    if 'topsis' in methods:
        scores['topsis'] = _topsis(norm, w)
    if 'geomean' in methods:
        scores['geomean'] = np.exp(np.log(norm + eps) @ w)
    if 'entropy' in methods:
        we = entropy_weights(norm)
        weights_used['entropy'] = tuple(float(x) for x in we)
        scores['entropy'] = norm @ we
    if 'critic' in methods:
        wc = critic_weights(norm)
        weights_used['critic'] = tuple(float(x) for x in wc)
        scores['critic'] = norm @ wc
    if 'single' in methods:
        for j, c in enumerate(names):
            scores['single_' + c] = norm[:, j]

    score_df = pd.DataFrame(scores, index=themes)
    rank_df = score_df.apply(lambda col: pd.Series(_rank_of(col.to_numpy())[0],
                                                   index=themes), axis=0)

    cols = list(rank_df.columns)
    tau = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            t = kendalltau(rank_df[a], rank_df[b]).correlation
            tau.loc[a, b] = tau.loc[b, a] = float(t) if np.isfinite(t) else np.nan

    return {
        'ranks': rank_df, 'scores': score_df, 'kendall': tau,
        'weights_used': weights_used, 'table': table,
    }


def _sizes(fontsize=None):
    base = 10.0 if fontsize is None else float(fontsize)
    return {
        'title': base + 1.0, 'axis': base, 'tick': base - 1.5,
        'annot': base - 2.5, 'legend': base - 1.5, 'cbar': base - 2.0,
    }


def plot_fusion(result, figsize=(11.4, 4.6), cmap='YlGnBu', annotate=True,
                lang=None, style=None, fontsize=None, dpi=None, labels=True):
    """左panel 画各方法的主题排名，右panel 画两两 Kendall 矩阵。

    排名色阶越深名次越靠后，浅色才是排在前面的主题。右panel 只看上三角
    之外的对称格，从 1 到 0.5 一路变浅，低于 0.6 说明换一种融合方式结论
    就会变。

    Parameters
    ----------
    cmap : str, optional
        左panel 色阶。缺省取当前主题的双向色阶。
    lang : {'zh', 'en'}, optional
        出图语言，缺省取全局主题。
    style, fontsize, dpi
        与 :func:`pylda.set_theme` 同义，此处只覆盖本次调用。
    labels : bool
        是否画坐标轴标签，只想要纯色块拼图时关掉。
    """
    from .. import _style

    plt = _plt()
    _style.ensure_minus(lang)
    conf = _style.colors(style)
    sz = _sizes(fontsize)
    base = _style.cfg(lang=lang, fontsize=sz['tick'])
    fp = lambda s, w='normal': _style.font(s, w, lang=lang)  # noqa: E731

    ranks = result['ranks']
    tau = result['kendall']
    cmap = cmap or conf['div']

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=figsize,
                                     gridspec_kw={'width_ratios': [1.05, 1.0]})
    image = ax_l.imshow(ranks.to_numpy(), cmap=cmap, aspect='auto', vmin=1,
                        vmax=float(ranks.to_numpy().max()))
    ax_l.set_xticks(np.arange(ranks.shape[1]))
    ax_l.set_xticklabels(ranks.columns, rotation=35, ha='right',
                         fontproperties=fp(sz['tick']))
    ax_l.set_yticks(np.arange(ranks.shape[0]))
    if labels:
        ax_l.set_yticklabels(ranks.index, fontproperties=fp(sz['tick']))
    else:
        ax_l.set_yticklabels([])
    ax_l.set_title(_style.t('fusion.rank', lang), fontproperties=fp(sz['title'], 'bold'),
                   pad=8, color=conf['ink'])
    if annotate:
        cm = plt.get_cmap(cmap)
        vmax_r = float(ranks.to_numpy().max())
        for i in range(ranks.shape[0]):
            for j in range(ranks.shape[1]):
                v = int(ranks.iat[i, j])
                # 名次用的是反向色阶，深色是名次靠后。字色按格子实际底色算，
                # 不能按数值大小猜，否则浅黄格子上会出现看不见的白字
                ax_l.text(j, i, str(v), ha='center', va='center',
                          fontproperties=fp(sz['annot']),
                          color=matrix_text_color(cm, v, 1, vmax_r))
    cb1 = fig.colorbar(image, ax=ax_l, fraction=0.035, pad=0.02, shrink=0.88,
                       anchor=(0.0, 0.0))
    cb1.ax.set_title(_style.t('fusion.rank_cb', lang), fontproperties=fp(sz['cbar']),
                     color=conf['muted'], pad=16, loc='left')
    cb1.ax.tick_params(labelsize=sz['cbar'], colors=conf['muted'])
    _style.decorate(ax_l, conf, grid=False)

    lo = min(0.0, float(np.nanmin(tau.to_numpy())))
    im2 = ax_r.imshow(tau.to_numpy(), cmap='magma', aspect='auto',
                      vmin=lo, vmax=1.0)
    ax_r.set_xticks(np.arange(tau.shape[1]))
    ax_r.set_xticklabels(tau.columns, rotation=35, ha='right',
                         fontproperties=fp(sz['tick']))
    ax_r.set_yticks(np.arange(tau.shape[0]))
    if labels:
        ax_r.set_yticklabels(tau.index, fontproperties=fp(sz['tick']))
    else:
        ax_r.set_yticklabels([])
    ax_r.set_title(_style.t('fusion.tau', lang), fontproperties=fp(sz['title'], 'bold'),
                   pad=8, color=conf['ink'])
    if annotate:
        cm2 = plt.get_cmap('magma')
        for i in range(tau.shape[0]):
            for j in range(tau.shape[1]):
                v = float(tau.iat[i, j])
                ax_r.text(j, i, '%.2f' % v, ha='center', va='center',
                          fontproperties=fp(sz['annot']),
                          color=matrix_text_color(cm2, v, lo, 1.0))
    cb2 = fig.colorbar(im2, ax=ax_r, fraction=0.035, pad=0.02, shrink=0.88,
                       anchor=(0.0, 0.0))
    cb2.ax.set_title(_style.t('fusion.tau_cb', lang), fontproperties=fp(sz['cbar']),
                     color=conf['muted'], pad=16, loc='left')
    cb2.ax.tick_params(labelsize=sz['cbar'], colors=conf['muted'])
    _style.decorate(ax_r, conf, grid=False)

    fig.tight_layout()
    if dpi:
        fig.set_dpi(dpi)
    return fig, (ax_l, ax_r)


def plot_perturb(result, figsize=(11.4, 4.4), bins=16, sort_by='base',
                 lang=None, style=None, fontsize=None, dpi=None, labels=True):
    """左panel 画各主题得分的扰动区间，右panel 画样本秩相关分布。

    区间取 5 到 95 分位，两端须与中位数一起读：区间宽说明这个主题的名次
    换权重就会松动，区间窄也不代表融合方式合理，只说明它对权重不敏感。

    Parameters
    ----------
    sort_by : {'base', 'name'}
        主题按基准得分升序或按名称排列。
    lang, style, fontsize, dpi
        出图语言与样式覆盖。
    labels : bool
        是否画主题名。
    """
    from .. import _style

    plt = _plt()
    _style.ensure_minus(lang)
    conf = _style.colors(style)
    sz = _sizes(fontsize)
    _style.cfg(lang=lang)
    fp = lambda s, w='normal': _style.font(s, w, lang=lang)  # noqa: E731

    band = result['score_band']
    if sort_by == 'base':
        band = band.sort_values('base', ascending=True)
    else:
        band = band.sort_index()
    kendall = result['kendall'].dropna()

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=figsize,
                                     gridspec_kw={'width_ratios': [1.15, 1.0]})
    y = np.arange(len(band))
    ax_l.hlines(y, band['p5'], band['p95'], color=conf['categorical'][3], linewidth=5,
                alpha=0.45, label=_style.t('fusion.band_cb', lang))
    ax_l.hlines(y, band['min'], band['max'], color=conf['categorical'][3], linewidth=1.0,
                alpha=0.5)
    ax_l.plot(band['base'], y, 'o', color=conf['categorical'][2], markersize=5,
              label=_style.t('fusion.base', lang))
    ax_l.set_yticks(y)
    if labels:
        ax_l.set_yticklabels(band.index, fontproperties=fp(sz['tick']))
    else:
        ax_l.set_yticklabels([])
    ax_l.set_xlabel(_style.t('assess.composite', lang), fontproperties=fp(sz['axis']),
                    color=conf['muted'])
    ax_l.set_title(_style.t('fusion.band', lang), fontproperties=fp(sz['title'], 'bold'),
                   pad=8, color=conf['ink'])
    _style.decorate(ax_l, conf, grid=True)
    ax_l.legend(prop=fp(sz['legend']), frameon=False, loc='lower right',
                handlelength=1.2, handletextpad=0.5)
    # 右侧偏移标签画在区间末端外侧，坐标轴按数据自动取界时最右那个标签
    # 会被裁掉，这里按跨度留出一成空白专门给它
    lo_x = float(min(band['min'].min(), band['base'].min()))
    hi_x = float(max(band['max'].max(), band['base'].max()))
    span = hi_x - lo_x if hi_x > lo_x else 1.0
    ax_l.set_xlim(lo_x - 0.02 * span, hi_x + 0.12 * span)
    if len(band) <= 12:
        for yi, (_, r) in zip(y, band.iterrows()):
            ax_l.annotate('%+.2f' % r['shift'], (r['max'], yi), xytext=(3, 0),
                          textcoords='offset points', fontproperties=fp(sz['annot']),
                          va='center', color=conf['muted'])

    ax_r.hist(kendall.to_numpy(), bins=bins, color=conf['categorical'][0], alpha=0.55,
              edgecolor='white', linewidth=0.6)
    mean = float(kendall.mean()) if len(kendall) else np.nan
    if np.isfinite(mean):
        ax_r.axvline(mean, color=conf['categorical'][2], linestyle='--', linewidth=1.2,
                     label='%s %.3f' % (_style.t('fusion.mean', lang), mean))
        p5 = float(np.percentile(kendall, 5))
        ax_r.axvline(p5, color=conf['categorical'][1], linestyle=':',
                     linewidth=1.2,
                     label='%s %.3f' % (_style.t('fusion.p5', lang), p5))
    ax_r.set_xlabel(_style.t('fusion.tau_axis', lang), fontproperties=fp(sz['axis']),
                    color=conf['muted'])
    ax_r.set_ylabel(_style.t('fusion.samples', lang), fontproperties=fp(sz['axis']),
                    color=conf['muted'])
    ax_r.set_title(_style.t('fusion.dist', lang), fontproperties=fp(sz['title'], 'bold'),
                   pad=8, color=conf['ink'])
    _style.decorate(ax_r, conf, grid=True)
    ax_r.legend(prop=fp(sz['legend']), frameon=False, loc='upper left',
                handlelength=1.2, handletextpad=0.5)

    fig.tight_layout()
    if dpi:
        fig.set_dpi(dpi)
    return fig, (ax_l, ax_r)



