# -*- coding: utf-8 -*-
"""三维指标、加权排序与权重稳健性。

三个指标的分工：

- F 关注广度，主题文档数占总文档数，代理重要性。
- P 负面普遍程度，主题内负面文档占比，代理绩效损失。
- R 正负失衡，负面数比正面数，刻画尖锐但可能小众的风险。

R 是本项目组合出来的指标，理论依据是负面偏差与服务失败研究，不是
某个现成量表。权重顺序 w1 大于 w2 大于 w3 是理论主张，靠扰动检验
说明结论是否依赖具体数值，而不是靠权重本身取信。
"""

import warnings

import numpy as np
import pandas as pd

from ._cross import sentiment_cross


def rf_table(doc_topic, labels, topic_names=None, positive=1, negative=-1,
             neutral=0, weight='hard', min_docs=1, eps=1e-9):
    """算出每个主题的 R、P、F 三项指标。

    Parameters
    ----------
    doc_topic, labels, topic_names, positive, negative, neutral, weight
        与 :func:`sentiment_cross` 同义。
    min_docs : int, default 1
        参与排序所需的最小文档数。低于该值的主题保留在表里，
        ``include`` 列为 False，排序时排除。
    eps : float
        R 的分母保护，正面数为零时避免除零。

    Returns
    -------
    pandas.DataFrame
        列含 topic、name、n、pos、neg、R、P、F、include。
    """
    cross = sentiment_cross(doc_topic, labels, topic_names=topic_names,
                            positive=positive, negative=negative,
                            neutral=neutral, weight=weight)
    table = cross[['topic', 'name', 'n', 'pos', 'neg']].copy()
    total = float(table['n'].sum())
    table['R'] = table['neg'] / (table['pos'] + eps)
    table['P'] = np.where(table['n'] > 0, table['neg'] / table['n'], np.nan)
    table['F'] = table['n'] / total if total > 0 else np.nan
    table['include'] = table['n'] >= min_docs
    table.attrs['eps'] = float(eps)
    table.attrs['min_docs'] = int(min_docs)
    return table


def _check_weights(weights, constraint):
    w = np.asarray(weights, dtype=float).ravel()
    if len(w) != 3:
        raise ValueError('权重需要三个，收到 %d 个' % len(w))
    if np.any(w < 0):
        raise ValueError('权重不能为负')
    if abs(float(w.sum()) - 1.0) > 1e-6:
        raise ValueError('权重之和必须为 1，当前 %.6f' % float(w.sum()))
    if constraint in (None, ''):
        return w
    if constraint.replace(' ', '') not in ('w1>w2>w3',):
        raise ValueError("constraint 只支持 'w1>w2>w3' 或 None，收到 %r" % (constraint,))
    if not (w[0] > w[1] > w[2]):
        raise ValueError('权重不满足 w1 > w2 > w3：%s' % np.round(w, 4).tolist())
    return w


def _minmax(values):
    v = np.asarray(values, dtype=float)
    lo, hi = np.nanmin(v), np.nanmax(v)
    if not np.isfinite(lo) or not np.isfinite(hi):
        return np.full_like(v, np.nan)
    if hi <= lo:
        warnings.warn('某一指标在全部主题上取值相同，归一后统一记为 0.5', RuntimeWarning,
                      stacklevel=3)
        return np.full_like(v, 0.5)
    return (v - lo) / (hi - lo)


def weighted_score(rf, weights=(0.5, 0.3, 0.2), normalize='minmax',
                   constraint='w1>w2>w3', min_docs=None):
    """按 R、P、F 加权得到综合得分与排名。

    归一化只在参与排序的主题之间做，加进来的主题变了，分数就不可与
    旧结果直接比较，这是 min-max 的固有性质。
    """
    if not isinstance(rf, pd.DataFrame):
        raise TypeError('需要 rf_table 的输出，收到 %r' % type(rf).__name__)
    w = _check_weights(weights, constraint)

    table = rf.copy()
    if min_docs is not None:
        table = table[table['n'] >= min_docs].copy()
    elif 'include' in table.columns:
        table = table[table['include']].copy()
    if table.empty:
        raise ValueError('没有满足条件的主题')

    if normalize == 'minmax':
        norm = {c: _minmax(table[c].to_numpy()) for c in ('R', 'P', 'F')}
    elif normalize in (None, 'none'):
        norm = {c: table[c].to_numpy(dtype=float) for c in ('R', 'P', 'F')}
    else:
        raise ValueError("normalize 只接受 'minmax' 或 'none'，收到 %r" % (normalize,))

    for c in ('R', 'P', 'F'):
        table[c + '_norm'] = norm[c]
    table['score'] = (w[0] * table['R_norm'] + w[1] * table['P_norm']
                      + w[2] * table['F_norm'])
    table = table.sort_values(['score', 'n'], ascending=False).reset_index(drop=True)
    table['rank'] = np.arange(1, len(table) + 1)
    table.attrs['weights'] = tuple(float(x) for x in w)
    table.attrs['normalize'] = normalize
    return table


def _weight_grid(constraint='w1>w2>w3', step=0.02):
    grid = []
    steps = np.round(np.arange(step, 1.0, step), 4)
    for w1 in steps:
        for w2 in steps:
            w3 = round(1.0 - w1 - w2, 4)
            if w3 < step:
                continue
            w = (float(w1), float(w2), float(w3))
            if constraint and not (w[0] > w[1] > w[2]):
                continue
            grid.append(w)
    # 去重并保持字典序，保证同一输入得到同一组权重
    return sorted(set(grid))


def _sample_weights(base, scheme, n, spread, seed, constraint):
    """按方案生成权重样本，每行非负且和为 1。

    网格与区间扰动沿用权重顺序约束。留一指标时约束本就失效，只查非负，
    否则三种留一里有两种会被顺序约束整批滤掉。
    """
    base = np.asarray(base, dtype=float).ravel()
    rng = np.random.default_rng(seed)
    out = []

    def strict(w):
        if np.any(w < 0):
            return False
        if constraint in (None, ''):
            return True
        return w[0] > w[1] > w[2]

    if scheme in ('grid', 'all'):
        grid = _weight_grid(constraint)
        if not grid:
            raise ValueError('约束下没有可行权重')
        if n >= len(grid):
            out.extend(grid)
        else:
            idx = np.round(np.linspace(0, len(grid) - 1, n)).astype(int)
            out.extend(grid[i] for i in idx)
    if scheme in ('dirichlet', 'all'):
        # 集中度取 40，均值落在基准权重附近，样本又不会全挤在一点
        draws = rng.dirichlet(np.maximum(base, 1e-3) * 40.0, size=n)
        out.extend(tuple(float(x) for x in d) for d in draws if strict(d))
    if scheme in ('interval', 'all'):
        lo = base * (1.0 - spread)
        hi = base * (1.0 + spread)
        draws = rng.uniform(lo, hi, size=(n, len(base)))
        for d in draws:
            total = float(d.sum())
            if total <= 0:
                continue
            w = d / total
            if strict(w):
                out.append(tuple(float(x) for x in w))
    if scheme in ('loo', 'all'):
        for j in range(len(base)):
            rest = np.delete(base, j)
            share = rest / rest.sum() if rest.sum() > 0 else np.full(len(rest), 1.0 / len(rest))
            w = np.zeros(len(base))
            for i, s in zip([k for k in range(len(base)) if k != j], share):
                w[i] = s
            if np.all(w >= 0):
                out.append(tuple(float(x) for x in w))
    if not out:
        out = [tuple(float(x) for x in base)]
    return out


def _pair_reversal(base_rank, rank):
    """两两比较中排序翻转的配对比例。"""
    n = len(rank)
    if n < 2:
        return 0.0
    a = np.asarray(base_rank)[:, None] < np.asarray(base_rank)[None, :]
    b = np.asarray(rank)[:, None] < np.asarray(rank)[None, :]
    tri = np.triu(np.ones((n, n), dtype=bool), 1)
    return float(np.sum((a != b) & tri) / float(np.sum(tri)))


def weight_perturb(rf, n=23, weights=(0.5, 0.3, 0.2), topk=4,
                   constraint='w1>w2>w3', normalize='minmax', min_docs=None,
                   scheme='grid', spread=0.2, seed=0):
    """权重扰动下的排名稳定性。

    这是稳健性检验，不是融合方法合理性的证明。它回答的是「换个说得通的
    权重，结论会不会翻」，不回答「该不该加权相加」。后者要看指标相关性、
    无量纲化方式与融合基线，见 :func:`indicator_diagnostics`、
    :func:`normalization_sensitivity` 与 :func:`fusion_baseline`。

    Parameters
    ----------
    n : int
        样本数。``scheme='grid'`` 时是等距抽取的组合数，其余方案是采样数。
    scheme : {'grid', 'dirichlet', 'interval', 'loo', 'all'}
        grid 在顺序约束下的权重网格上等距取点；dirichlet 以基准权重为均值
        做 Dirichlet 采样；interval 在基准权重上下 ``spread`` 的区间内均匀
        采样后归一；loo 逐个删掉指标并把权重按份额分给其余指标；all 合并
        前四种。
    spread : float
        interval 方案的相对扰动幅度，0.2 表示上下各两成。
    seed : int
        采样种子，固定后同一输入必得同一批样本。

    Returns
    -------
    dict
        base 基准表，base_rank 基准排名，weights 权重表，ranks 各样本排名，
        spearman 与 kendall 逐样本秩相关，topk_freq 进前 topk 的比例，
        topk_overlap 与基准前 topk 的重合率，reversal 两两翻转比例，
        score_band 各主题得分区间，dispersion 各样本区分度，
        report 汇总统计，summary 逐样本汇总表。
    """
    from scipy.stats import kendalltau, spearmanr

    base = weighted_score(rf, weights=weights, normalize=normalize,
                          constraint=constraint, min_docs=min_docs)
    themes = base['name'].tolist()
    base_rank = pd.Series(base['rank'].to_numpy(), index=themes)
    norm_matrix = base[['R_norm', 'P_norm', 'F_norm']].to_numpy(dtype=float)

    base_w = tuple(float(x) for x in np.asarray(weights, dtype=float).ravel())
    picked = _sample_weights(base_w, scheme, n, spread, seed, constraint)
    if base_w not in picked:
        picked = [base_w] + picked

    weight_rows, rank_cols, spearman, kendall, reversal = [], {}, [], [], []
    scores = []
    for i, w in enumerate(picked):
        wv = np.asarray(w, dtype=float)
        score = norm_matrix @ wv
        scores.append(score)
        order = np.argsort(-score, kind='mergesort')
        ranks = np.empty(len(score), dtype=int)
        ranks[order] = np.arange(1, len(score) + 1)
        col = 'w%d' % (i + 1)
        rank_cols[col] = ranks
        weight_rows.append({'combo': col, 'w1': wv[0], 'w2': wv[1], 'w3': wv[2]})

        rho = spearmanr(base_rank.to_numpy(), ranks).correlation
        tau = kendalltau(base_rank.to_numpy(), ranks).correlation
        spearman.append({'combo': col, 'spearman': float(rho) if np.isfinite(rho) else np.nan})
        kendall.append({'combo': col, 'kendall': float(tau) if np.isfinite(tau) else np.nan})
        reversal.append({'combo': col, 'reversal': _pair_reversal(base_rank.to_numpy(), ranks)})

    ranks_df = pd.DataFrame(rank_cols, index=themes)
    weights_df = pd.DataFrame(weight_rows).set_index('combo')
    spearman_s = pd.DataFrame(spearman).set_index('combo')['spearman']
    kendall_s = pd.DataFrame(kendall).set_index('combo')['kendall']
    reversal_s = pd.DataFrame(reversal).set_index('combo')['reversal']

    base_top = set(base_rank[base_rank <= topk].index)
    denom = float(max(1, len(base_top)))
    topk_freq = (ranks_df <= topk).mean(axis=1)
    topk_overlap = pd.Series(
        [len(set(ranks_df[c][ranks_df[c] <= topk].index) & base_top) / denom
         for c in ranks_df.columns], index=ranks_df.columns)

    summary = weights_df.join(spearman_s).join(kendall_s).join(reversal_s)
    summary['topk_overlap'] = topk_overlap

    score_mat = np.column_stack(scores)
    band = pd.DataFrame({
        'min': np.min(score_mat, axis=1),
        'p5': np.percentile(score_mat, 5, axis=1),
        'mean': np.mean(score_mat, axis=1),
        'p95': np.percentile(score_mat, 95, axis=1),
        'max': np.max(score_mat, axis=1),
        'base': base['score'].to_numpy(),
    }, index=themes)
    band['shift'] = np.max(np.abs(score_mat - base['score'].to_numpy()[:, None]), axis=1)

    std_each = np.std(score_mat, axis=0, ddof=1) if len(themes) > 1 else np.zeros(score_mat.shape[1])
    base_std = float(np.std(base['score'].to_numpy(), ddof=1)) if len(themes) > 1 else 0.0
    dispersion = pd.DataFrame({'combo': ranks_df.columns, 'std': std_each,
                               'range': np.ptp(score_mat, axis=0)}).set_index('combo')
    dispersion['std_ratio'] = (dispersion['std'] / base_std) if base_std > 1e-12 else np.nan

    k_vals = kendall_s.to_numpy(dtype=float)
    k_vals = k_vals[np.isfinite(k_vals)]
    report = {
        'scheme': scheme, 'n_samples': int(ranks_df.shape[1]),
        'kendall_mean': float(np.mean(k_vals)) if k_vals.size else np.nan,
        'kendall_p05': float(np.percentile(k_vals, 5)) if k_vals.size else np.nan,
        'kendall_min': float(np.min(k_vals)) if k_vals.size else np.nan,
        'topk_mean': float(topk_overlap.mean()),
        'topk_min': float(topk_overlap.min()),
        'reversal_mean': float(reversal_s.mean()),
        'reversal_max': float(reversal_s.max()),
        'std_ratio_min': float(np.nanmin(dispersion['std_ratio'])) if dispersion['std_ratio'].notna().any() else np.nan,
        'base_std': base_std,
    }

    return {
        'base': base,
        'base_rank': base_rank,
        'weights': weights_df,
        'ranks': ranks_df,
        'spearman': spearman_s,
        'kendall': kendall_s,
        'topk_freq': topk_freq,
        'topk_overlap': topk_overlap,
        'reversal': reversal_s,
        'score_band': band,
        'dispersion': dispersion,
        'report': report,
        'summary': summary,
    }


def classify(score, q=(0.66, 0.33), labels=('高优先级', '观察', '优势维持')):
    """按分位数把主题分成三级。

    分位阈值不是管理标准，只是把相对位置说出来。真正决定先改哪个，
    还要结合 R 与 P 的绝对水平。
    """
    s = pd.Series(score) if not isinstance(score, pd.Series) else score
    if len(s) == 0:
        raise ValueError('输入为空')
    if len(q) != 2 or not (1 > q[0] > q[1] > 0):
        raise ValueError('分位阈值需要两个递减且落在 0 到 1 之间的数')
    if len(labels) != 3:
        raise ValueError('标签需要三个')

    hi = float(s.quantile(q[0]))
    lo = float(s.quantile(q[1]))
    out = pd.Series(np.where(s >= hi, labels[0],
                             np.where(s <= lo, labels[2], labels[1])), index=s.index)
    out.attrs.update({'q': tuple(q), 'cut_high': hi, 'cut_low': lo})
    return out
