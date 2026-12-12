# -*- coding: utf-8 -*-
"""案例级聚合。

三套口径一起给：均值回答「这个案例在该构念上整体多强」，份额回答
「在该案例内部这个构念占多大比重」，覆盖率回答「多少篇文档真的谈
到了这一构念」。只看均值会被长文档与高频构念带偏，只看份额会丢掉
绝对强度。

full 与 valid 两套口径的差别只在是否纳入被判为背景或离群的文档。
两套都给，是为了让读者看到结论对文档筛选的敏感程度。
"""

import numpy as np
import pandas as pd


def _prepare(dim_prob, keys, dims):
    arr = np.asarray(dim_prob, dtype=float)
    if arr.ndim != 2:
        raise ValueError('dim_prob 必须是二维')
    if dims is None:
        dims = ['D%d' % (i + 1) for i in range(arr.shape[1])]
    if len(dims) != arr.shape[1]:
        raise ValueError('构念名数量 %d 与列数 %d 不一致' % (len(dims), arr.shape[1]))

    case = np.asarray(keys)
    if len(case) != len(arr):
        raise ValueError('案例标签长度 %d 与文档数 %d 不一致' % (len(case), len(arr)))
    if pd.isna(pd.Series(case)).any():
        raise ValueError('案例标签含缺失值')

    frame = pd.DataFrame(arr, columns=list(dims))
    frame['_case'] = case
    return frame, list(dims)


def _stats(frame, dims, threshold, suffix):
    grouped = frame.groupby('_case', sort=True)
    mean = grouped[dims].mean()
    row_sum = frame[dims].sum(axis=1)
    share_doc = frame[dims].div(row_sum.replace(0, np.nan), axis=0)
    share = share_doc.groupby(frame['_case']).mean()
    cov = (frame[dims] >= threshold).astype(float).groupby(frame['_case']).mean()

    out = pd.DataFrame(index=mean.index)
    for dim in dims:
        out['%s_mean%s' % (dim, suffix)] = mean[dim]
        out['%s_share%s' % (dim, suffix)] = share[dim]
        out['%s_cov%s' % (dim, suffix)] = cov[dim]
    out['n%s' % suffix] = grouped.size()
    return out


def case_scores(dim_prob, keys, valid=None, scope='both', threshold=0.5, dims=None):
    """把文档级构念得分聚合到案例。

    Parameters
    ----------
    dim_prob : array_like
        文档构念得分，形状为文档数乘构念数。
    keys : array_like
        每篇文档的案例标签。
    valid : array_like of bool, optional
        哪些文档算有效。为 None 时全部有效。
    scope : {'full', 'valid', 'both'}
        聚合口径。both 时两套都算，列名带后缀。
    threshold : float, default 0.5
        覆盖率的分界，构念得分达到该值才算谈到。
    dims : list of str, optional
        构念名。

    Returns
    -------
    pandas.DataFrame
        索引为案例，列为各构念的 mean、share、cov 与文档数。
    """
    if scope not in ('full', 'valid', 'both'):
        raise ValueError("scope 只接受 'full'、'valid'、'both'，收到 %r" % (scope,))

    frame, dims = _prepare(dim_prob, keys, dims)

    if valid is None:
        mask = np.ones(len(frame), dtype=bool)
    else:
        mask = np.asarray(valid, dtype=bool)
        if len(mask) != len(frame):
            raise ValueError('valid 长度 %d 与文档数 %d 不一致' % (len(mask), len(frame)))

    if scope == 'valid' and not mask.any():
        raise ValueError('没有有效文档')

    parts = []
    if scope in ('full', 'both'):
        parts.append(_stats(frame, dims, threshold, '' if scope == 'full' else '_full'))
    if scope in ('valid', 'both'):
        parts.append(_stats(frame[mask], dims, threshold, '' if scope == 'valid' else '_valid'))

    if len(parts) == 1:
        out = parts[0]
    else:
        out = parts[0].join(parts[1], how='outer')
    out.index.name = 'case'
    out.attrs['threshold'] = float(threshold)
    out.attrs['scope'] = scope
    return out


def coverage(dim_prob, keys, threshold=0.5, dims=None):
    """每个案例在每个构念上的文档覆盖率。"""
    frame, dims = _prepare(dim_prob, keys, dims)
    cov = (frame[dims] >= threshold).astype(float).groupby(frame['_case']).mean()
    cov.index.name = 'case'
    cov.attrs['threshold'] = float(threshold)
    return cov
