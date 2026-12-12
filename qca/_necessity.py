# -*- coding: utf-8 -*-
"""必要条件分析。

一致性回答「结果集合在多大程度上被条件集合包含」，覆盖度回答
「条件集合在多大程度上覆盖了结果集合」。两者都按模糊集的最小
算子计算，公式出自 Ragin 2006 与 Schneider 与 Wagemann 2012。

RoN 即 Relevance of Necessity，用来识别「一致但无关」的平凡必要
条件：一个几乎恒为 1 的条件可以轻松通过一致性检验，却没有任何
解释力。RoN 越低越接近平凡。
"""

import warnings

import numpy as np
import pandas as pd


def _as_frame(condition, labels=None):
    if isinstance(condition, pd.DataFrame):
        return condition.astype(float), list(condition.columns)
    arr = np.asarray(condition, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError('条件必须是二维，收到 %d 维' % arr.ndim)
    names = labels or ['C%d' % (i + 1) for i in range(arr.shape[1])]
    if len(names) != arr.shape[1]:
        raise ValueError('标签数量 %d 与条件数 %d 不一致' % (len(names), arr.shape[1]))
    return pd.DataFrame(arr, columns=names), names


def _metrics(x, y):
    inter = np.minimum(x, y)
    sum_x = float(x.sum())
    sum_y = float(y.sum())
    sum_inter = float(inter.sum())

    if sum_x <= 0:
        consistency = np.nan
    else:
        consistency = sum_inter / sum_x
    if sum_y <= 0:
        coverage = np.nan
    else:
        coverage = sum_inter / sum_y

    denom = float((1.0 - inter).sum())
    ron = float((1.0 - x).sum()) / denom if denom > 0 else np.nan
    return consistency, coverage, ron


def necessity(condition, outcome, labels=None, include_negation=True):
    """逐条件计算必要性的一致性、覆盖度与 RoN。

    Parameters
    ----------
    condition : pandas.DataFrame or array_like
        已校准的条件表，值域 0 到 1。二维数组按列视为条件。
    outcome : array_like
        已校准的结果变量，长度与条件表的行数一致。
    labels : list of str, optional
        数组输入时的条件名。
    include_negation : bool, default True
        是否同时检验条件的否定，标签前加 ``~``。只检验正向会漏掉
        「缺席才是必要」的情形。

    Returns
    -------
    pandas.DataFrame
        列含 condition、consistency、coverage、ron、n。按 consistency 降序。
    """
    frame, names = _as_frame(condition, labels)
    y = np.asarray(outcome, dtype=float).ravel()
    if len(y) != len(frame):
        raise ValueError('结果变量长度 %d 与条件表行数 %d 不一致' % (len(y), len(frame)))
    if np.isnan(y).any():
        raise ValueError('结果变量含缺失值')

    rows = []
    for name in names:
        x = frame[name].to_numpy(dtype=float)
        if np.isnan(x).any():
            warnings.warn('条件 %r 含缺失值，按整行删除处理' % name, RuntimeWarning, stacklevel=2)
            keep = ~np.isnan(x)
            xx, yy = x[keep], y[keep]
        else:
            xx, yy = x, y
        cons, cov, ron = _metrics(xx, yy)
        rows.append({'condition': name, 'consistency': cons, 'coverage': cov,
                     'ron': ron, 'n': int(len(xx))})
        if include_negation:
            cons, cov, ron = _metrics(1.0 - xx, yy)
            rows.append({'condition': '~' + name, 'consistency': cons, 'coverage': cov,
                         'ron': ron, 'n': int(len(xx))})

    table = pd.DataFrame(rows)
    table = table.sort_values(['consistency', 'coverage'], ascending=False).reset_index(drop=True)
    table.attrs['rule'] = 'consistent necessity when consistency >= 0.9 and ron >= 0.5'
    return table
