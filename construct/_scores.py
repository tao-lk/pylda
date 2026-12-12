# -*- coding: utf-8 -*-
"""文档级的构念得分。

得分就是把文档主题分布按映射矩阵加权求和。映射矩阵每行一个主题，
每列一个构念，硬映射时是 0 与 1，软映射时是份额。这个线性变换不改
主题信息，只是换了一套坐标。
"""

import numpy as np
import pandas as pd


def dim_scores(doc_topic, matrix, dims=None, normalize=False):
    """把文档主题分布换算成文档构念分布。

    Parameters
    ----------
    doc_topic : array_like
        文档主题分布，形状为文档数乘主题数。
    matrix : array_like
        映射矩阵，形状为主题数乘构念数，通常来自 :func:`seed_mapping`。
    dims : list of str, optional
        构念名，长度等于矩阵列数。
    normalize : bool, default False
        是否把每篇文档的构念得分归一到和为 1。开启后得到的是份额，
        关掉得到的是映射后的原始强度。

    Returns
    -------
    pandas.DataFrame
        行数等于文档数，列名为构念名。
    """
    theta = np.asarray(doc_topic, dtype=float)
    m = np.asarray(matrix, dtype=float)
    if theta.ndim != 2:
        raise ValueError('doc_topic 必须是二维')
    if m.ndim != 2:
        raise ValueError('matrix 必须是二维')
    if theta.shape[1] != m.shape[0]:
        raise ValueError('主题数不一致：doc_topic 有 %d 列，matrix 有 %d 行'
                         % (theta.shape[1], m.shape[0]))

    if dims is None:
        dims = ['D%d' % (i + 1) for i in range(m.shape[1])]
    if len(dims) != m.shape[1]:
        raise ValueError('构念名数量 %d 与矩阵列数 %d 不一致' % (len(dims), m.shape[1]))

    out = theta @ m
    if normalize:
        row_sum = out.sum(axis=1, keepdims=True)
        out = np.divide(out, row_sum, out=np.zeros_like(out), where=row_sum > 0)

    return pd.DataFrame(out, columns=list(dims))
