# -*- coding: utf-8 -*-
"""映射质量诊断。

映射有没有问题，看四件事：有多少主题归不上、每个维度分到几个主题、
最高份额与次优份额的差距够不够大、矩阵的行和是否正常。差距小的主题
必须人工判读，这一层只负责把它们挑出来，不替研究者下结论。
"""

import numpy as np
import pandas as pd


def mapping_quality(table, topics=None, lexicon=None, matrix=None, min_share=0.3,
                    margin_floor=0.05):
    """汇总映射的可靠性指标。

    Parameters
    ----------
    table : pandas.DataFrame
        :func:`seed_mapping` 返回的 table。
    topics : list, optional
        主题词表，仅在需要核对主题数时使用。
    lexicon : dict, optional
        种子词典，用于发现没有任何主题的维度。
    matrix : array_like, optional
        映射矩阵，用于检查行和。
    min_share : float, default 0.3
        低于该份额的主题视为未归类。
    margin_floor : float, default 0.05
        最高份额与次优份额之差低于该值，记为需要判读。

    Returns
    -------
    dict
        assigned_rate、unassigned、dim_counts、low_margin、empty_dims、
        row_sum_ok 与 notes。
    """
    if not isinstance(table, pd.DataFrame):
        raise TypeError('需要 seed_mapping 的 table')

    total = len(table)
    assigned = table['assigned'].astype(bool)
    unassigned = table.loc[~assigned, 'topic'].astype(int).tolist()
    low_margin = table.loc[assigned & (table['margin'] < margin_floor),
                           'topic'].astype(int).tolist()

    dim_counts = table.loc[assigned, 'dim'].value_counts().rename('topics')

    empty_dims = []
    if lexicon is not None:
        empty_dims = [d for d in lexicon if d not in set(dim_counts.index)]

    row_sum_ok = None
    if matrix is not None:
        m = np.asarray(matrix, dtype=float)
        if m.ndim == 2:
            sums = m.sum(axis=1)
            row_sum_ok = bool(np.all(sums <= 1.0 + 1e-9))

    notes = []
    if unassigned:
        notes.append('%d 个主题的种子词份额低于 %.2f，已归入未分类' % (len(unassigned), min_share))
    if low_margin:
        notes.append('%d 个主题与次优维度的份额差小于 %.2f，必须人工判读'
                     % (len(low_margin), margin_floor))
    if empty_dims:
        notes.append('维度 %s 没有分到任何主题，检查种子词或主题数'
                     % '、'.join(empty_dims))
    if row_sum_ok is False:
        notes.append('映射矩阵存在行和大于 1，软映射的份额没有归一')

    return {
        'n_topics': int(total),
        'assigned_rate': float(assigned.mean()) if total else np.nan,
        'unassigned': unassigned,
        'dim_counts': dim_counts,
        'low_margin': low_margin,
        'empty_dims': empty_dims,
        'row_sum_ok': row_sum_ok,
        'notes': notes,
    }
