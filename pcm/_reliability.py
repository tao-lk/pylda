# -*- coding: utf-8 -*-
"""信度：Krippendorff alpha、机器对人工的比对、一致率矩阵。

两类场景必须分开算，这不是统计口味问题，是数据结构决定的。

人工内部用alpha：多位编码者对同一批单元独立判定，缺值可以有，顺序尺
度要保留距离，这些alpha都能处理。机器对人工用精确率、召回率、F1：人
工是参照，机器是待评，方向不对称，没有对称性的alpha可言。把机器与人
工混在一张alpha表里，得到的数字会被机器那几条高一致率拉高，看上去很
好，实际什么都没测。
"""

import itertools

import numpy as np
import pandas as pd

from ._sheet import make_long

_ORDINAL_RANKS = None


def _distance_table(categories, level='nominal'):
    cats = list(categories)
    k = len(cats)
    d = np.zeros((k, k), dtype=float)
    if level == 'nominal':
        for i in range(k):
            for j in range(k):
                d[i, j] = 0.0 if i == j else 1.0
        return d
    if level == 'interval':
        vals = np.array([float(c) for c in cats])
        return np.abs(vals[:, None] - vals[None, :])
    if level == 'ratio':
        vals = np.array([float(c) for c in cats])
        return np.abs(vals[:, None] - vals[None, :]) / (vals[:, None] + vals[None, :]).clip(min=1e-12)
    if level == 'ordinal':
        rank = {c: i for i, c in enumerate(sorted(cats, key=float))}
        n = {c: 0.0 for c in cats}
        for c in cats:
            n[c] = sum(1 for x in cats if rank[x] == rank[c])
        for i, ci in enumerate(cats):
            for j, cj in enumerate(cats):
                lo, hi = sorted((rank[ci], rank[cj]))
                total = 0.0
                for g in range(lo, hi + 1):
                    total += n[cats[g]]
                d[i, j] = total - (n[ci] + n[cj]) / 2.0
        return d
    raise ValueError("level 只接受 nominal、ordinal、interval、ratio，收到 %r" % (level,))


def alpha(data, level='nominal', items=None, coders=None, value=None):
    """Krippendorff alpha，支持缺失单元与顺序尺度。

    Parameters
    ----------
    data : DataFrame
        两种给法。宽表：单元乘编码者，格子里是类别，缺失留NaN。长表：
        含 unit、coder、value 三列，与 items、coders、value 配合指定列名。
    level : {'nominal', 'ordinal', 'interval', 'ratio'}
        距离函数。二值编码用 nominal，三档以上有序评分用 ordinal。
    items, coders, value : str, optional
        长表模式下的列名，三个都给了就按长表解析，否则按宽表。

    Returns
    -------
    dict
        alpha、n_units、n_values、d_o、d_e、notes。D_e 为0时 alpha 记
        NaN 并在 notes 说明，因为全体同值时时无法判定一致是否偶然。
    """
    frame = pd.DataFrame(data)
    if items and coders and value:
        wide = frame.pivot_table(index=items, columns=coders, values=value,
                                 aggfunc='last')
        wide = wide.apply(pd.to_numeric, errors='coerce')
    else:
        wide = frame.apply(pd.to_numeric, errors='coerce')

    values = wide.to_numpy(dtype=float)
    n_units = values.shape[0]
    cats = sorted({v for v in values.ravel() if np.isfinite(v)})
    notes = []

    if len(cats) < 2:
        notes.append('只有一个类别，alpha 无法定义')
        return {'alpha': np.nan, 'n_units': n_units, 'n_values': 0,
                'd_o': np.nan, 'd_e': np.nan, 'notes': notes}

    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    o = np.zeros((k, k), dtype=float)
    n_pairable = 0

    for row in values:
        present = [v for v in row if np.isfinite(v)]
        m = len(present)
        if m < 2:
            continue
        n_pairable += 1
        for a, b in itertools.permutations(range(m), 2):
            o[idx[present[a]], idx[present[b]]] += 1.0 / (m - 1)

    n_total = o.sum()
    if n_total <= 0:
        notes.append('没有可配对的判定单元，alpha 无法定义')
        return {'alpha': np.nan, 'n_units': n_units, 'n_values': int(n_total),
                'd_o': np.nan, 'd_e': np.nan, 'notes': notes}

    n_marg = o.sum(axis=1)
    dist = _distance_table(cats, level=level)
    d_o = float((o * dist).sum() / n_total)
    d_e = float((np.outer(n_marg, n_marg) * dist).sum() / (n_total * (n_total - 1)))

    if d_e <= 1e-12:
        notes.append('期望距离为0，全部判定落在同一类别，alpha 无定义')
        return {'alpha': np.nan, 'n_units': n_units, 'n_values': int(n_total),
                'd_o': 0.0, 'd_e': 0.0, 'notes': notes}

    a = 1.0 - d_o / d_e
    if n_pairable < n_units:
        notes.append('%d 个单元只有一位编码者或全缺，已排除' % (n_units - n_pairable))
    if a < 0.667:
        notes.append('alpha 低于 0.667，未达可接受下限，需回看编码方案')
    return {'alpha': float(a), 'n_units': n_units, 'n_values': int(n_total),
            'd_o': d_o, 'd_e': d_e, 'notes': notes}


def compare(long, truth='manual', machine=('lexicon', 'llm'), schema=None):
    """机器编码对参照编码的精确率、召回率、F1与kappa。

    方向是单向的：truth 是参照，machine 是待评。单独看一致率不够，因为
    当正例稀少时，全判0也能拿到很高的一致率。精确率与召回率把这两类
    错误分开，F1只看1类，符合「这条政策有没有提到」的问法。

    Parameters
    ----------
    long : DataFrame
        规范长表。同一方法内多值按多数决。
    truth : {'manual', 'lexicon', 'llm'} or DataFrame
        参照。字符串时取该方法的多数值，也可直接给一个
        doc_id 乘 var_id 的参照矩阵。
    machine : tuple of str
        待评方法。
    schema : DataFrame or dict, optional
        用于对齐列顺序。

    Returns
    -------
    dict
        table 逐方法指标，mismatch 不一致格子清单，pairwise 方法两两
        一致率，notes 说明。
    """
    frame = make_long(long, schema=schema)
    if frame.empty:
        raise ValueError('长表为空')

    from ._sheet import to_matrix

    if isinstance(truth, pd.DataFrame):
        ref = truth.astype('Int64')
    else:
        ref = to_matrix(frame, method=truth, schema=schema)

    ref_long = pd.DataFrame(ref).copy()
    ref_long.index.name = 'doc_id'
    ref_long = (ref_long.reset_index()
                .melt(id_vars='doc_id', var_name='var_id', value_name='truth')
                .dropna(subset=['truth']))
    if ref_long.empty:
        raise ValueError('参照编码为空')

    mats = {}
    rows = []
    notes = []
    mismatch = []
    for m in machine:
        mat = to_matrix(frame, method=m, schema=schema)
        mats[m] = mat
        common = ref_long[ref_long['doc_id'].isin(mat.index) & ref_long['var_id'].isin(mat.columns)]
        vals = []
        for doc, var, t in common[['doc_id', 'var_id', 'truth']].itertuples(index=False):
            mv = mat.loc[doc, var]
            if pd.isna(mv):
                continue
            vals.append((doc, var, int(t), int(mv)))
        if not vals:
            notes.append('%s 与参照没有重叠格子，跳过' % m)
            continue
        t_arr = np.array([v[2] for v in vals])
        m_arr = np.array([v[3] for v in vals])
        tp = int(((t_arr == 1) & (m_arr == 1)).sum())
        fp = int(((t_arr == 0) & (m_arr == 1)).sum())
        fn = int(((t_arr == 1) & (m_arr == 0)).sum())
        tn = int(((t_arr == 0) & (m_arr == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) else np.nan
        rec = tp / (tp + fn) if (tp + fn) else np.nan
        f1 = (2 * prec * rec / (prec + rec)
              if np.isfinite(prec) and np.isfinite(rec) and (prec + rec) else np.nan)
        obs = (tp + tn) / float(len(vals))
        pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / float(len(vals) ** 2)
        kappa = (obs - pe) / (1 - pe) if (1 - pe) > 1e-12 else np.nan
        rows.append({'method': m, 'n_cells': len(vals), 'agree': obs,
                     'precision': prec, 'recall': rec, 'f1': f1,
                     'kappa': kappa, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn})
        for doc, var, t, mv in vals:
            if t != mv:
                mismatch.append({'doc_id': doc, 'var_id': var, 'truth': t,
                                 'machine': m, 'value': mv})

    table = pd.DataFrame(rows)
    pair_rows = []
    for a, b in itertools.combinations(list(machine), 2):
        if a not in mats or b not in mats:
            continue
        A, B = mats[a], mats[b]
        docs = [d for d in A.index if d in B.index]
        cols = [c for c in A.columns if c in B.columns]
        if not docs or not cols:
            continue
        sub_a, sub_b = A.loc[docs, cols], B.loc[docs, cols]
        both = (sub_a.notna() & sub_b.notna()).to_numpy()
        if not both.any():
            continue
        a_arr = sub_a.to_numpy(dtype='float64')[both]
        b_arr = sub_b.to_numpy(dtype='float64')[both]
        agree = float((a_arr == b_arr).mean())
        pair_rows.append({'a': a, 'b': b, 'n_cells': int(both.sum()),
                          'agree': agree})

    return {
        'table': table,
        'mismatch': pd.DataFrame(mismatch, columns=['doc_id', 'var_id', 'truth', 'machine', 'value']),
        'pairwise': pd.DataFrame(pair_rows),
        'notes': notes,
    }


def agreement_table(long, schema=None, by='var_id'):
    """按维度或变量列一致率矩阵，用于看崩在哪一块。

    全样本一致率会把维度差异抹平。按维度拆开，常见的情形是某两维机
    器判得很差，其余维度正常，这时该改的是那两维的判据与词表，不是整
    套流程。
    """
    frame = make_long(long, schema=schema)
    if frame.empty:
        raise ValueError('长表为空')
    if by not in ('var_id', 'dim_id'):
        raise ValueError("by 只接受 var_id 与 dim_id")

    from ._sheet import to_matrix
    methods = [m for m in ('manual', 'lexicon', 'llm') if (frame['method'] == m).any()]
    mats = {m: to_matrix(frame, method=m, schema=schema) for m in methods}

    rows = []
    keys = (frame['var_id'] if by == 'var_id' else frame['dim_id']).unique().tolist()
    dim_of = dict(zip(frame['var_id'], frame['dim_id']))
    for key in keys:
        if by == 'var_id':
            cols = [key]
        else:
            cols = [v for v in frame['var_id'].unique() if dim_of.get(v) == key]
        rec = {'key': key}
        for a, b in itertools.combinations(methods, 2):
            A, B = mats[a], mats[b]
            sub_cols = [c for c in cols if c in A.columns and c in B.columns]
            docs = [d for d in A.index if d in B.index]
            if not sub_cols or not docs:
                rec['%s~%s' % (a, b)] = np.nan
                continue
            sa, sb = A.loc[docs, sub_cols], B.loc[docs, sub_cols]
            both = (sa.notna() & sb.notna()).to_numpy()
            if not both.any():
                rec['%s~%s' % (a, b)] = np.nan
                continue
            a_arr = sa.to_numpy(dtype='float64')[both]
            b_arr = sb.to_numpy(dtype='float64')[both]
            rec['%s~%s' % (a, b)] = float((a_arr == b_arr).mean())
        rows.append(rec)
    return pd.DataFrame(rows).rename(columns={'key': by})