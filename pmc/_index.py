# -*- coding: utf-8 -*-
"""一级得分、PMC指数与分级。

三条口径都取自原模型：一级得分为该维二级变量的算术平均，指数为各
一级得分之和，一级得分按列填入3×3方阵。原模型的指数写成0到10的整
数，是因为十维各维只有一个二级变量时平均即二值，整数只是舍入结
果，公式本身是连续值。这里保留连续值，四舍五入只在出报告时做。

缺失值的默认处理是把该格当作0且分母不变。理由是「没有判定」与「判
定为没有提及」在政策文本上常常同义，但计数必须留痕：imputed 记录了
补了几格，complete 标出该维是否全格齐备。若研究设计不允许补零，用
missing='nan'，该维得分直接缺失，不做静默处理。
"""

import numpy as np
import pandas as pd

from ._schema import _coerce_schema, matrix_frame

GRADES_0_1 = (
    ('perfect', 0.90, 1.0001),
    ('good', 0.70, 0.90),
    ('acceptable', 0.50, 0.70),
    ('low', -0.0001, 0.50),
)


def score_table(matrix, schema, missing='zero'):
    """逐文档逐维度算一级得分。

    Parameters
    ----------
    matrix : DataFrame or array_like
        文档乘二级变量，值0或1，可含缺失。
    schema : DataFrame or dict
        变量表，决定维度归属与分母。
    missing : {'zero', 'nan', 'partial'}
        zero 缺失记0且分母不变，最保守；nan 有缺失该维得分即缺失；
        partial 分母改为实际有值的个数，得分偏高，只在缺失确有原因时用。

    Returns
    -------
    pandas.DataFrame
        列含 doc_id、dim_id、score、n_vars、n_ones、n_missing、imputed、
        complete，以及提示列表在 ``attrs['notes']``。
    """
    schema = _coerce_schema(schema)
    frame = matrix_frame(matrix, schema)
    if missing not in ('zero', 'nan', 'partial'):
        raise ValueError("missing 只接受 zero、nan、partial，收到 %r" % (missing,))

    rows = []
    for doc, row in frame.iterrows():
        for dim_id, g in schema.groupby('dim_id', sort=False):
            cols = g['var_id'].tolist()
            vals = pd.to_numeric(row[cols], errors='coerce').astype('float64')
            n_missing = int(vals.isna().sum())
            n_ones = int((vals == 1).sum())
            n_vars = len(cols)
            imputed = 0
            if n_missing:
                if missing == 'nan':
                    score = np.nan
                elif missing == 'partial':
                    used = n_vars - n_missing
                    score = (n_ones / float(used)) if used else np.nan
                else:
                    score = n_ones / float(n_vars)
                    imputed = n_missing
            else:
                score = n_ones / float(n_vars) if n_vars else np.nan
            rows.append({
                'doc_id': doc,
                'dim_id': dim_id,
                'dim_name': g['dim_name'].iloc[0],
                'score': score,
                'n_vars': n_vars,
                'n_ones': n_ones,
                'n_missing': n_missing,
                'imputed': imputed,
                'complete': n_missing == 0,
            })
    table = pd.DataFrame(rows)
    notes = []
    if len(table) and table['imputed'].sum():
        notes.append('共补 %d 格缺失，占 %.1f%%'
                     % (int(table['imputed'].sum()),
                        100.0 * table['imputed'].sum() / max(int(table['n_vars'].sum()), 1)))
    if len(table) and table['score'].isna().any():
        n = int(table['score'].isna().sum())
        notes.append('%d 个维度因缺格未出分' % n)
    table.attrs['notes'] = notes
    return table


def pmc_index(scores, order=None):
    """一级得分相加得指数。

    Parameters
    ----------
    scores : DataFrame
        :func:`score_table` 的返回值，或含 doc_id、dim_id、score 三列的表。
    order : list of str, optional
        维度顺序。曲面要求九维且顺序固定，这里只用于排列表头。

    Returns
    -------
    pandas.DataFrame
        每文档一行，含各维得分、pmc、n_dims、n_missing、complete。
    """
    table = pd.DataFrame(scores)
    need = {'doc_id', 'dim_id', 'score'}
    if not need <= set(table.columns):
        raise ValueError('得分表需要 doc_id、dim_id、score 三列')
    if table.empty:
        return pd.DataFrame(columns=['doc_id', 'pmc', 'n_dims', 'n_missing', 'complete'])

    wide = table.pivot_table(index='doc_id', columns='dim_id', values='score',
                             aggfunc='first')
    dims = list(order) if order else list(wide.columns)
    missing_dims = [d for d in dims if d not in wide.columns]
    wide = wide.reindex(columns=dims)

    out = pd.DataFrame(index=wide.index)
    out.index.name = 'doc_id'
    for d in dims:
        out[d] = wide[d].astype(float)
    out['pmc'] = wide.sum(axis=1, min_count=1).astype(float) if len(dims) else np.nan
    out['n_dims'] = len(dims)
    out['n_missing'] = wide.isna().sum(axis=1).astype(int)
    out['complete'] = out['n_missing'] == 0
    if missing_dims:
        out.attrs['notes'] = ['得分表缺少维度 %s，指数按现有维度相加，不可与完整维度直接比'
                              % '、'.join(missing_dims)]
    return out.reset_index()


def grade(index, scale='0-1', thresholds=None):
    """按阈值给指数分级。

    原模型给的是十维下的阈值，10–9 为 perfect、8.99–7 为 good、
    6.99–5 为 acceptable、4.99–0 为 low。九维或十维时指数与比值只差
    一个倍数，但维度数一变，绝对分就不可比：同样是「一半维度提到」，
    九维得4.5、十二维得6，按绝对分分级会把维度多的政策系统性地抬成
    更好。所以这里一律先换成比值再比阈值，比值同时写进 ratio 列。

    Parameters
    ----------
    index : DataFrame or Series
        :func:`pmc_index` 的返回值，或只含指数的序列。前者带 n_dims，
        用来换算比值；后者视为已经是比值。
    scale : {'0-1', '0-10'}
        阈值的刻度。0-1 对应比值，0-10 对应原模型的十分制。
    thresholds : dict, optional
        自定义 ``{等级名: 下限}``，按 scale 的刻度给。不给就用原模型
        三档折下来的 0.9、0.7、0.5。

    Returns
    -------
    pandas.DataFrame
        doc_id、pmc、ratio、grade、label 与 note。
    """
    if isinstance(index, pd.Series):
        frame = index.rename('pmc').reset_index()
        if 'index' in frame.columns and 'doc_id' not in frame.columns:
            frame = frame.rename(columns={'index': 'doc_id'})
    else:
        frame = pd.DataFrame(index)
    if 'pmc' not in frame.columns:
        raise ValueError('需要含 pmc 列的表')

    if 'n_dims' in frame.columns:
        dims = pd.to_numeric(frame['n_dims'], errors='coerce').astype(float)
        frame['ratio'] = frame['pmc'].astype(float) / dims.where(dims > 0)
    else:
        frame['ratio'] = frame['pmc'].astype(float)

    if thresholds:
        items = sorted(thresholds.items(), key=lambda kv: kv[1], reverse=True)
        pairs = [(name, float(lo)) for name, lo in items]
    else:
        pairs = [('perfect', 0.90), ('good', 0.70), ('acceptable', 0.50), ('low', -1.0)]
        if scale == '0-10':
            pairs = [(name, lo * 10.0) for name, lo in pairs]
        elif scale != '0-1':
            raise ValueError("scale 只接受 0-1 与 0-10，收到 %r" % (scale,))

    labels = {'perfect': '优', 'good': '良', 'acceptable': '可接受', 'low': '低'}
    keys = (frame['ratio'] * (10.0 if scale == '0-10' else 1.0)).tolist()
    grades = []
    for v in keys:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            grades.append(('未分级', ''))
            continue
        hit = ('未分级', '')
        for name, lo in pairs:
            if float(v) >= lo:
                hit = (name, labels.get(name, name))
                break
        grades.append(hit)

    frame['grade'] = [g[0] for g in grades]
    frame['label'] = [g[1] for g in grades]
    notes = []
    if 'n_dims' in frame.columns and frame['n_dims'].nunique() > 1:
        notes.append('各文档维度数不一致，已按比值分级，但指数本身不可直接比较')
    if 'n_dims' not in frame.columns:
        notes.append('输入没有 n_dims 列，指数按比值处理')
    if frame['pmc'].isna().any():
        notes.append('%d 个文档指数缺失，未参与分级' % int(frame['pmc'].isna().sum()))
    frame.attrs['notes'] = notes
    return frame


def compare_dimensions(scores, group=None):
    """按分组看各维均值与指数均值，用于横向比较。

    Parameters
    ----------
    scores : DataFrame
        得分表。
    group : dict, optional
        ``{doc_id: 组名}``，用于按组汇总。

    Returns
    -------
    pandas.DataFrame
        组名、维度、均值、标准差、文档数。不给 group 时只返回总体。
    """
    table = pd.DataFrame(scores)
    if group:
        table = table.copy()
        table['group'] = table['doc_id'].map(lambda d: group.get(d, '未分组'))
        keys = ['group', 'dim_id']
    else:
        table = table.copy()
        table['group'] = '全部'
        keys = ['group', 'dim_id']
    out = (table.groupby(keys, sort=False)['score']
           .agg(['mean', 'std', 'count']).reset_index())
    out.columns = ['group', 'dim_id', 'mean', 'std', 'n_docs']
    return out