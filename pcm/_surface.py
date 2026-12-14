# -*- coding: utf-8 -*-
"""3×3曲面：按列填充、偏离度、极性、凹度。

填充方向只有一种是对的，必须写死。九个一级变量按列依次填入三行三列，
即第一列自上而下是X1、X2、X3，第二列是X4、X5、X6，第三列是X7、X8、
X9。按行填会得到转置方阵，图看上去仍像一个曲面，但坐标含义全错，而
且错得很不容易被发现。所以这里不猜，维度顺序必须由调用者给出或取自
变量表。

凹度放在二期候选里是设计结论，这里实现是因为原模型把它列为可选。它
的语义是「中间塌陷还是中间凸起」，与极性互补：极性看左右上下有没有
偏向一边，凹度看中心相对四周的位置。
"""

import numpy as np
import pandas as pd

from ._schema import _coerce_schema
from ._index import pmc_index

GRID = (3, 3)


def _order(scores_frame, order):
    if order:
        dims = list(order)
    else:
        dims = list(dict.fromkeys(scores_frame['dim_id'].tolist()))
    return dims


def surface(scores, order=None):
    """一级得分转3×3方阵。

    Parameters
    ----------
    scores : DataFrame
        :func:`score_table` 的返回值。
    order : list of str
        九维顺序，按列填充的次序。缺省用得分表里维度出现的次序，但这
        只适合已经固定次序的输入，跨批次必须显式给。

    Returns
    -------
    dict
        grid 三维数组，形状为文档数乘3乘3；doc_ids 文档顺序；order 维度
        顺序；flat 摊平的长表。
    """
    table = pd.DataFrame(scores)
    dims = _order(table, order)
    if len(dims) != 9:
        raise ValueError('曲面需要恰好九个一级变量，收到 %d 个' % len(dims))

    wide = table.pivot_table(index='doc_id', columns='dim_id', values='score',
                             aggfunc='first').reindex(columns=dims)
    docs = wide.index.tolist()
    values = wide.to_numpy(dtype='float64')
    grid = np.empty((len(docs),) + GRID, dtype='float64')
    for i in range(len(docs)):
        grid[i] = np.array(values[i]).reshape(GRID, order='F')

    flat = pd.DataFrame({
        'doc_id': np.repeat(docs, 9),
        'dim_id': np.tile(dims, len(docs)),
        'row': np.tile(np.array([1, 2, 3, 1, 2, 3, 1, 2, 3]), len(docs)),
        'col': np.tile(np.array([1, 1, 1, 2, 2, 2, 3, 3, 3]), len(docs)),
        'score': grid.reshape(-1),
    })
    return {'grid': grid, 'doc_ids': docs, 'order': dims, 'flat': flat}


def surface_gap(scores, order=None):
    """偏离度：九维得分与0.5的平均绝对距离。

    0.5是一维只有两个二级变量时的分界，也是「该维一半提及」的位置。偏
    离度大说明这套维度在这批文本上判别得很开，接近0说明多数维度都停
    在中间，往往意味着二级变量太少或词表过宽，需要回去看变量表，而不
    是继续算指数。
    """
    res = surface(scores, order=order)
    grid = res['grid']
    dev = np.abs(grid - 0.5)
    mean_dev = dev.reshape(len(res['doc_ids']), -1).mean(axis=1)
    max_dev = dev.reshape(len(res['doc_ids']), -1).max(axis=1)
    arg = dev.reshape(len(res['doc_ids']), -1).argmax(axis=1)
    dims = np.array(res['order'])
    out = pd.DataFrame({
        'doc_id': res['doc_ids'],
        'gap': mean_dev,
        'max_gap': max_dev,
        'max_dim': [dims[a] for a in arg],
        'n_nan': np.isnan(grid).reshape(len(res['doc_ids']), -1).sum(axis=1),
    })
    notes = []
    if len(out) and float(np.nanmean(out['gap'])) < 0.15:
        notes.append('平均偏离度 %.3f 偏低，多数维度停在0.5附近，建议回看二级变量个数'
                     % float(np.nanmean(out['gap'])))
    out.attrs['notes'] = notes
    return out


def polarity(scores, order=None, threshold=0.5):
    """极性：九维中偏高一侧与偏低一侧的净数量，归一到负一到一。

    正值表示整体偏向「有」，负值偏向「无」。它回答的是方向，不回答强
    度，强度看指数。两条一起看才有意义：极性0而指数高，说明各维都在
    中间偏高，属于弥散型；极性大而指数中等，说明偏科。
    """
    res = surface(scores, order=order)
    grid = res['grid']
    flat = grid.reshape(len(res['doc_ids']), 9)
    high = (flat > threshold).sum(axis=1)
    low = (flat < threshold).sum(axis=1)
    mid = 9 - high - low
    balance = (high - low) / 9.0
    side = np.where(high > low, '偏有', np.where(low > high, '偏无', '均衡'))
    out = pd.DataFrame({'doc_id': res['doc_ids'], 'n_high': high, 'n_low': low,
                        'n_mid': mid, 'balance': balance, 'side': side})
    return out


def concavity(scores, order=None):
    """凹度：中心得分相对八邻域均值的位置。

    四邻域拉普拉斯在整张九宫格上取平均恒等于零，差分算子把和抹平，那
    样算出来的凹度对任何输入都是0，测不出任何东西，所以这里不取全表面
    平均。只比中心与它的八个邻居：中心低于四周为塌陷，高于四周为凸起。
    中心落在九格正中，对应按列填充时的第五个一级变量。

    正值表示中间塌陷，负值表示中间凸起，接近0表示平坦或鞍形。
    """
    res = surface(scores, order=order)
    vals = []
    for i in range(len(res['doc_ids'])):
        g = res['grid'][i]
        center = g[1, 1]
        neigh = np.delete(g.reshape(-1), 4)
        vals.append(float(np.nanmean(neigh) - center))
    out = pd.DataFrame({'doc_id': res['doc_ids'], 'concavity': vals})
    out['shape'] = np.where(out['concavity'] > 0.01, '塌陷',
                            np.where(out['concavity'] < -0.01, '凸起', '平坦'))
    return out


def surface_summary(scores, order=None):
    """把曲面三项指标与指数并成一张表，便于一起读。

    Returns
    -------
    pandas.DataFrame
        doc_id、pmc、gap、balance、side、concavity、shape。
    """
    idx = pmc_index(scores, order=order)
    gap = surface_gap(scores, order=order)
    pol = polarity(scores, order=order)
    con = concavity(scores, order=order)
    out = idx[['doc_id', 'pmc']].copy()
    out = out.merge(gap[['doc_id', 'gap', 'max_gap', 'max_dim']], on='doc_id', how='left')
    out = out.merge(pol[['doc_id', 'balance', 'side']], on='doc_id', how='left')
    out = out.merge(con[['doc_id', 'concavity', 'shape']], on='doc_id', how='left')
    return out