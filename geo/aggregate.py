# -*- coding: utf-8 -*-
"""把文档级结果汇总到空间单元。

输入只有三样东西：文档的主题分布、每个文档所属单元、可选的情感
得分与时间标签。输出是一张单元表，主题列给均值，情感列给均值与
正负占比，另外带样本量。零样本单元保留空值，不填 0，因为后续的
Moran 与核密度会把 0 当成真实低值。
"""

import numpy as np

from ._deps import require


def _as_matrix(doc_topic):
    """把主题分布统一成二维数组与列名。"""
    if hasattr(doc_topic, 'columns'):
        names = [str(c) for c in doc_topic.columns]
        return np.asarray(doc_topic, dtype='float64'), names
    arr = np.asarray(doc_topic, dtype='float64')
    if arr.ndim != 2:
        raise ValueError('doc_topic 需要 n 行 k 列')
    return arr, ['topic_%d' % i for i in range(arr.shape[1])]


def unit_table(doc_topic, unit_ids, sentiment=None, time=None, topic_names=None,
               sentiment_threshold=None, all_units=None):
    """按空间单元汇总主题均值、情感均值与正负占比。

    sentiment_threshold 是正负的分界点，不是对称半宽。缺省时按数据判：
    出现负值按 -1 到 1 的口径取 0，全是非负按 0 到 1 的口径取 0.5。
    外部模型输出的区间先用 assess.normalize_sentiment 统一，再传进来。

    unit_ids 里的空值表示该文档没有落到任何单元，默认从结果中
    剔除，剔除数量记在返回表的 attrs['dropped']。

    all_units 给了单元全集时，没有样本的单元会补进来，主题列与
    情感列为空值、样本量为 0。带 time 时不做补齐，因为时间与
    单元的组合通常远大于实际观测。
    """
    pandas = require('pandas')

    arr, names = _as_matrix(doc_topic)
    if topic_names is not None:
        if len(topic_names) != arr.shape[1]:
            raise ValueError('topic_names 数量与主题数不一致')
        names = [str(n) for n in topic_names]

    unit_ids = np.asarray(unit_ids, dtype=object)
    if unit_ids.shape[0] != arr.shape[0]:
        raise ValueError('unit_ids 与 doc_topic 行数不一致')

    frame = pandas.DataFrame({'unit_id': unit_ids})
    for j, name in enumerate(names):
        frame[name] = arr[:, j]

    if sentiment is not None:
        senti = np.asarray(sentiment, dtype='float64')
        if senti.shape[0] != arr.shape[0]:
            raise ValueError('sentiment 与 doc_topic 行数不一致')
        frame['sentiment'] = senti

    if time is not None:
        labels = np.asarray(time, dtype=object)
        if labels.shape[0] != arr.shape[0]:
            raise ValueError('time 与 doc_topic 行数不一致')
        frame['time'] = labels
        keys = ['time', 'unit_id']
    else:
        keys = ['unit_id']

    dropped = int(frame['unit_id'].isna().sum())
    frame = frame[frame['unit_id'].notna()]
    if frame.empty:
        raise ValueError('没有任何文档落到空间单元')

    aggs = {'n': ('unit_id', 'size')}
    for name in names:
        aggs[name] = (name, 'mean')
    if sentiment is not None:
        thr = sentiment_threshold
        if thr is None:
            # 有负值说明是对零对称的分数，全非负说明是 0 到 1 的概率型分数
            vals = frame['sentiment'].to_numpy(dtype='float64')
            vals = vals[np.isfinite(vals)]
            thr = 0.0 if vals.size and float(vals.min()) < -1e-9 else 0.5
        thr = float(thr)
        frame['senti_pos'] = (frame['sentiment'] > thr).astype('float64')
        frame['senti_neg'] = (frame['sentiment'] < thr).astype('float64')
        aggs['sentiment_mean'] = ('sentiment', 'mean')
        aggs['sentiment_pos_share'] = ('senti_pos', 'mean')
        aggs['sentiment_neg_share'] = ('senti_neg', 'mean')

    out = frame.groupby(keys, dropna=True).agg(**aggs)

    # 列顺序按主题、情感、样本量排，导出时不用再调
    order = list(names)
    if sentiment is not None:
        order += ['sentiment_mean', 'sentiment_pos_share', 'sentiment_neg_share']
    order += ['n']
    out = out[order]

    if all_units is not None and time is None:
        index = pandas.Index(list(all_units), name='unit_id')
        out = out.reindex(index)

    out.attrs['dropped'] = dropped
    out.attrs['topics'] = names
    if sentiment is not None:
        out.attrs['sentiment_threshold'] = thr
    return out


def topic_shares(doc_topic, keys=None, mapping=None, topic_names=None):
    """按分组算主题份额，每行归一到一。

    与 unit_table 的分工：unit_table 给组内均值，主题之间加起来不
    一定是一，适合空间统计；份额表每行加起来是一，适合堆叠带与构成
    对比。mapping 给了就先按它把主题列重排到基准编号，跨期跨区的
    份额才能按同一列比较。
    """
    pandas = require('pandas')

    arr, names = _as_matrix(doc_topic)
    if topic_names is not None:
        if len(topic_names) != arr.shape[1]:
            raise ValueError('topic_names 数量与主题数不一致')
        names = [str(n) for n in topic_names]

    if mapping is not None:
        order = [int(t) for t in mapping]
        aligned = np.zeros((arr.shape[0], len(order)))
        for j, tgt in enumerate(order):
            aligned[:, tgt] = arr[:, j]
        arr = aligned
        if len(names) == len(order):
            renamed = list(names)
            for j, tgt in enumerate(order):
                renamed[tgt] = names[j]
            names = renamed

    if keys is None:
        frame = pandas.DataFrame([arr.mean(axis=0)], index=['all'],
                                 columns=names)
    else:
        labels = np.asarray(keys, dtype=object)
        if labels.shape[0] != arr.shape[0]:
            raise ValueError('keys 与 doc_topic 行数不一致')
        rows = {label: arr[labels == label].mean(axis=0)
                for label in pandas.unique(labels)}
        frame = pandas.DataFrame(rows, index=names).T

    total = frame.sum(axis=1).replace(0.0, np.nan)
    return frame.div(total, axis=0)
