# -*- coding: utf-8 -*-
"""种子词映射。

主题词表的每个词按维度种子词归堆，再算概率质量份额。不同维度的种子
词数量差别很大，直接用命中数会让种子多的维度变成兜底类，所以份额要
先在维度之间标准化，再取最大的那一维。

这一步的结果必须人工过一遍。映射表里给出份额、z 值、次优维度与差距，
差距小的主题就是需要判读的主题。
"""

import numpy as np
import pandas as pd


def _split_topic(topic):
    """统一成 [(word, prob)]，只给词时权重记为 1。"""
    if not topic:
        return []
    first = topic[0]
    if isinstance(first, (tuple, list)) and len(first) >= 2:
        return [(str(w), float(p)) for w, p in topic]
    return [(str(w), 1.0) for w in topic]


def _normalize_lexicon(lexicon):
    if not isinstance(lexicon, dict) or not lexicon:
        raise ValueError('lexicon 需要非空字典，形如 {维度名: [词, ...]}')
    out = {}
    for dim, terms in lexicon.items():
        terms = [str(t) for t in terms if str(t).strip()]
        if not terms:
            raise ValueError('维度 %r 的种子词为空' % (dim,))
        out[str(dim)] = set(terms)
    return out


def seed_mapping(topics, lexicon, topn=30, min_share=0.3, soft=False):
    """把每个主题映射到一个理论维度。

    Parameters
    ----------
    topics : list
        每个主题一个词表。元素可以是 ``[(词, 概率), ...]``，也可以是纯
        词列表。
    lexicon : dict
        ``{维度名: [种子词, ...]}``。同一维度内的词按集合处理，重复无影响。
    topn : int, default 30
        只看每个主题的前多少个词。种子词常出现在中段，topn 太小会漏。
    min_share : float, default 0.3
        最高份额低于该值的主题记为未归类，留给人工判读。
    soft : bool, default False
        为 True 时矩阵用份额而不是 0 与 1。

    Returns
    -------
    dict
        table 映射明细，matrix 主题乘维度的映射矩阵，dims 维度顺序。
    """
    lex = _normalize_lexicon(lexicon)
    dims = list(lex.keys())
    if not topics:
        raise ValueError('主题列表为空')

    shares = np.zeros((len(topics), len(dims)))
    hit_counts = np.zeros((len(topics), len(dims)), dtype=int)

    for i, topic in enumerate(topics):
        pairs = _split_topic(topic)[:topn]
        total = sum(p for _, p in pairs) or 1.0
        for j, dim in enumerate(dims):
            mass = sum(p for w, p in pairs if w in lex[dim])
            shares[i, j] = mass / total
            hit_counts[i, j] = sum(1 for w, _ in pairs if w in lex[dim])

    # 维度间标准化：每个维度跨主题做 z 值，压掉种子规模带来的系统性高低
    mean = shares.mean(axis=0)
    std = shares.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    z = (shares - mean) / std

    rows = []
    matrix = np.zeros_like(shares)
    for i, topic in enumerate(topics):
        order = np.argsort(-shares[i])
        best, second = int(order[0]), int(order[1]) if len(order) > 1 else int(order[0])
        best_share = float(shares[i, best])
        second_share = float(shares[i, second])
        assigned = best_share >= min_share
        if assigned:
            matrix[i, best] = float(shares[i, best]) if soft else 1.0

        words = [w for w, _ in _split_topic(topic)[:6]]
        rows.append({
            'topic': i,
            'top_terms': '、'.join(words),
            'dim': dims[best] if assigned else '未归类',
            'dim_best': dims[best],
            'share': best_share,
            'z': float(z[i, best]),
            'second_dim': dims[second],
            'second_share': second_share,
            'margin': best_share - second_share,
            'hits': int(hit_counts[i, best]),
            'assigned': bool(assigned),
        })

    table = pd.DataFrame(rows)
    table.attrs['min_share'] = float(min_share)
    table.attrs['topn'] = int(topn)
    return {'table': table, 'matrix': matrix, 'dims': dims}


def label_topics(topics, lexicon, topn=10, fallback_terms=2):
    """给每个主题起一个可读名字。

    归得上维度就用维度名，归不上就把前几个词拼起来，不强行编一个语义
    标签。名字只是展示用，分析口径以映射表为准。
    """
    result = seed_mapping(topics, lexicon, topn=topn, min_share=0.0)
    table = result['table']
    names = []
    for i, row in table.iterrows():
        if row['share'] > 0:
            names.append(row['dim_best'])
        else:
            words = [w for w, _ in _split_topic(topics[i])[:fallback_terms]]
            names.append('·'.join(words) if words else 'T%d' % i)
    return pd.Series(names, index=table['topic'].to_numpy(), name='name')


def merge_topics(topics, groups):
    """按组把多个主题的词表合并成一个。

    groups 形如 ``{'服务体验': [0, 3], '价格': [1]}``。合并只作用于词表，
    不改模型，也不改文档主题矩阵。需要重算文档分布时，用映射矩阵把
    原主题的文档概率加总。
    """
    if not isinstance(groups, dict) or not groups:
        raise ValueError('groups 需要非空字典')
    merged = []
    for name, members in groups.items():
        bag = {}
        for idx in members:
            if idx < 0 or idx >= len(topics):
                raise IndexError('主题号 %r 越界，共 %d 个主题' % (idx, len(topics)))
            for w, p in _split_topic(topics[idx]):
                bag[w] = bag.get(w, 0.0) + float(p)
        total = sum(bag.values()) or 1.0
        items = sorted(((w, p / total) for w, p in bag.items()), key=lambda x: -x[1])
        merged.append({'name': name, 'members': list(members), 'terms': items})
    return merged
