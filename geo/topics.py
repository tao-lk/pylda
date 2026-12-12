# -*- coding: utf-8 -*-
"""主题编号对齐与关键词映射。

LDA 每跑一次主题编号都会重排，跨期、跨区或跨校区分开建模之后，
编号之间没有任何可比性。这一层只认词表，不依赖 gensim 对象：
调用方把 show_topic 的结果整理成列表或字典传进来，怎么从模型
取词表由调用方决定，这里不做绑定。
"""

import numpy as np


def _as_weights(topic):
    """把主题词表统一成 词 到 权重 的字典。

    纯词表没有权重，按名次递减给分，保证先出现的词权重更高；
    已经是字典的原样转成浮点。
    """
    if isinstance(topic, dict):
        return {str(k): float(v) for k, v in topic.items()}
    words = [str(w) for w in topic]
    n = len(words)
    return {w: float(n - i) for i, w in enumerate(words)}


def _cosine(a, b):
    keys = set(a) | set(b)
    va = np.array([a.get(k, 0.0) for k in keys])
    vb = np.array([b.get(k, 0.0) for k in keys])
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    return float(va @ vb / (na * nb)) if na > 0 and nb > 0 else 0.0


def similarity(vecs, base):
    """两组主题的余弦相似度矩阵，行对应 vecs，列对应 base。"""
    left = [_as_weights(v) for v in vecs]
    right = [_as_weights(v) for v in base]
    return np.array([[_cosine(a, b) for b in right] for a in left],
                    dtype='float64')


def align_topics(vecs, base):
    """把一组主题编号映射到基准期。

    返回长度与 vecs 相同的下标列表，第 i 项是 vecs[i] 在 base 里的
    对应编号。用全局最优分配而不是逐个取最大相似度，逐个取会让两个
    主题抢同一个编号，后面的聚合整列错位。

    主题数不一致时只配满较小的那一侧，多出来的保持原位，调用方
    可以对照 similarity 的结果判断是否真的对齐了。
    """
    from ._deps import require

    opt = require('scipy.optimize')
    sim = similarity(vecs, base)
    if sim.size == 0:
        return []
    rows, cols = opt.linear_sum_assignment(-sim)
    mapping = list(range(len(vecs)))
    for i, j in zip(rows, cols):
        mapping[int(i)] = int(j)
    return mapping


def topic_vectors(model, k=None, topn=30):
    """从模型取每个主题的 top 词与权重，返回字典列表。

    只用 show_topic 这一个方法，geo 这一层不 import gensim，任何
    提供同名方法的对象都能传。k 不给时读模型的 num_topics。
    """
    if k is None:
        k = getattr(model, 'num_topics', None)
    if k is None:
        raise ValueError('模型没有 num_topics，请显式给 k')
    return [dict(model.show_topic(t, topn=topn)) for t in range(int(k))]


def match_topics(topics, vocab_map, min_overlap=1, return_scores=False):
    """按关键词重叠把主题编号对到预设类别。

    topics 是每个主题的 top 词，vocab_map 是 类别名 到 关键词表。
    返回 类别名 到 主题编号 的字典；重叠数不足 min_overlap 的类别
    不出现，调用方据此判断该类别在这次模型里是否存在。

    多个类别命中同一个主题时同样用全局最优分配拆开，取最大值的
    写法会让命中词最多的那个主题被所有类别共用。
    """
    from ._deps import require

    opt = require('scipy.optimize')
    words = [set(_as_weights(t).keys()) for t in topics]
    labels = list(vocab_map)
    score = np.zeros((len(labels), len(words)), dtype='float64')
    for i, label in enumerate(labels):
        target = set(vocab_map[label])
        for j, w in enumerate(words):
            score[i, j] = len(target & w)

    rows, cols = opt.linear_sum_assignment(-score)
    picked, picked_score = {}, {}
    for i, j in zip(rows, cols):
        if score[i, j] >= float(min_overlap):
            picked[labels[int(i)]] = int(j)
            picked_score[labels[int(i)]] = float(score[i, j])

    if return_scores:
        return picked, picked_score
    return picked
