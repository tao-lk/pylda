# -*- coding: utf-8 -*-
"""主题与情感的交叉统计。

情感来源不设限：可以是词典分、预训练模型概率、星级换算，只要落在
同一套标签或 0 到 1 的正向概率上。这一层只做计数与占比，不做情感
推断，也不对情感本身的质量负责。
"""

import numpy as np
import pandas as pd


def polarity_from_score(score, neutral_band=0.0):
    """把 0 到 1 的正向概率转成极性标签。

    Parameters
    ----------
    score : array_like
        正向概率，必须落在 0 到 1。
    neutral_band : float, default 0.0
        中性带宽。为 0 时输出 1 与 -1 的二分类；大于 0 时，落在
        0.5 加减该带宽内的样本记为 0。

    Returns
    -------
    numpy.ndarray
        取值 1 表示正向，-1 表示负向，0 表示中性。
    """
    s = np.asarray(score, dtype=float).ravel()
    if s.size and (s.min() < 0.0 or s.max() > 1.0):
        raise ValueError('情感分数必须落在 0 到 1，收到 [%.4f, %.4f]' % (s.min(), s.max()))
    band = float(neutral_band)
    if band < 0:
        raise ValueError('中性带宽不能为负')
    out = np.where(s >= 0.5 + band, 1, -1)
    if band > 0:
        out = np.where(np.abs(s - 0.5) <= band, 0, out)
    return out


def polarity_profile(labels, positive=1, negative=-1, neutral=0):
    """整体极性分布。"""
    arr = np.asarray(labels).ravel()
    pos = int((arr == positive).sum())
    neg = int((arr == negative).sum())
    neu = int((arr == neutral).sum()) if neutral is not None else 0
    total = int(arr.size)
    return pd.Series({
        'n': total,
        'pos': pos,
        'neg': neg,
        'neu': neu,
        'pos_rate': pos / total if total else np.nan,
        'neg_rate': neg / total if total else np.nan,
        'neu_rate': neu / total if total else np.nan,
    })


def sentiment_cross(doc_topic, labels, topic_names=None, positive=1, negative=-1,
                    neutral=0, weight='hard', num_topics=None):
    """主题与情感极性的交叉表。

    Parameters
    ----------
    doc_topic : array_like
        二维主题分布，按最大概率硬分配；或一维硬标签。
    labels : array_like
        每文档的情感极性。
    topic_names : list of str, optional
        主题名，长度等于主题数。
    positive, negative, neutral
        极性标签的取值。
    weight : {'hard', 'soft'}
        hard 按主导主题计数，soft 按主题分布加权，后者在文档主题概率
        接近时不会因为 argmax 的细微差别翻转归属。
    num_topics : int, optional
        主题总数。一维硬标签的分组子集可能缺掉编号最大的主题，按
        ``max + 1`` 推断会把主题数算少，时间切片之类的场景要显式传入。

    Returns
    -------
    pandas.DataFrame
        每主题一行，列为 topic、name、n、pos、neg、neu、pos_rate、neg_rate。
    """
    theta = np.asarray(doc_topic, dtype=float)
    lab = np.asarray(labels).ravel()

    if theta.ndim == 1:
        hard = theta.astype(int)
        if num_topics is not None:
            k = int(num_topics)
        else:
            k = int(hard.max()) + 1 if hard.size else 0
        theta = None
    elif theta.ndim == 2:
        hard = theta.argmax(axis=1)
        k = theta.shape[1]
    else:
        raise ValueError('doc_topic 必须是一维或二维')

    if len(hard) != len(lab):
        raise ValueError('文档数 %d 与情感标签数 %d 不一致' % (len(hard), len(lab)))
    if topic_names is not None and len(topic_names) != k:
        raise ValueError('主题名数量 %d 与主题数 %d 不一致' % (len(topic_names), k))

    is_pos = (lab == positive).astype(float)
    is_neg = (lab == negative).astype(float)
    is_neu = (lab == neutral).astype(float) if neutral is not None else np.zeros_like(is_pos)

    rows = []
    for t in range(k):
        if weight == 'soft' and theta is not None:
            w = theta[:, t]
            n = float(w.sum())
            pos = float((w * is_pos).sum())
            neg = float((w * is_neg).sum())
            neu = float((w * is_neu).sum())
        elif weight == 'hard':
            mask = hard == t
            n = float(mask.sum())
            pos = float(is_pos[mask].sum())
            neg = float(is_neg[mask].sum())
            neu = float(is_neu[mask].sum())
        else:
            raise ValueError("weight 只接受 'hard' 或 'soft'，收到 %r" % (weight,))

        name = topic_names[t] if topic_names is not None else 'T%d' % t
        rows.append({
            'topic': t,
            'name': name,
            'n': n,
            'pos': pos,
            'neg': neg,
            'neu': neu,
            'pos_rate': pos / n if n > 0 else np.nan,
            'neg_rate': neg / n if n > 0 else np.nan,
        })

    return pd.DataFrame(rows)
