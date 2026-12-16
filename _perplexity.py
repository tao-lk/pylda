# -*- coding: utf-8 -*-
"""困惑度换算。

``log_perplexity`` 返回的是每词对数似然下界，记作 b，通常为负值；
它本身不是困惑度，按自然对数底换算后的困惑度为 exp(-b)。
这里统一做这一步，避免下游分别写 exp、exp2 或直接把 b 当困惑度用。
"""

import math

import numpy as np


def from_log_bound(bound):
    """把每词对数似然下界换算为困惑度，即 exp(-bound)。

    双精度标量运算。负无穷给 inf，正无穷给 0.0，NaN 给 NaN，溢出给 inf。
    """
    bound = float(bound)
    if np.isnan(bound):
        return float('nan')
    if bound == float('-inf'):
        return float('inf')
    if bound == float('inf'):
        return 0.0
    try:
        return math.exp(-bound)
    except OverflowError:
        return float('inf')


def perplexity(model, corpus, total_docs=None):
    """由模型逐词对数似然下界计算困惑度。

    Parameters
    ----------
    model : object
        需实现 ``log_perplexity(corpus, total_docs=None)``，如
        :class:`pylda.models.LdaModel` 与 :class:`pylda.models.LdaMulticore`。
    corpus : iterable of list of (int, float)
        gensim 词袋语料。
    total_docs : int, optional
        评估语料在完整语料中的文档总数。子集评估时传入，原样转给
        ``model.log_perplexity``。

    Returns
    -------
    float
        以自然对数底换算的困惑度 exp(-bound)，全程使用双精度浮点。
        下界为负无穷时返回 inf，为正无穷时返回 0.0，为 NaN 时返回 NaN，
        与直接计算 exp(-bound) 的极限一致，不抛异常。
    """
    if total_docs is None:
        bound = model.log_perplexity(corpus)
    else:
        bound = model.log_perplexity(corpus, total_docs=total_docs)
    return from_log_bound(bound)