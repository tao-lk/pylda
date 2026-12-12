# -*- coding: utf-8 -*-
"""从 pylda 已有对象取主题分布。

只读，不改模型与可视化的任何方法。这样 geo 层可以接在训练完的
模型后面，也可以接在 vis.prepare 的中间结果后面，两条路都不断
旧代码。
"""

import numpy as np


def topics_from_model(model, corpus, minimum_probability=0.0):
    """按文档取主题概率，返回矩阵与主题编号。

    minimum_probability 默认 0，保证每个文档都能凑满 k 列；非零时
    缺失的主题补 0，列顺序仍按主题编号固定。
    """
    k = int(getattr(model, 'num_topics', 0))
    if k <= 0:
        raise ValueError('模型没有 num_topics')

    rows = []
    seen = set()
    for dist in model.get_document_topics(corpus, minimum_probability=minimum_probability):
        vec = np.zeros(k, dtype='float64')
        for tid, prob in dist:
            idx = int(tid)
            if 0 <= idx < k:
                vec[idx] = float(prob)
                seen.add(idx)
        rows.append(vec)

    if not rows:
        return np.zeros((0, k), dtype='float64'), list(range(k))
    return np.vstack(rows), sorted(seen) if seen else list(range(k))


def topics_from_prepared(prepared):
    """从 vis 的中间结果取文档主题分布。

    prepare 返回的对象历史上改过属性名，这里按常见名字依次找，
    找不到再退回字典键，避免绑定某一个版本的内部结构。
    """
    for attr in ('doc_topic_dists', 'doc_topic', 'doc_topic_dist'):
        value = getattr(prepared, attr, None)
        if value is not None:
            arr = np.asarray(value, dtype='float64')
            return arr, list(range(arr.shape[1]))

    if isinstance(prepared, dict):
        for key in ('doc_topic_dists', 'doc_topic', 'doc_topic_dist'):
            if key in prepared:
                arr = np.asarray(prepared[key], dtype='float64')
                return arr, list(range(arr.shape[1]))

    raise ValueError('prepared 里没有文档主题分布，请直接传矩阵或 LdaModel')
