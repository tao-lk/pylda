# -*- coding: utf-8 -*-
"""从模型与语料一步生成可视化，省掉手工拼五张矩阵。

prepare 要求调用方自己算主题词矩阵、文档主题矩阵、文档长度、词表与
词频，这五样在 LDA 模型与词袋上都是现成的，手工拼一遍容易出错，
尤其是文档主题分布：get_document_topics 在小概率截断时返回的项不满
主题数，按顺序取概率会把列错位。这里按主题编号回填，缺的补零。
"""

import numpy as np

from ._display import prepared_data_to_html
from ._prepare import prepare


def _bow_items(doc):
    """把一篇文档统一成 (词编号, 计数) 的列表。"""
    if hasattr(doc, 'tocoo'):
        coo = doc.tocoo()
        return list(zip(coo.col.tolist(), coo.data.tolist()))
    return [(int(w), float(c)) for w, c in doc]


def model_matrices(model, corpus, id2word=None):
    """从模型与词袋取可视化需要的五个量。

    Parameters
    ----------
    model : pylda.models.LdaModel
        任何提供 ``get_topics``、``get_document_topics`` 与 ``num_topics``
        的对象都可以。
    corpus : iterable of list of (int, number) or scipy sparse matrix
        词袋语料，与训练时一致。
    id2word : mapping, optional
        词编号到词面的映射，缺省取 ``model.id2word``。

    Returns
    -------
    tuple
        ``(topic_term, doc_topic, doc_length, vocab, term_freq)``，可直接
        喂给 :func:`pylda.vis.prepare`。doc_topic 每行归一到一，空文档
        整行为零。
    """
    ttd = np.asarray(model.get_topics(), dtype=float)
    n_topics, n_terms = ttd.shape
    docs = list(corpus)

    dtd = np.zeros((len(docs), n_topics), dtype=float)
    lengths = np.zeros(len(docs), dtype=float)
    tf = np.zeros(n_terms, dtype=float)
    for i, doc in enumerate(docs):
        items = _bow_items(doc)
        for w, c in items:
            if 0 <= w < n_terms:
                tf[w] += c
            lengths[i] += c
        # 按主题编号回填，避免 get_document_topics 少返回尾项时列错位
        for t, p in model.get_document_topics(items, minimum_probability=0.0):
            dtd[i, int(t)] = p

    total = dtd.sum(axis=1, keepdims=True)
    dtd = np.divide(dtd, total, out=np.zeros_like(dtd), where=total > 0)

    words = model.id2word if id2word is None else id2word
    vocab = [str(words[i]) for i in range(n_terms)]
    return ttd, dtd, lengths, vocab, tf


def prepare_model(model, corpus, id2word=None, R=30, **kwargs):
    """从模型与语料直接得到可视化数据。

    等价于手工拼好五个矩阵再调 :func:`prepare`，参数 ``R`` 与其余关键字
    透传给 :func:`pylda.vis.prepare`。

    Returns
    -------
    PreparedData
        可交给 :func:`prepared_data_to_html` 或 :func:`display`。
    """
    ttd, dtd, lengths, vocab, tf = model_matrices(model, corpus, id2word=id2word)
    return prepare(ttd, dtd, lengths, vocab, tf, R=R, **kwargs)


def render_model(model, corpus, id2word=None, R=30, viewer='plus', lang='zh',
                 title=None, subtitle=None, **kwargs):
    """从模型与语料一步生成可视化 HTML。

    Parameters
    ----------
    model, corpus, id2word, R
        同 :func:`prepare_model`。
    viewer, lang, title, subtitle
        同 :func:`prepared_data_to_html`。
    **kwargs
        其余参数透传给 :func:`prepared_data_to_html`，如 ``style``、
        ``theme``、``views``、``visid``。

    Returns
    -------
    str
        自包含的 HTML 字符串，不依赖网络。
    """
    data = prepare_model(model, corpus, id2word=id2word, R=R)
    return prepared_data_to_html(data, viewer=viewer, lang=lang, title=title,
                                 subtitle=subtitle, **kwargs)
