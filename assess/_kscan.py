# -*- coding: utf-8 -*-
"""主题数寻优。

一致性随 K 变化不单调，困惑度单调下降，两个指标单独看都会选偏：
一致性峰值常出现在语义高度重复的较大 K，困惑度则一路奖励更多主题。
这个模块只负责把两条曲线算出来并排成一张表，选哪个 K 仍由研究者
结合主题可解释性决定，pick_k 给的是机械规则，不是结论。
"""

import numpy as np
import pandas as pd


def k_scan(corpus, id2word, texts=None, ks=None, passes=20, random_state=42,
           coherence='c_v', processes=1, alpha='auto', eta='auto'):
    """在 K 网格上训练 LDA，输出困惑度与一致性。

    Parameters
    ----------
    corpus : list of list of tuple
        gensim 词袋语料。
    id2word : gensim.corpora.Dictionary
        词典。
    texts : list of list of str, optional
        分词后的文本。coherence 为 c_v、c_uci、c_npmi 时必填。
    ks : iterable of int, optional
        K 网格，缺省 3 到 10。
    passes : int, default 20
        每个模型的训练轮数。K 网格上每格都要重训，passes 越大总耗时
        线性增长。
    coherence : {'c_v', 'u_mass', 'c_uci', 'c_npmi'}
        一致性度量。u_mass 只需要语料与词典，其余需要 texts。
    processes : int, default 1
        c_v 的分窗并行进程数。

    Returns
    -------
    pandas.DataFrame
        列含 K、perplexity、coherence。attrs 记录度量类型与随机种子。
    """
    from ..models import CoherenceModel, LdaModel

    if ks is None:
        ks = list(range(3, 11))
    ks = [int(k) for k in ks]
    if not ks:
        raise ValueError('K 网格为空')
    if len(corpus) == 0:
        raise ValueError('语料为空')

    needs_texts = coherence in ('c_v', 'c_uci', 'c_npmi')
    if needs_texts and texts is None:
        raise ValueError('coherence=%r 需要 texts' % coherence)

    rows = []
    for k in ks:
        model = LdaModel(corpus=corpus, id2word=id2word, num_topics=k,
                         passes=passes, random_state=random_state,
                         alpha=alpha, eta=eta)
        try:
            # log_perplexity 返回每词对数似然下界，本身是负数，
            # 困惑度是它的负指数
            perplexity = float(np.exp(-model.log_perplexity(corpus)))
        except Exception:
            perplexity = np.nan

        kwargs = {'model': model, 'dictionary': id2word, 'coherence': coherence}
        if needs_texts:
            kwargs['texts'] = texts
        else:
            kwargs['corpus'] = corpus
        if coherence == 'c_v':
            kwargs['processes'] = processes
        score = float(CoherenceModel(**kwargs).get_coherence())
        rows.append({'K': k, 'perplexity': perplexity, 'coherence': score})

    table = pd.DataFrame(rows)
    table.attrs['coherence'] = coherence
    table.attrs['random_state'] = random_state
    table.attrs['passes'] = passes
    return table


def _knee(values):
    """最大距离法找拐点，返回索引。"""
    y = np.asarray(values, dtype=float)
    if len(y) < 3:
        return int(np.argmin(y)) if len(y) else 0
    x = np.arange(len(y), dtype=float)
    x = (x - x.min()) / (x.max() - x.min() or 1.0)
    y = (y - y.min()) / (y.max() - y.min() or 1.0)
    # 直线从首点到末点，取到该直线距离最大的点
    dx, dy = x[-1] - x[0], y[-1] - y[0]
    norm = np.hypot(dx, dy) or 1.0
    dist = np.abs(dy * (x - x[0]) - dx * (y - y[0])) / norm
    return int(np.argmax(dist))


def pick_k(table, rule='coherence'):
    """按机械规则给出一个候选 K。

    rule 取 coherence 时取一致性最大，取 elbow 时取困惑度曲线的拐点。
    两种规则经常给出不同的 K，这正是需要人工判断的地方。
    """
    if rule not in ('coherence', 'elbow'):
        raise ValueError("rule 只接受 'coherence' 或 'elbow'，收到 %r" % (rule,))
    if table.empty:
        raise ValueError('K 表为空')
    if rule == 'coherence':
        idx = int(table['coherence'].astype(float).idxmax())
    else:
        idx = int(table.index[_knee(table['perplexity'].to_numpy())])
    return int(table.loc[idx, 'K'])
