# -*- coding: utf-8 -*-
"""主题数寻优。

一致性随 K 变化不单调，困惑度单调下降，两个指标单独看都会选偏：
一致性峰值常出现在语义高度重复的较大 K，困惑度则一路奖励更多主题。
这个模块只负责把两条曲线算出来并排成一张表，选哪个 K 仍由研究者
结合主题可解释性决定，pick_k 给的是机械规则，不是结论。
"""

import warnings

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


def _knee(values, tol=0.01):
    """最大距离法找拐点，返回位置下标；识别不出拐点时返回 None。

    困惑度在 K 网格上应当单调下降，出现回升说明该格没有收敛，回升点是一
    个更差的模型。若直接用原始序列量到弦的距离，回升造成的垂直偏最大，
    拐点规则会选中困惑度最高那一格，等于系统性跳过一致性峰值去挑一个更
    差的模型。这里先取最佳已见包络，把回升抹平再做距离判定。

    归一化后横轴 x 与相对收益 gain 同处 0 到 1，凸降曲线在拐点处
    gain 减 x 取最大。端点上取得最大值意味着整条曲线接近直线，拐点不
    存在，返回 None 交给调用方决定。
    """
    y = np.asarray(values, dtype=float)
    if y.size < 3 or not np.all(np.isfinite(y)):
        return None
    env = np.minimum.accumulate(y)
    span = float(env[0] - env[-1])
    if span <= tol * abs(env[0]):
        # 全程几乎不下降，收益已经用尽，没有可辨认的拐点
        return None
    x = np.linspace(0.0, 1.0, y.size)
    gain = (env[0] - env) / span
    d = gain - x
    i = int(np.argmax(d))
    if i == 0 or i == y.size - 1:
        return None
    return i


def pick_k(table, rule='coherence', tol=0.01):
    """按机械规则给出一个候选 K。

    rule 取 coherence 时取一致性最大，取 elbow 时取困惑度曲线的拐点。
    两条规则经常给出不同的 K，这正是需要人工判断的地方。

    Parameters
    ----------
    table : DataFrame
        k_scan 的输出，列含 K、perplexity、coherence。行序无关，内部按 K
        排序后再算，K 网格不连续也不影响。
    rule : {'coherence', 'elbow'}
    tol : float
        困惑度全程相对降幅低于该值时认为曲线已经水平，拐点不可辨认。

    Returns
    -------
    int
        选中的 K。拐点不可辨认时退回一致性峰值，并给出告警。
    """
    if rule not in ('coherence', 'elbow'):
        raise ValueError("rule 只接受 'coherence' 或 'elbow'，收到 %r" % (rule,))
    if table.empty:
        raise ValueError('K 表为空')
    sub = table.copy()
    sub['K'] = sub['K'].astype(int)
    sub = sub.sort_values('K', kind='mergesort')
    if rule == 'coherence':
        return int(sub.loc[sub['coherence'].astype(float).idxmax(), 'K'])

    p = sub['perplexity'].astype(float)
    sub = sub[np.isfinite(p.to_numpy())]
    if len(sub) < 3:
        raise ValueError('困惑度有效取值少于三个，无法判断拐点')
    raw = sub['perplexity'].to_numpy(dtype=float)
    if np.any(raw[1:] > raw[:-1] + tol * abs(raw[0])):
        warnings.warn('困惑度随 K 出现回升，该格模型未收敛；拐点按单调包络计算',
                      RuntimeWarning, stacklevel=2)
    i = _knee(raw, tol=tol)
    if i is None:
        warnings.warn('困惑度曲线在 K 网格上没有可辨认的内部拐点，'
                      '拐点规则退回一致性峰值；补大 passes 或加密 K 网格后再看',
                      RuntimeWarning, stacklevel=2)
        return pick_k(table, 'coherence', tol=tol)
    return int(sub['K'].iloc[i])
