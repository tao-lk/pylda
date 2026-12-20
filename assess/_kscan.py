# -*- coding: utf-8 -*-
"""主题数寻优。

一致性随 K 变化不单调；困惑度用保留集预测值，同样不保证单调下降，
局部回升可能来自训练随机性、保留集抽样波动或模型欠收敛。这个模块只
负责把两条曲线算出来并排成一张表，选哪个 K 仍由研究者结合主题可解释
性决定，pick_k 给的是机械规则，不是结论。
"""

import warnings

import numpy as np
import pandas as pd

from .._perplexity import predictive_perplexity


def k_scan(corpus, id2word, texts=None, ks=None, passes=20, random_state=42,
           coherence='c_v', processes=1, alpha='auto', eta='auto',
           holdout_ratio=0.2):
    """在 K 网格上训练 LDA，输出保留集预测困惑度与训练集一致性。

    每个 K 先用 ``random_state`` 把语料随机切成训练集与保留集，只用训练集
    训练模型，再用 :func:`predictive_perplexity` 在保留集上计算预测困惑度。
    这样困惑度比较的是模型对未见词的预测能力，不再包含随 K×V 增长的
    主题词先验项。若需要与旧版按完整语料评估的结果对比，把
    ``holdout_ratio`` 设为 0，此时训练与评估同语料，读数会偏乐观。

    Parameters
    ----------
    corpus : list of list of tuple
        gensim 词袋语料。
    id2word : gensim.corpora.Dictionary
        词典。
    texts : list of list of str, optional
        分词后的文本，与 corpus 一一对应。coherence 为 c_v、c_uci、c_npmi
        时必填。
    ks : iterable of int, optional
        K 网格，缺省 3 到 10。
    passes : int, default 20
        每个模型的训练轮数。K 网格上每格都要重训，passes 越大总耗时
        线性增长。
    random_state : int, default 42
        控制训练集保留集划分与每格 LDA 训练的随机种子。
    coherence : {'c_v', 'u_mass', 'c_uci', 'c_npmi'}
        一致性度量。u_mass 只需要语料与词典，其余需要 texts。
    processes : int, default 1
        c_v 的分窗并行进程数。
    alpha, eta : {'auto', 'symmetric', float} 或 ndarray
        透传给 LdaModel 的超参。
    holdout_ratio : float, default 0.2
        保留集比例，取值 0 到 1。0 表示不划分，困惑度在训练语料上计算，
        只用于诊断单个模型，不建议用于横向比较 K。

    Returns
    -------
    pandas.DataFrame
        列含 K、perplexity、coherence。perplexity 为保留集预测困惑度，
        coherence 在训练集上计算。attrs 记录度量类型、随机种子、保留集
        比例与训练集、保留集文档数。
    """
    from ..models import CoherenceModel, LdaModel

    if ks is None:
        ks = list(range(3, 11))
    ks = [int(k) for k in ks]
    if not ks:
        raise ValueError('K 网格为空')
    corpus = list(corpus)
    n_docs = len(corpus)
    if n_docs == 0:
        raise ValueError('语料为空')
    if not 0.0 <= float(holdout_ratio) < 1.0:
        raise ValueError('holdout_ratio 需在 0 到 1 之间，收到 %r' % (holdout_ratio,))

    needs_texts = coherence in ('c_v', 'c_uci', 'c_npmi')
    if needs_texts and texts is None:
        raise ValueError('coherence=%r 需要 texts' % coherence)
    if texts is not None:
        texts = list(texts)
        if len(texts) != n_docs:
            raise ValueError('texts 与 corpus 长度不一致：%d 对 %d' % (len(texts), n_docs))

    if holdout_ratio > 0:
        if n_docs < 2:
            raise ValueError('保留集划分至少需要 2 篇文档')
        n_test = int(round(n_docs * holdout_ratio))
        n_test = min(max(n_test, 1), n_docs - 1)
        perm = np.random.RandomState(random_state).permutation(n_docs)
        # 排序后保持原始文档顺序，训练过程不因划分打乱语料
        train_idx = np.sort(perm[n_test:])
        test_idx = np.sort(perm[:n_test])
    else:
        train_idx = np.arange(n_docs)
        test_idx = np.arange(n_docs)

    train_corpus = [corpus[i] for i in train_idx]
    test_corpus = [corpus[i] for i in test_idx]
    train_texts = [texts[i] for i in train_idx] if texts is not None else None

    rows = []
    for k in ks:
        model = LdaModel(corpus=train_corpus, id2word=id2word, num_topics=k,
                         passes=passes, random_state=random_state,
                         alpha=alpha, eta=eta)
        score_perplexity = predictive_perplexity(model, test_corpus)

        kwargs = {'model': model, 'dictionary': id2word, 'coherence': coherence}
        if needs_texts:
            kwargs['texts'] = train_texts
        else:
            kwargs['corpus'] = train_corpus
        if coherence == 'c_v':
            kwargs['processes'] = processes
        score = float(CoherenceModel(**kwargs).get_coherence())
        rows.append({'K': k, 'perplexity': score_perplexity, 'coherence': score})

    table = pd.DataFrame(rows)
    table.attrs['coherence'] = coherence
    table.attrs['random_state'] = random_state
    table.attrs['passes'] = passes
    table.attrs['holdout_ratio'] = float(holdout_ratio)
    table.attrs['n_train'] = int(len(train_idx))
    table.attrs['n_test'] = int(len(test_idx))
    table.attrs['perplexity_metric'] = 'predictive'
    return table


def _knee(values, tol=0.01):
    """最大距离法找拐点，返回位置下标；识别不出拐点时返回 None。

    只看最佳已见包络而不是原始序列：局部回升是更差的模型，不能当拐点。
    需要说明，拐点规则隐含收益递减的形态假设，只适合作为机械参考；
    若困惑度整体不降，包络跨度不足，返回 None 交给调用方退回一致性。

    归一化后横轴 x 与相对收益 gain 同处 0 到 1，凸降曲线在拐点处
    gain 减 x 取最大。端点上取得最大值意味着整条曲线接近直线，拐点不
    存在，返回 None。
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
    两条规则经常给出不同的 K，这正是需要人工判断的地方。elbow 规则只
    适合收益递减的曲线：困惑度在 K 网格上出现局部回升时按已见最优包络
    抹平；全程几乎不降或整体上升时拐点不可辨认，退回一致性峰值并告警。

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
    if raw[-1] > raw[0] + tol * abs(raw[0]):
        warnings.warn('困惑度随 K 整体上升，收益递减假设不成立，'
                      '拐点规则退回一致性峰值；检查评估语料是否独立与模型是否收敛',
                      RuntimeWarning, stacklevel=2)
        return pick_k(table, 'coherence', tol=tol)
    if np.any(raw[1:] > raw[:-1] + tol * abs(raw[0])):
        warnings.warn('困惑度随 K 出现回升，拐点按已见最优包络计算；'
                      '回升格可能未收敛或来自保留集抽样波动',
                      RuntimeWarning, stacklevel=2)
    i = _knee(raw, tol=tol)
    if i is None:
        warnings.warn('困惑度曲线在 K 网格上没有可辨认的内部拐点，'
                      '拐点规则退回一致性峰值；补大 passes 或加密 K 网格后再看',
                      RuntimeWarning, stacklevel=2)
        return pick_k(table, 'coherence', tol=tol)
    return int(sub['K'].iloc[i])