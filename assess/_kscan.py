# -*- coding: utf-8 -*-
"""主题数寻优。

一致性随K变化不单调；困惑度用保留集预测值，同样不保证单调下降，
局部回升可能来自训练随机性、保留集抽样波动或模型欠收敛。这个模块把
两条曲线算出来并排成一张表，再给出可复算的机械选K规则。规则只是
决策辅助，最终K仍要结合主题词可解释性判断。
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


def pick_k(table, rule='tradeoff', tol=0.01, perplexity_weight=0.25):
    """按机械规则给出一个候选K。

    rule取coherence时取一致性最大，取elbow时取困惑度曲线拐点，取tradeoff时
    按相对遗憾加权折中一致性峰值与困惑度最低点，缺省为tradeoff。

    tradeoff规则把两个指标都写成相对各自最优值的无量纲损失。记一致性
    最大值为C_max、最小值为C_min、困惑度最小值为P_min，则

        l_C(K) = (C_max - C_K) / max(|C_max|, C_max - C_min, 1e-12)
        l_P(K) = (P_K - P_min) / P_min
        L(K) = l_C(K) + w * l_P(K)

    取L最小的K，L相同时取K较小者。w为perplexity_weight，缺省0.25，表示
    相对一致性损失按四倍于相对困惑度改善计价，一致性为主、困惑度为辅。
    例如次优K一致性低百分之一而困惑度低百分之二十时，它的L为0.01，
    最优一致性K的L为0.25w=0.0625，次优K胜出。该规则没有硬阈值，w=0
    退化为一致性最大，w越大越偏向困惑度最低；两项亏损非负，Pareto被
    支配的K不可能胜出。

    coherence与elbow规则保持旧版行为。elbow只适合收益递减形态，困惑度
    出现局部回升时按已见最优包络抹平；全程几乎不降或整体上升时拐点
    不可辨认，退回一致性峰值并告警。

    Parameters
    ----------
    table : DataFrame
        k_scan的输出，列含K、perplexity、coherence。行序无关，内部按K排序
        后再算，K网格不连续也不影响。
    rule : {'tradeoff', 'coherence', 'elbow'}
    tol : float
        仅elbow使用，困惑度全程相对降幅低于该值时认为曲线已经水平。
    perplexity_weight : float, default 0.25
        仅tradeoff使用，非负有限数。

    Returns
    -------
    int
        选中的K。elbow拐点不可辨认时退回一致性峰值并给出告警。
    """
    if rule not in ('tradeoff', 'coherence', 'elbow'):
        raise ValueError("rule只接受'tradeoff'、'coherence'或'elbow'，收到%r" % (rule,))
    if table.empty:
        raise ValueError('K表为空')
    sub = table.copy()
    sub['K'] = sub['K'].astype(int)
    sub = sub.sort_values('K', kind='mergesort')
    if rule == 'coherence':
        return int(sub.loc[sub['coherence'].astype(float).idxmax(), 'K'])
    if rule == 'tradeoff':
        weight = float(perplexity_weight)
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError('perplexity_weight需为非负有限数，收到%r' % (perplexity_weight,))
        c = sub['coherence'].astype(float).to_numpy()
        p = sub['perplexity'].astype(float).to_numpy()
        ok = np.isfinite(c) & np.isfinite(p) & (p > 0.0)
        if not np.any(ok):
            raise ValueError('一致性与困惑度没有共同有效取值，无法折中选K')
        valid = sub.loc[ok]
        cv = c[ok]
        pv = p[ok]
        c_max = float(np.max(cv))
        c_min = float(np.min(cv))
        p_min = float(np.min(pv))
        scale = max(abs(c_max), c_max - c_min, 1e-12)
        loss = (c_max - cv) / scale + weight * (pv - p_min) / p_min
        return int(valid['K'].iloc[int(np.argmin(loss))])

    p = sub['perplexity'].astype(float)
    sub = sub[np.isfinite(p.to_numpy())]
    if len(sub) < 3:
        raise ValueError('困惑度有效取值少于三个，无法判断拐点')
    raw = sub['perplexity'].to_numpy(dtype=float)
    if raw[-1] > raw[0] + tol * abs(raw[0]):
        warnings.warn('困惑度随K整体上升，收益递减假设不成立，'
                      '拐点规则退回一致性峰值；检查评估语料是否独立与模型是否收敛',
                      RuntimeWarning, stacklevel=2)
        return pick_k(table, 'coherence', tol=tol)
    if np.any(raw[1:] > raw[:-1] + tol * abs(raw[0])):
        warnings.warn('困惑度随K出现回升，拐点按已见最优包络计算；'
                      '回升格可能未收敛或来自保留集抽样波动',
                      RuntimeWarning, stacklevel=2)
    i = _knee(raw, tol=tol)
    if i is None:
        warnings.warn('困惑度曲线在K网格上没有可辨认的内部拐点，'
                      '拐点规则退回一致性峰值；补大passes或加密K网格后再看',
                      RuntimeWarning, stacklevel=2)
        return pick_k(table, 'coherence', tol=tol)
    return int(sub['K'].iloc[i])