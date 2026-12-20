# -*- coding: utf-8 -*-
"""困惑度换算与预测困惑度。

``log_perplexity`` 返回的是含主题词 β 先验项与文档主题 θ 变分项的每词 ELBO 下界，
记作 b，按自然对数底换算为 exp(-b)。它适合监控同一个模型的收敛，不适合比较不同 K
的预测能力。跨模型比较使用 ``predictive_perplexity``，只按固定 β 与推断得到的 θ
计算保留集词概率的几何平均倒数。
"""

import math
from numbers import Integral

import numpy as np

__all__ = ['from_log_bound', 'perplexity', 'predictive_perplexity']

_PREDICTIVE_BATCH_SIZE = 128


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
    """由模型逐词对数似然 ELBO 下界计算变分困惑度。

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
        以自然对数底换算的变分困惑度 exp(-bound)，全程使用双精度浮点。
        下界为负无穷时返回 inf，为正无穷时返回 0.0，为 NaN 时返回 NaN，
        与直接计算 exp(-bound) 的极限一致，不抛异常。

    Notes
    -----
    ``log_perplexity`` 的 bound 还包含由主题词后验 λ 决定的 β 先验与变分熵项，
    该部分与评估文档无关，随主题数 K 与词表大小 V 增长。因此该函数返回的是含
    复杂度惩罚的变分下界困惑度，不是每词预测概率的几何平均倒数。比较不同 K
    的预测能力请用 :func:`predictive_perplexity`。
    """
    if total_docs is None:
        bound = model.log_perplexity(corpus)
    else:
        bound = model.log_perplexity(corpus, total_docs=total_docs)
    return from_log_bound(bound)


def _topic_matrix(model):
    getter = getattr(model, 'get_topics', None)
    if not callable(getter):
        raise TypeError('模型需实现 get_topics 才能计算预测困惑度')
    beta = np.asarray(getter(), dtype=np.float64)
    if beta.ndim != 2 or beta.shape[0] == 0 or beta.shape[1] == 0:
        raise ValueError('主题词矩阵必须是行数与列数都大于零的二维矩阵')
    if not np.all(np.isfinite(beta)):
        raise ValueError('主题词矩阵包含 NaN 或无穷值')
    if np.any(beta < 0):
        raise ValueError('主题词矩阵不能包含负概率')
    row_sums = beta.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError('存在概率和为零的主题行')
    return beta / row_sums


def _clean_document(doc, num_terms):
    counts = {}
    for item in doc:
        try:
            term, weight = item
        except (TypeError, ValueError):
            raise ValueError('词袋项必须是二元组，包含词编号与权重')
        if isinstance(term, (bool, np.bool_)) or not isinstance(term, Integral):
            raise TypeError('词编号必须是整数，收到 %r' % (term,))
        term = int(term)
        if term < 0 or term >= num_terms:
            raise ValueError('词编号 %d 超出模型词表范围 0 到 %d' % (term, num_terms - 1))
        try:
            weight = float(weight)
        except (TypeError, ValueError):
            raise ValueError('词权重必须是有限非负实数，收到 %r' % (weight,))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError('词权重必须是有限非负实数，收到 %r' % (weight,))
        if weight == 0:
            continue
        counts[term] = counts.get(term, 0.0) + weight
    if not counts:
        return []
    return [(term, counts[term]) for term in sorted(counts)]


def _normalize_theta(gamma, num_docs, num_topics):
    gamma = np.asarray(gamma, dtype=np.float64)
    if gamma.ndim == 1 and num_docs == 1 and gamma.size == num_topics:
        gamma = gamma.reshape(1, num_topics)
    if gamma.shape != (num_docs, num_topics):
        raise ValueError(
            '主题分布矩阵形状应为 %d 行 %d 列，收到 %r'
            % (num_docs, num_topics, gamma.shape)
        )
    if not np.all(np.isfinite(gamma)):
        raise ValueError('文档主题分布包含 NaN 或无穷值')
    if np.any(gamma < 0):
        raise ValueError('文档主题分布不能包含负值')
    row_sums = gamma.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError('存在主题权重和为零的文档')
    return gamma / row_sums


def _infer_theta_batch(model, docs, num_topics):
    infer = getattr(model, 'inference', None)
    if callable(infer):
        result = infer(docs)
        gamma = result[0] if isinstance(result, tuple) else result
        return _normalize_theta(gamma, len(docs), num_topics)

    get_document_topics = getattr(model, 'get_document_topics', None)
    if not callable(get_document_topics):
        raise TypeError('模型需实现 inference 或 get_document_topics 才能推断文档主题分布')
    rows = []
    for doc in docs:
        try:
            items = get_document_topics(doc, minimum_probability=0.0)
        except TypeError:
            items = get_document_topics(doc)
        theta = np.zeros(num_topics, dtype=np.float64)
        for item in items:
            try:
                topic_id, prob = item
            except (TypeError, ValueError):
                raise ValueError('get_document_topics 的每项必须是主题编号与概率二元组')
            if isinstance(topic_id, (bool, np.bool_)) or not isinstance(topic_id, Integral):
                raise TypeError('主题编号必须是整数，收到 %r' % (topic_id,))
            topic_id = int(topic_id)
            if topic_id < 0 or topic_id >= num_topics:
                raise ValueError('主题编号 %d 超出模型主题范围' % topic_id)
            try:
                prob = float(prob)
            except (TypeError, ValueError):
                raise ValueError('主题概率必须是有限非负实数，收到 %r' % (prob,))
            if not math.isfinite(prob) or prob < 0:
                raise ValueError('主题概率必须是有限非负实数，收到 %r' % (prob,))
            theta[topic_id] += prob
        rows.append(theta)
    theta = np.vstack(rows)
    return _normalize_theta(theta, len(docs), num_topics)


def _logsumexp_columns(values):
    maxima = np.max(values, axis=0)
    out = np.full(maxima.shape, -np.inf, dtype=np.float64)
    finite = np.isfinite(maxima)
    if np.any(finite):
        scaled = values[:, finite] - maxima[finite]
        out[finite] = maxima[finite] + np.log(np.sum(np.exp(scaled), axis=0))
    return out


def _score_batch(model, docs, log_beta):
    num_topics = log_beta.shape[0]
    theta = _infer_theta_batch(model, docs, num_topics)
    batch_loglik = 0.0
    batch_words = 0.0
    for doc, theta_d in zip(docs, theta):
        ids = np.fromiter((term for term, _ in doc), dtype=np.intp, count=len(doc))
        counts = np.fromiter((weight for _, weight in doc), dtype=np.float64, count=len(doc))
        log_theta = np.full(num_topics, -np.inf, dtype=np.float64)
        positive = theta_d > 0
        log_theta[positive] = np.log(theta_d[positive])
        log_pred = _logsumexp_columns(log_theta[:, None] + log_beta[:, ids])
        batch_loglik += float(np.dot(counts, log_pred))
        batch_words += float(counts.sum())
    return batch_loglik, batch_words


def _save_random_state(model):
    rng = getattr(model, 'random_state', None)
    if rng is None:
        return None, None
    get_state = getattr(rng, 'get_state', None)
    if not callable(get_state):
        return None, None
    try:
        return rng, get_state()
    except Exception:
        return None, None


def _restore_random_state(rng, state):
    if rng is None or state is None:
        return
    set_state = getattr(rng, 'set_state', None)
    if callable(set_state):
        try:
            set_state(state)
        except Exception:
            pass


def predictive_perplexity(model, corpus, batch_size=_PREDICTIVE_BATCH_SIZE):
    """计算固定模型在给定语料上的预测困惑度。

    对每篇文档先用模型推断主题分布 θ_d，再固定训练后的主题词分布 β，按

    .. math::
        \\mathrm{PPL} = \\exp\\left[
            -\\frac{\\sum_d\\sum_w n_{dw}\\log\\sum_k\\theta_{dk}\\beta_{kw}}
            {\\sum_d\\sum_w n_{dw}}
        \\right]

    计算。该口径不使用 ``log_perplexity`` 中的 β 先验熵项与 θ 变分 KL 项，
    因此可以横向比较不同 K、不同训练轮数的模型，前提是评估语料、词典与
    预处理完全一致。

    Parameters
    ----------
    model : object
        训练完成的主题模型，需实现 ``get_topics``，并实现 ``inference`` 或
        ``get_document_topics``。支持 :class:`pylda.models.LdaModel`、
        :class:`pylda.models.LdaMulticore` 与已生成经典表示的
        :class:`pylda.models.EnsembleLda`。
    corpus : iterable of list of (int, float)
        gensim 词袋语料，词编号必须使用训练模型的词典。可为生成器，函数按批流式处理。
    batch_size : int, default 128
        每次送入模型推断主题分布的文档数。只影响速度与内存，不影响数学口径。

    Returns
    -------
    float
        预测困惑度，双精度返回。若某个正权重词在全部主题上的 β 都为零，
        该词预测概率为零，结果返回 inf。

    Raises
    ------
    TypeError
        模型缺少所需方法，词编号或主题编号不是整数。
    ValueError
        语料为空，全部文档为空或权重全为零，词编号越界，权重为负或非有限值，
        主题词矩阵非法，文档主题分布非法，或两者主题数不一致。

    Notes
    -----
    完整建模中的常见情况与口径如下。

    - 本函数只做评估，不拆分数据，也不更新模型。用于选 K 或报告泛化能力时，
      必须传入独立保留集。传入训练集得到的是训练困惑度，会偏乐观，不能当泛化指标。
    - 保留集必须用训练词典编码，不能更新词典。OOV 词应在编码前丢弃或用固定规则处理，
      不同模型必须使用同一套 OOV 规则，并报告保留集的词覆盖率。函数只接收整数词编号，
      无法识别用错词典造成的编号错位。
    - β 矩阵按行检查非负、有限且行和为正，并显式归一化为概率分布。允许行内存在零，
      不额外加平滑；正权重词在所有主题上概率为零时返回 inf。
    - 零权重词项直接跳过，重复词编号先合并权重，空文档跳过且不参与词数分母。
      语料整体为空或没有任何正权重词时抛 ValueError，避免用 0 除或返回伪结果。
    - θ 优先由 ``model.inference`` 得到并归一化，批量推断；模型没有 ``inference`` 时
      退回 ``get_document_topics`` 并补齐未返回主题。主题数必须与 β 行数一致，
      EnsembleLda 需先调用 ``generate_gensim_representation``。
    - 模型推断时主题数不足、γ 含非有限值、负值或行和不为正时抛 ValueError，
      不静默修补。``model.iterations`` 与 ``gamma_threshold`` 影响 θ 推断精度，
      被比较的模型应使用一致的推断设置，并确保充分收敛。
    - pylda 模型推断会消耗 ``model.random_state`` 的随机初值。函数在开始前保存
      RandomState 状态并在结束或异常时恢复，重复评估不改变调用方随机序列；
      外部自定义模型若使用别的随机源，需要自行固定种子。
    - β 与 θ 的计算统一提升到 float64，累加也用 float64。模型训练 dtype 为 float32 时，
      底数精度仍受训练精度限制，小于训练精度的差异不能当作稳定结论。
    - 不同 K 的预测困惑度只有在同一保留集词袋、同一词典、同一分词与停用词处理、
      同一 OOV 策略下才可比。换词典、换语料或换预处理后绝对值不可比。
    - 预测困惑度只衡量词预测能力，不衡量主题可解释性。选 K 时还要结合一致性、
      主题词可读性、主题区分度与业务解释，不能只看困惑度最低值。
    - 固定随机种子做多次重训时，应报告多次模型在固定保留集上的均值与波动；
      模型选择阶段可用验证集，最终结论再在未参与选择的测试集上报告一次。
    """
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, Integral) or batch_size <= 0:
        raise ValueError('batch_size 必须是正整数')
    batch_size = int(batch_size)

    beta = _topic_matrix(model)
    num_topics, num_terms = beta.shape
    log_beta = np.full(beta.shape, -np.inf, dtype=np.float64)
    positive = beta > 0
    log_beta[positive] = np.log(beta[positive])

    rng, rng_state = _save_random_state(model)
    total_loglik = 0.0
    total_words = 0.0
    saw_corpus = False
    batch = []
    try:
        for doc in corpus:
            saw_corpus = True
            cleaned = _clean_document(doc, num_terms)
            if not cleaned:
                continue
            batch.append(cleaned)
            if len(batch) >= batch_size:
                batch_loglik, batch_words = _score_batch(model, batch, log_beta)
                total_loglik += batch_loglik
                total_words += batch_words
                batch = []
        if batch:
            batch_loglik, batch_words = _score_batch(model, batch, log_beta)
            total_loglik += batch_loglik
            total_words += batch_words
    finally:
        _restore_random_state(rng, rng_state)

    if not saw_corpus:
        raise ValueError('评估语料为空')
    if total_words <= 0:
        raise ValueError('评估语料没有正权重词')
    if np.isneginf(total_loglik):
        return float('inf')
    if not math.isfinite(total_loglik):
        raise ValueError('预测对数似然包含 NaN 或正无穷，无法计算困惑度')
    mean_loglik = total_loglik / total_words
    return from_log_bound(mean_loglik)