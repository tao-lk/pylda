# -*- coding: utf-8 -*-
"""Beyond the bubble map: similarity, clustering, UMAP document map, topic flow and co-occurrence.

All functions return plain lists / dicts so the payload can be JSON-dumped straight into
the viewer. Nothing here touches pyLDAvis numerics: the inputs are the same
``topic_term_dists`` / ``doc_topic_dists`` arrays that :func:`pylda.vis.prepare` consumes.
"""
import numpy as np
from scipy.cluster import hierarchy
from scipy.spatial.distance import jensenshannon

__all__ = ["prepare_views"]

MAX_PAIR_DOC_LEN = 400


def _topic_distance(topic_term_dists):
    """JS distance between topic-term distributions, K x K, diagonal zero."""
    P = np.asarray(topic_term_dists, dtype="float64")
    k = P.shape[0]
    d = np.zeros((k, k), dtype="float64")
    for i in range(k):
        for j in range(i + 1, k):
            v = float(jensenshannon(P[i], P[j]))
            d[i, j] = d[j, i] = v
    return d


def _cluster(distance):
    """Average-linkage tree, returned as normalised polyline segments plus leaf order."""
    k = distance.shape[0]
    if k < 2:
        return {"segments": [], "leaves": list(range(k)), "heights": []}
    from scipy.spatial.distance import squareform

    condensed = squareform(distance, checks=False)
    link = hierarchy.linkage(condensed, method="average")
    tree = hierarchy.dendrogram(link, no_plot=True)
    max_h = float(link[:, 2].max()) or 1.0
    icoord = tree["icoord"]
    dcoord = tree["dcoord"]
    segments = []
    for xs, ys in zip(icoord, dcoord):
        # icoord 每条折线是 4 个点：左竖、左横、右横、右竖；除以 10k 换成叶子宽度上的比例
        # 第五个字段记该簇最左叶子的序号，前端据此取主题配色，分支才不会清一色
        leaf_lo = int(float(xs[0]) // 10)
        for a in range(3):
            segments.append([round(xs[a] / (10.0 * k), 4), round(ys[a] / max_h, 4),
                             round(xs[a + 1] / (10.0 * k), 4), round(ys[a + 1] / max_h, 4),
                             leaf_lo])
    leaves = [int(v) for v in tree["leaves"]]
    return {"segments": segments, "leaves": leaves,
            "heights": [float(v) / max_h for v in link[:, 2]]}


def _doc_map(doc_topic_dists, max_docs, random_state):
    """UMAP embedding of the document-topic simplex, subsampled for speed."""
    from pylda.umap import UMAP

    dt = np.asarray(doc_topic_dists, dtype="float64")
    n = dt.shape[0]
    rng = np.random.RandomState(random_state)
    if max_docs and n > max_docs:
        keep = np.sort(rng.choice(n, max_docs, replace=False))
        dt_sub = dt[keep]
    else:
        keep = np.arange(n)
        dt_sub = dt
    if dt_sub.shape[0] < 8 or dt_sub.shape[1] < 2:
        return {"x": [], "y": [], "topic": [], "conf": [], "index": [], "total": int(n)}
    nn = int(max(2, min(15, dt_sub.shape[0] - 1)))
    emb = UMAP(n_neighbors=nn, min_dist=0.12, random_state=random_state,
               n_jobs=1, compatibility_layout=True).fit_transform(dt_sub)
    dom = dt_sub.argmax(axis=1)
    conf = dt_sub.max(axis=1)
    return {"x": emb[:, 0].round(4).tolist(), "y": emb[:, 1].round(4).tolist(),
            "topic": dom.tolist(), "conf": conf.round(3).tolist(),
            "index": keep.tolist(), "total": int(n)}


def _topic_word_table(model, top_n=60):
    """主题-词概率表与词表，只保留每个主题概率最高的 top_n 个词。

    全词表上算相似度会被长尾拉平：LDA 每个主题都有上万个小概率词，
    两两的 Bhattacharyya 系数会挤在 0.7 以上，分不出是不是同一个主题。
    截到核心词再归一，比的是主题真正在讲什么。
    """
    tt = np.asarray(model.get_topics(), dtype="float64")
    words = [str(model.id2word[i]) for i in range(len(model.id2word))]
    if top_n and top_n < tt.shape[1]:
        idx = np.argpartition(-tt, top_n - 1, axis=1)[:, :top_n]
        mask = np.zeros(tt.shape, dtype=bool)
        np.put_along_axis(mask, idx, True, axis=1)
        tt = np.where(mask, tt, 0.0)
    tt = tt / np.clip(tt.sum(axis=1, keepdims=True), 1e-12, None)
    return words, tt


def _topic_similarity(left_words, left_tt, right_words, right_tt):
    """两套主题高频词分布的余弦相似度，词表取并集，缺失词按 0 计。

    在全词表上算 Bhattacharyya 会被长尾拉平：每个主题都有一万个小概率词，
    两两系数挤在 0.7 以上，分不出同不同主题。截到核心词再算余弦，比的是
    两个主题共同在意的高概率词。两个模型的词表通常不同，先映射到并集。
    """
    index = {}
    for w in left_words:
        index.setdefault(w, len(index))
    for w in right_words:
        index.setdefault(w, len(index))
    a = np.zeros((left_tt.shape[0], len(index)))
    b = np.zeros((right_tt.shape[0], len(index)))
    for i, w in enumerate(left_words):
        a[:, index[w]] = left_tt[:, i]
    for i, w in enumerate(right_words):
        b[:, index[w]] = right_tt[:, i]
    a = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    b = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
    return a @ b.T


def _stage_share(model, corpus, k):
    """用阶段语料推断主题平均占比，没有语料时退化为等分。"""
    acc = np.zeros(k)
    n = 0
    if corpus is not None:
        for dist in model.get_document_topics(corpus, minimum_probability=0.0):
            for tid, p in dist:
                if 0 <= int(tid) < k:
                    acc[int(tid)] += float(p)
            n += 1
    if n:
        acc /= n
    else:
        acc[:] = 1.0 / max(k, 1)
    return acc


def topic_flow(stage_models, stage_corpora=None, stage_shares=None, labels=None,
               threshold=0.35, min_band=0.002):
    """Alias topics across stages and build the payload of the evolution canvas.

    Each stage owns its own model, so topic ids mean nothing across stages.
    Topics are matched by the cosine similarity of their top 60 terms; on the
    full vocabulary the long tail flattens every pair towards the same value
    and the match tells nothing. A pair at or above ``threshold`` gets a
    ribbon, the rest become deaths and births. One topic may link to several
    topics in the next stage, which is how splits and merges show up.

    ``stage_corpora`` gives each stage's corpus for the share estimate;
    ``stage_shares`` overrides it with an explicit per-stage share vector.
    Returns None when no stage model is supplied.
    """
    n = len(stage_models)
    if not n:
        return None
    tables = [_topic_word_table(m) for m in stage_models]
    shares = []
    for t, (_, tt) in enumerate(tables):
        k = tt.shape[0]
        if stage_shares is not None and t < len(stage_shares):
            s = np.asarray(stage_shares[t], dtype="float64").ravel()
            if s.size != k:
                raise ValueError("stage_shares[%d] 长度 %d，模型主题数 %d" % (t, s.size, k))
            s = np.clip(s, 0.0, None)
        else:
            corpus = None if stage_corpora is None or t >= len(stage_corpora) else stage_corpora[t]
            s = _stage_share(stage_models[t], corpus, k)
        shares.append(s / (s.sum() or 1.0))

    links = []
    for t in range(n - 1):
        sim = _topic_similarity(tables[t][0], tables[t][1], tables[t + 1][0], tables[t + 1][1])
        row_best = sim.max(axis=1)
        col_best = sim.max(axis=0)
        for i in range(sim.shape[0]):
            row = sim[i]
            row_total = float(row.sum())
            for j in range(sim.shape[1]):
                s = float(row[j])
                # 绝对下限之外再加一条相对线：离两侧最好匹配太远的边是顺手连上的噪声
                if s < threshold or s < 0.85 * max(row_best[i], col_best[j]):
                    continue
                # 两侧各自按相似度分走自己的占比，取较小的一份，保证带子不撑出节点
                out_w = shares[t][i] * s / row_total if row_total > 0 else 0.0
                col_total = float(sim[:, j].sum())
                in_w = shares[t + 1][j] * s / col_total if col_total > 0 else 0.0
                w = min(out_w, in_w)
                if w < min_band:
                    continue
                links.append([t, int(i), int(j), round(float(w), 5), round(s, 3)])

    # 位置：首列按占比降序，后续列按父节点位置的加权重心排序，减少交叉
    order = [list(np.argsort(-shares[0]))]
    pos_of = {(0, tp): p for p, tp in enumerate(order[0])}
    for t in range(1, n):
        k = len(shares[t])
        acc = np.zeros(k)
        wsum = np.zeros(k)
        for a in links:
            if a[0] == t - 1:
                acc[a[2]] += pos_of[(t - 1, a[1])] * a[3]
                wsum[a[2]] += a[3]
        has = wsum > 0
        bary = np.where(has, acc / np.where(has, wsum, 1.0), 0.0)
        seq = sorted(range(k), key=lambda j: (0 if has[j] else 1, bary[j], -shares[t][j]))
        order.append(seq)
        for p, tp in enumerate(seq):
            pos_of[(t, tp)] = p

    # 颜色沿最强入边继承，新生主题取一个新编号，同一条演化链颜色一致
    color = {}
    nxt = 0
    for tp in order[0]:
        color[(0, tp)] = nxt
        nxt += 1
    for t in range(1, n):
        best = {}
        for a in links:
            if a[0] == t - 1 and (a[2] not in best or a[3] > best[a[2]][0]):
                best[a[2]] = (a[3], a[1])
        for tp in order[t]:
            if tp in best:
                color[(t, tp)] = color[(t - 1, best[tp][1])]
            else:
                color[(t, tp)] = nxt
                nxt += 1

    nodes = []
    for t in range(n):
        nodes.append([{"t": int(tp), "s": round(float(shares[t][tp]), 4),
                       "c": int(color[(t, tp)]), "p": int(pos_of[(t, tp)])}
                      for tp in order[t]])
    out_links = [[a[0], pos_of[(a[0], a[1])], pos_of[(a[0] + 1, a[2])], a[3], a[4]]
                 for a in links]
    born = [[t, pos_of[(t, tp)]] for t in range(1, n) for tp in order[t]
            if not any(a[0] == t - 1 and a[2] == tp for a in links)]
    died = [[t, pos_of[(t, tp)]] for t in range(0, n - 1) for tp in order[t]
            if not any(a[0] == t and a[1] == tp for a in links)]
    counts = None
    if stage_corpora is not None:
        counts = [len(c) if c is not None else None for c in stage_corpora]
    return {"slices": labels or ["第 %d 段" % (i + 1) for i in range(n)],
            "counts": counts,
            "nodes": nodes,
            "links": out_links,
            "born": born,
            "died": died,
            "threshold": float(threshold),
            "topicCounts": [len(s) for s in shares],
            "mode": "aligned"}


def _doc_tokens(doc, id2word=None):
    """语料可能是词列表，也可能是 gensim 的 BoW，这里统一成词列表。"""
    if not doc:
        return []
    first = doc[0]
    if isinstance(first, tuple):
        if id2word is None:
            return []
        out = []
        for wid, cnt in doc:
            out.extend([str(id2word[wid])] * min(int(cnt), 5))
        return out
    return list(doc)


def _cooccurrence(corpus, keep_terms, min_count=4, max_docs=None, id2word=None):
    """Count co-occurrence of the selected terms inside documents."""
    pos = {t: i for i, t in enumerate(keep_terms)}
    counts = np.zeros((len(keep_terms), len(keep_terms)), dtype="int32")
    seen = 0
    for doc in corpus:
        if max_docs and seen >= max_docs:
            break
        seen += 1
        toks = _doc_tokens(doc, id2word)
        if not toks:
            continue
        hits = sorted({pos[t] for t in toks if t in pos})
        if len(hits) < 2:
            continue
        hits = hits[:MAX_PAIR_DOC_LEN]
        for a in range(len(hits)):
            ia = hits[a]
            counts[ia, ia] += 1
            for b in range(a + 1, len(hits)):
                counts[ia, hits[b]] += 1
                counts[hits[b], ia] += 1
    edges = []
    for a in range(len(keep_terms)):
        for b in range(a + 1, len(keep_terms)):
            w = int(counts[a, b])
            if w >= min_count:
                edges.append([a, b, w])
    return edges


def _layout(n_nodes, edges, random_state=42, iters=420):
    """Fruchterman-Reingold on a circle seed, deterministic, for up to ~60 nodes.

    从圆周起步而不是随机撒点：纯随机初值在节点少、边稀疏时会有一半节点叠在中心。
    收尾按 2% 与 98% 分位裁剪再用一次线性映射，避免个别飞点把其余节点压成一小坨。
    """
    rng = np.random.RandomState(random_state)
    if n_nodes == 0:
        return []
    if n_nodes == 1:
        return [[0.0, 0.0]]
    ang = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False)
    pos = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    pos += rng.uniform(-0.02, 0.02, size=pos.shape)
    adj = np.zeros((n_nodes, n_nodes))
    for a, b, w in edges:
        adj[a, b] = adj[b, a] = w
    k = 2.4
    for it in range(iters):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((delta ** 2).sum(axis=2)) + 1e-6
        np.fill_diagonal(dist, 1.0)
        rep = k * k / dist
        attr = np.sqrt(adj) * dist / k
        np.fill_diagonal(rep, 0.0)
        disp = (delta * (rep - attr)[:, :, None]).sum(axis=1)
        length = np.sqrt((disp ** 2).sum(axis=1)) + 1e-6
        temp = 0.16 * (1.0 - it / float(iters)) + 0.01
        pos += disp / length[:, None] * np.minimum(length, temp * n_nodes ** 0.25)[:, None]
    lo = np.percentile(pos, 2, axis=0)
    hi = np.percentile(pos, 98, axis=0)
    span = np.where((hi - lo) > 1e-9, hi - lo, 1.0)
    pos = np.clip((pos - lo) / span, 0.0, 1.0) * 2 - 1
    return pos.round(4).tolist()


def _network(topic_term_dists, vocab, term_frequency, corpus, top_terms, min_cooccur,
             random_state, id2word=None):
    freq = np.asarray(term_frequency, dtype="float64")
    order = np.argsort(-freq)[:top_terms]
    keep = [str(vocab[i]) for i in order]
    edges = _cooccurrence(corpus, keep, min_count=min_cooccur, id2word=id2word)
    pos = _layout(len(keep), edges, random_state=random_state)
    tt = np.asarray(topic_term_dists, dtype="float64")
    nodes = []
    for i, term in enumerate(keep):
        col = int(tt[:, order[i]].argmax())
        nodes.append({"t": term, "f": int(freq[order[i]]), "k": col,
                      "x": pos[i][0] if pos else 0.0, "y": pos[i][1] if pos else 0.0})
    max_w = max([e[2] for e in edges], default=1)
    edges = [[a, b, round(w / float(max_w), 3)] for a, b, w in edges]
    return {"nodes": nodes, "edges": edges, "docs": int(len(corpus))}


def _cloud(topic_term_dists, vocab, terms=60):
    """每个主题取概率最高的若干词，权重就是该词在主题内的概率。"""
    tt = np.asarray(topic_term_dists, dtype="float64")
    out = []
    for row in tt:
        idx = np.argsort(-row)[:terms]
        out.append([{"t": str(vocab[i]), "w": round(float(row[i]), 6)}
                    for i in idx if row[i] > 0])
    return {"topics": out, "terms": int(terms)}


def _topic_flow_single(doc_topic_dists, time_slices=None, n_slices=4):
    """一个模型跑全语料，再按段统计各主题平均占比。

    主题身份由模型固定，所以没有生灭。这条口径回答的是"同一组主题的强度怎么变"，
    比按段分训稳，但看不到主题内容与结构的演化。页面把它画成连续色带河流，带宽就是
    该主题在该段的占比；links 仍一并返回，供外部按原来的平行带自绘。
    """
    dt = np.asarray(doc_topic_dists, dtype="float64")
    n, k = dt.shape
    if time_slices is None:
        edges = np.linspace(0, n, n_slices + 1).astype(int)
        labels = ["第 %d 段" % (i + 1) for i in range(n_slices)]
        groups = [np.arange(edges[i], edges[i + 1]) for i in range(n_slices)]
    else:
        arr = np.asarray(time_slices)
        order = list(dict.fromkeys(list(arr)))
        labels = [str(v) for v in order]
        groups = [np.where(arr == v)[0] for v in order]
    shares = []
    for g in groups:
        shares.append(dt[g].mean(axis=0) if len(g) else np.full(k, 1.0 / max(k, 1)))
    shares = [s / (s.sum() or 1.0) for s in shares]

    # 节点按主题号排，同主题跨列保持同一位置，带子自然平行
    nodes = [[{"t": i, "s": round(float(s[i]), 4), "c": i, "p": i} for i in range(k)]
             for s in shares]
    links = []
    for t in range(len(shares) - 1):
        for i in range(k):
            w = min(shares[t][i], shares[t + 1][i])
            if w >= 0.002:
                links.append([t, i, i, round(float(w), 5), 1.0])
    return {"slices": labels,
            "counts": [int(len(g)) for g in groups],
            "nodes": nodes,
            "links": links,
            "born": [],
            "died": [],
            "threshold": 0.0,
            "topicCounts": [k] * len(shares),
            "mode": "single"}


def prepare_views(topic_term_dists, doc_topic_dists, vocab, term_frequency=None,
                  corpus=None, max_docs=4000, top_terms=40,
                  min_cooccur=6, random_state=42, id2word=None,
                  cloud_terms=60, stage_models=None, stage_corpora=None,
                  stage_shares=None, stage_labels=None, match_threshold=0.35,
                  flow_mode=None, time_slices=None, n_slices=4):
    """Build the payload for the extra canvases.

    Arguments follow :func:`prepare`. ``corpus`` is only needed by the
    co-occurrence network and accepts either token lists or gensim BoW vectors,
    the latter together with ``id2word``.

    The evolution canvas has two modes. ``flow_mode="aligned"`` needs
    ``stage_models``, one fitted model per stage in time order, and realigns
    topics by their term distributions; that is the only way to show topic
    births and deaths. ``flow_mode="single"`` keeps the topic set from one
    model and only tracks how their shares move across slices given by
    ``time_slices`` or ``n_slices`` equal blocks; it is steadier but cannot
    show structural change.

    ``flow_mode=None`` derives the mode from the arguments: ``aligned`` when
    ``stage_models`` is given, ``single`` otherwise. Asking for ``aligned``
    without stage models raises ``ValueError`` instead of failing deeper in
    the alignment step.
    """
    vocab = [str(v) for v in vocab]
    dist = _topic_distance(topic_term_dists)
    if flow_mode is None:
        flow_mode = "aligned" if stage_models else "single"
    elif flow_mode not in ("aligned", "single"):
        raise ValueError("flow_mode 只接受 'aligned' 或 'single'，收到 %r" % (flow_mode,))
    if flow_mode == "single":
        flow = _topic_flow_single(doc_topic_dists, time_slices, n_slices)
    elif not stage_models:
        raise ValueError("flow_mode='aligned' 需要 stage_models，每段一个已训练的模型；"
                         "只有单个模型时用 flow_mode='single'")
    else:
        flow = topic_flow(stage_models, stage_corpora=stage_corpora,
                          stage_shares=stage_shares, labels=stage_labels,
                          threshold=match_threshold)
    out = {
        "similarity": {
            "dist": dist.round(4).tolist(),
            "sim": (1.0 - dist / (dist.max() or 1.0)).round(4).tolist()
        },
        "cluster": _cluster(dist),
        "docmap": _doc_map(doc_topic_dists, max_docs, random_state),
        "flow": flow,
        "cloud": _cloud(topic_term_dists, vocab, cloud_terms),
        "meta": {"docs": int(np.asarray(doc_topic_dists).shape[0]),
                 "topics": int(np.asarray(doc_topic_dists).shape[1]),
                 "flowAligned": flow is not None and flow.get("mode") == "aligned",
                 "flowMode": flow.get("mode") if flow else None,
                 "threshold": float(match_threshold)}
    }
    if corpus is not None and term_frequency is not None:
        out["network"] = _network(topic_term_dists, vocab, term_frequency, corpus,
                                  top_terms, min_cooccur, random_state, id2word)
    return out




