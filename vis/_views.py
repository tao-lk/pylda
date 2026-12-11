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


def _topic_flow(doc_topic_dists, time_slices, n_slices=4):
    """Topic share per time slice plus ribbon links between adjacent slices."""
    dt = np.asarray(doc_topic_dists, dtype="float64")
    n, k = dt.shape
    if time_slices is None:
        edges = np.linspace(0, n, n_slices + 1).astype(int)
        labels = ["第 %d 段" % (i + 1) for i in range(n_slices)]
        groups = [np.arange(edges[i], edges[i + 1]) for i in range(n_slices)]
    else:
        arr = np.asarray(time_slices)
        labels = [str(v) for v in dict.fromkeys(list(arr))]
        groups = [np.where(arr == lab)[0] for lab in dict.fromkeys(list(arr))]
    shares = []
    dom = dt.argmax(axis=1)
    for g in groups:
        if len(g) == 0:
            shares.append([0.0] * k)
            continue
        shares.append(dt[g].mean(axis=0).round(4).tolist())
    # 归一化到每段总和为 1，避免空段把高度压扁
    for s in shares:
        total = sum(s) or 1.0
        for i in range(len(s)):
            s[i] = round(s[i] / total, 4)
    links = []
    for t in range(len(shares) - 1):
        a, b = shares[t], shares[t + 1]
        for i in range(k):
            links.append([t, t + 1, i, i, round(min(a[i], b[i]), 4)])
    return {"slices": labels,
            "counts": [int(len(g)) for g in groups],
            "shares": shares,
            "links": links,
            "dominant": [int(np.bincount(dom[g], minlength=k).argmax()) if len(g) else -1
                         for g in groups]}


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


def prepare_views(topic_term_dists, doc_topic_dists, vocab, term_frequency=None,
                  corpus=None, time_slices=None, max_docs=4000, top_terms=40,
                  min_cooccur=6, random_state=42, n_slices=4, id2word=None,
                  cloud_terms=60):
    """Build the payload for the extra canvases.

    Arguments follow :func:`prepare`. ``corpus`` is only needed by the co-occurrence
    network and accepts either token lists or gensim BoW vectors, the latter together
    with ``id2word``. ``time_slices`` is an optional per-document label for the
    evolution view; without it the documents are split into ``n_slices`` blocks in
    corpus order.
    """
    vocab = [str(v) for v in vocab]
    dist = _topic_distance(topic_term_dists)
    out = {
        "similarity": {
            "dist": dist.round(4).tolist(),
            "sim": (1.0 - dist / (dist.max() or 1.0)).round(4).tolist()
        },
        "cluster": _cluster(dist),
        "docmap": _doc_map(doc_topic_dists, max_docs, random_state),
        "flow": _topic_flow(doc_topic_dists, time_slices, n_slices=n_slices),
        "cloud": _cloud(topic_term_dists, vocab, cloud_terms),
        "meta": {"docs": int(np.asarray(doc_topic_dists).shape[0]),
                 "topics": int(np.asarray(doc_topic_dists).shape[1]),
                 "timeGiven": time_slices is not None}
    }
    if corpus is not None and term_frequency is not None:
        out["network"] = _network(topic_term_dists, vocab, term_frequency, corpus,
                                  top_terms, min_cooccur, random_state, id2word)
    return out
