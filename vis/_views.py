# -*- coding: utf-8 -*-
"""Beyond the bubble map: similarity, clustering, UMAP document map, topic flow and co-occurrence.

All functions return plain lists / dicts so the payload can be JSON-dumped straight into
the viewer. Nothing here touches pyLDAvis numerics: the inputs are the same
``topic_term_dists`` / ``doc_topic_dists`` arrays that :func:`pylda.vis.prepare` consumes.
"""
import numpy as np
from scipy.cluster import hierarchy
from scipy.spatial.distance import jensenshannon

__all__ = ["prepare_views", "topic_coherence_scores", "topic_flow"]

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
    """Average-linkage tree, returned as normalised polyline segments plus leaf order.

    除画图那条归一化折线，另给一份原始合并表 merges：每步的左子、右子、平均距离、
    合并后簇的大小与成员。左子右子沿用 scipy 的编号，小于 K 是叶子主题号，
    大于等于 K 是第「左子减 K」步合并出来的簇。有这张表就能在 R 或 scipy 里
    原样重建同一棵树，图上那条折线只是它的像素化版本。
    """
    k = distance.shape[0]
    if k < 2:
        return {"segments": [], "leaves": list(range(k)), "heights": [], "merges": []}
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
    # 合并表按 linkage 的行序生成，与 dendrogram 为了少交叉做的叶子重排无关
    members = {i: [i] for i in range(k)}
    merges = []
    for step in range(link.shape[0]):
        left, right = int(link[step, 0]), int(link[step, 1])
        members[k + step] = sorted(members[left] + members[right])
        merges.append({"step": step, "left": left, "right": right,
                       "distance": round(float(link[step, 2]), 6),
                       "size": len(members[k + step]),
                       "members": members[k + step]})
    return {"segments": segments, "leaves": leaves,
            "heights": [float(v) / max_h for v in link[:, 2]],
            "merges": merges}


def _doc_map(doc_topic_dists, max_docs, random_state, with_theta=True):
    """UMAP embedding of the document-topic simplex.

    ``max_docs`` 缺省为 None，全量文档都参与嵌入；只有显式给上限时才按固定种子抽样。
    上限的取舍交给调用方，图与导出表始终用同一批文档，行序与下标保持对应。
    语料上万时不建议全量画：UMAP 的邻域搜索是 O(n log n)，页面也要装下每个点的坐标。

    ``with_theta`` 把抽样到的文档主题矩阵一并返回，即每篇文档一行 K 个概率。
    图和导出的 CSV 用的是同一批文档，行序、下标都对得上；关掉能省页面体积。
    """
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
        return {"x": [], "y": [], "topic": [], "conf": [], "index": [],
                "total": int(n), "theta": []}
    nn = int(max(2, min(15, dt_sub.shape[0] - 1)))
    emb = UMAP(n_neighbors=nn, min_dist=0.12, random_state=random_state,
               n_jobs=1, compatibility_layout=True).fit_transform(dt_sub)
    dom = dt_sub.argmax(axis=1)
    conf = dt_sub.max(axis=1)
    out = {"x": emb[:, 0].round(4).tolist(), "y": emb[:, 1].round(4).tolist(),
           "topic": dom.tolist(), "conf": conf.round(3).tolist(),
           "index": keep.tolist(), "total": int(n)}
    if with_theta:
        out["theta"] = dt_sub.round(4).tolist()
    return out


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
               threshold=0.30, min_band=0.002):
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

    # 先把够格的候选对收齐，再按源节点归一分配带宽。
    # 相对下限只取最佳匹配的四成，允许一个主题分裂或合并到多个主题；
    # 卡到八成五时每个节点只剩一条边，图上看不出主题之间的迁移
    raw = []
    for t in range(n - 1):
        sim = _topic_similarity(tables[t][0], tables[t][1], tables[t + 1][0], tables[t + 1][1])
        row_best = sim.max(axis=1)
        col_best = sim.max(axis=0)
        for i in range(sim.shape[0]):
            for j in range(sim.shape[1]):
                s = float(sim[i, j])
                if s < threshold or s < 0.3 * max(row_best[i], col_best[j]):
                    continue
                raw.append([t, int(i), int(j), s])

    # 带宽按源节点归一：一个源的出边合计正好等于它的占比，柱子被流带占满。
    # 用 min(源份额, 目标份额) 会两头缩水，柱子永远留一截空白
    links = []
    for t in range(n - 1):
        part = [a for a in raw if a[0] == t]
        tot = {}
        for a in part:
            tot[a[1]] = tot.get(a[1], 0.0) + a[3]
        for a in part:
            w = shares[t][a[1]] * a[3] / (tot[a[1]] or 1.0)
            if w < min_band:
                continue
            links.append([a[0], a[1], a[2], round(float(w), 5), round(a[3], 3)])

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
        words, tt = tables[t]
        rows = []
        for tp in order[t]:
            # 短标签取该主题概率最高的两个词，超过七字只留第一个，
            # 桑基图柱子很窄，标签画在柱外，太长的字会压到相邻柱
            top = [words[i] for i in np.argsort(-tt[tp])[:2]]
            short = "·".join(top)
            if len(short) > 7:
                short = top[0]
            rows.append({"t": int(tp), "s": round(float(shares[t][tp]), 4),
                         "c": int(color[(t, tp)]), "p": int(pos_of[(t, tp)]),
                         "w": short})
        nodes.append(rows)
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
            "autoSlices": not labels,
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


def _cooccurrence(corpus, keep_terms, max_docs=None, id2word=None):
    """文档频次与同文档共现频次，一次扫描同时统计。

    共现按文档算：同一篇里出现即记一次。词内重复出现不再叠加，否则一篇长文档
    就能把一对词的强度顶上去，和「这类词总一起出现」不是一回事。
    """
    pos = {t: i for i, t in enumerate(keep_terms)}
    m = len(keep_terms)
    df = np.zeros(m, dtype="int32")
    co = np.zeros((m, m), dtype="int32")
    seen = 0
    for doc in corpus:
        if max_docs and seen >= max_docs:
            break
        seen += 1
        toks = _doc_tokens(doc, id2word)
        if not toks:
            continue
        hits = sorted({pos[t] for t in toks if t in pos})
        if not hits:
            continue
        for i in hits:
            df[i] += 1
        if len(hits) < 2:
            continue
        hits = hits[:MAX_PAIR_DOC_LEN]
        for a in range(len(hits)):
            for b in range(a + 1, len(hits)):
                co[hits[a], hits[b]] += 1
                co[hits[b], hits[a]] += 1
    return df, co, seen


def _npmi(df, co, n_docs):
    """文档级 NPMI，值域 [-1, 1]，与词频高低无关。

    独立假设下两词同现的概率是 p(a)p(b)，实际同现比它高多少取对数，再除以
    -log p(a,b) 归一，使「总是成对出现」收敛到 1，便于跨词对比较。
    """
    m = df.shape[0]
    if n_docs <= 0 or m == 0:
        return np.zeros((m, m), dtype="float64")
    p = df.astype("float64") / float(n_docs)
    pab = co.astype("float64") / float(n_docs)
    denom = -np.log(np.where(pab > 0, pab, 1.0))
    ratio = pab / np.maximum(p[:, None] * p[None, :], 1e-12)
    num = np.log(np.where(pab > 0, ratio, 1.0))
    out = np.where(denom > 1e-9, num / np.maximum(denom, 1e-9), 0.0)
    out[~np.isfinite(out)] = 0.0
    return np.clip(out, -1.0, 1.0)


def _ppmi_vectors(co, df, n_docs, dim=64):
    """PPMI 共现矩阵做截断奇异值分解，得到词的分布语义向量。

    负 PMI 表示两词互斥，按 0 处理是分布语义的通行做法。词向量做 L2 归一化后
    余弦即内积，落在 0 到 1。候选词只有几十个，SVD 的开销可以忽略。
    """
    m = co.shape[0]
    if n_docs <= 0 or m < 4:
        return None
    cof = np.asarray(co, dtype="float64")
    dfv = np.asarray(df, dtype="float64")
    den = np.maximum(dfv[:, None] * dfv[None, :], 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(np.maximum(cof * float(n_docs), 1e-12) / den)
    ppmi = np.where((cof > 0) & (pmi > 0), pmi, 0.0)
    if not np.any(ppmi > 0):
        return None
    d = int(min(dim, max(2, m - 1)))
    try:
        _, s, vt = np.linalg.svd(ppmi, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    vec = vt[:d].T * np.sqrt(np.maximum(s[:d], 0.0))
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    # 全零行留在原处，归一化后是零向量，下标不会错位
    return vec / np.maximum(norm, 1e-12)


# 布局要保证画出来的圆相切而不相交，就得在布局阶段知道一个坐标单位折合多少
# 像素。前端把节点包围盒等比铺满画布，宽高取同一个系数 k，并对极小图设了
# min(宽, 高) / 2 - 6 的上限；默认画布 900 × 560 时该上限是 274，常规图都落在
# 这个值上，节点半径又只有五到二十一像素，所以按 274 换算与成图一致。
PX_PER_UNIT = min(900.0, 560.0) / 2.0 - 6.0
PAD_PX = 8.0


def _node_px(size):
    """节点半径，单位像素，与前端 5 + 16 * sqrt(频次占比) 同一口径。"""
    return 5.0 + 16.0 * np.asarray(size, dtype="float64")


def _adjacency(n_nodes, edges):
    """边表转对称邻接阵，只保留权重列，布局不吃共现次数。"""
    adj = np.zeros((n_nodes, n_nodes), dtype="float64")
    for e in edges:
        a, b, w = int(e[0]), int(e[1]), float(e[2])
        if a != b:
            adj[a, b] = adj[b, a] = max(w, 1e-9)
    return adj


def _components(adj):
    """连通分量，没有边的孤立词各成一组。"""
    n = adj.shape[0]
    seen = np.zeros(n, dtype=bool)
    out = np.zeros(n, dtype="int32")
    g = 0
    for s in range(n):
        if seen[s]:
            continue
        stack = [s]
        seen[s] = True
        while stack:
            u = int(stack.pop())
            out[u] = g
            for w in np.where((adj[u] > 0) & (~seen))[0]:
                seen[int(w)] = True
                stack.append(int(w))
        g += 1
    return out


def _group_layout(ids, adj, iters, seed):
    """组内力导向，结果缩进单位圆盘。

    纯 Fruchterman-Reingold 在完全图上收敛成一个圆环，中间永远是空的，读者
    看不出哪几个词更近。加一项向心重力把圆环压成团，稠密簇才有疏密之分。
    """
    n = len(ids)
    if n == 1:
        return np.zeros((1, 2))
    rng = np.random.RandomState(seed)
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    pos = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    pos += rng.uniform(-0.02, 0.02, size=pos.shape)
    sub = adj[np.ix_(ids, ids)]
    # 理想边长随节点数收缩：二十个词挤在一个单位圆里时，边长不缩就互相压
    k = 2.2 / max(np.sqrt(n / 5.0), 1.0)
    gravity = 0.09 * n
    for it in range(iters):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((delta ** 2).sum(axis=2)) + 1e-6
        np.fill_diagonal(dist, 1.0)
        rep = k * k / dist
        attr = np.sqrt(sub) * dist / k
        np.fill_diagonal(rep, 0.0)
        disp = (delta * (rep - attr)[:, :, None]).sum(axis=1) - gravity * pos
        length = np.sqrt((disp ** 2).sum(axis=1)) + 1e-9
        temp = 0.12 * (1.0 - it / float(iters)) + 0.006
        pos = pos + disp / length[:, None] * np.minimum(length, temp)[:, None]
    # 孤立点靠斥力会漂到盘缘，按分位数归一，漂出去的点收到边界上，主体不被压小
    radius = np.sqrt((pos ** 2).sum(axis=1))
    ref = max(float(np.percentile(radius, 85.0)), 1e-9)
    pos = pos / ref * 0.62
    out = np.sqrt((pos ** 2).sum(axis=1)) > 0.68
    pos[out] *= (0.68 / np.sqrt((pos[out] ** 2).sum(axis=1)))[:, None]
    return pos


def _pack(radii, gap=0.09):
    """圆盘打包：自大而小逐个贴着已有圆盘找位，取离形心最近的可放点。

    顺序按半径固定，候选点按距离网格枚举，同一输入的摆位完全确定；
    贴着放而不是向外螺旋放，是为了小簇不飞到画布四角。
    """
    radii = np.asarray(radii, dtype="float64")
    centers = np.zeros((len(radii), 2), dtype="float64")
    order = [int(i) for i in np.argsort(-radii)]
    placed = [order[0]]
    for i in order[1:]:
        r = radii[i]
        anchor = centers[placed].mean(axis=0)
        best = None
        for ring in range(0, 800):
            t = 0.02 * ring
            n_turn = 1 if ring == 0 else max(8, int(12 + 1.6 * ring))
            for turn in range(n_turn):
                a = 2.0 * np.pi * turn / n_turn
                p = anchor + np.array([np.cos(a), np.sin(a)]) * t
                ok = True
                for j in placed:
                    if np.hypot(*(p - centers[j])) < radii[j] + r + gap:
                        ok = False
                        break
                if ok:
                    best = p
                    break
            if best is not None:
                break
        centers[i] = best if best is not None else 0.0
        placed.append(i)
    return centers


def _bridges(pos, adj, groups, rad_px):
    """只有跨组边的词，挪到本组朝向跨组邻居的那一侧。

    组内力导向对这种词没有任何拉力，它只会被斥力推到盘缘，读者看到的是一个
    挂在簇外面、还连着一条长线的孤点。放到簇的边沿、朝它的邻居方向站，
    这层桥接关系才读得出来。
    """
    pos = pos.copy()
    for g in sorted(set(groups.tolist())):
        ids = np.where(groups == g)[0]
        center = pos[ids].mean(axis=0)
        reach = float(np.sqrt(((pos[ids] - center) ** 2).sum(axis=1)).max())
        for i in ids:
            if adj[i, ids].sum() > 0:
                continue
            outer = np.where((groups != g) & (adj[i] > 0))[0]
            if not outer.size:
                continue
            u = pos[outer].mean(axis=0) - center
            norm = float(np.hypot(u[0], u[1]))
            if norm < 1e-9:
                continue
            pos[i] = center + u / norm * (reach + (2.4 * rad_px[i] + PAD_PX) / PX_PER_UNIT)
    return pos


def _px_per_unit(pos):
    """前端适配口径下，一个坐标单位折合多少像素。

    前端取宽高两个方向的较小系数，并对极小图设了 min(宽, 高) / 2 - 6 的上限，
    默认画布下即 274。上限是常规图真正的约束，布局就按这个系数换算间隙。
    """
    span = np.ptp(pos, axis=0)
    return float(min((900.0 - 68.0) / max(float(span[0]), 1e-6),
                     (560.0 - 68.0) / max(float(span[1]), 1e-6),
                     PX_PER_UNIT))


def _fit_canvas(pos):
    """两轴同一系数铺到画布可用区。

    铺到刚好触到前端上限为止：再放大只会被上限截回，白占一块坐标；
    比例不变，节点之间的相对位置与间距都不被拉歪。
    """
    lo = pos.min(axis=0)
    hi = pos.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    room = np.array([(900.0 - 68.0) / PX_PER_UNIT, (560.0 - 68.0) / PX_PER_UNIT])
    s = float(np.min(room / span))
    return (pos - (lo + hi) / 2.0) * s


def _separate(pos, radii_px, k=None, rounds=120):
    """按像素半径把过近的节点推开，推到圆周相切即止，再推就越界了。"""
    k = PX_PER_UNIT if k is None else float(k)
    need = (radii_px[:, None] + radii_px[None, :] + PAD_PX) / k
    for _ in range(rounds):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((delta ** 2).sum(axis=2))
        np.fill_diagonal(dist, np.inf)
        close = dist < need
        if not close.any():
            break
        unit = delta / np.maximum(dist, 1e-9)[:, :, None]
        push = np.where(close, (need - dist) * 0.5, 0.0)
        pos = pos + (unit * push[:, :, None]).sum(axis=1)
    return pos


def _layout(n_nodes, edges, random_state=42, iters=420, min_gap=None,
            groups=None, sizes=None):
    """分组力导向：组内成团，组间打包，最后按节点半径消除重叠。

    分组是这张图好不好读的关键。全局网按主题分组，同一主题的词落在同一块
    地里，跨主题的边再密也不会把簇拖散；主题子网按连通分量分组，几个互不
    相连的小簇并排摆开，不会被斥力甩到四角，中间留一片空。

    三步走：组内先跑到稳定，得到一个形状；各组缩成圆盘，按由大到小贴着
    已有圆盘摆开，组与组之间必然留出通道；最后按像素半径做碰撞消解，
    任意两个圆的最近距离就是相切，不会压在一起。

    只有跨组边的词会单独挪到本组朝向邻居的那一侧，见 ``_bridges``。

    ``groups`` 与 ``sizes`` 缺省时退回连通分量与等大圆，旧调用照常可用；
    ``min_gap`` 为旧接口保留，现由 ``PAD_PX`` 统一给间隙，不再读取。
    """
    if n_nodes == 0:
        return []
    if n_nodes == 1:
        return [[0.0, 0.0]]
    adj = _adjacency(n_nodes, edges)
    if sizes is None:
        sizes = np.ones(n_nodes, dtype="float64")
    sizes = np.clip(np.asarray(sizes, dtype="float64"), 0.08, 1.0)
    rad_px = _node_px(sizes)
    if groups is None:
        groups = _components(adj)
    groups = np.asarray(groups).astype(int)
    ids_list = [np.where(groups == g)[0] for g in sorted(set(groups.tolist()))]
    shapes = [_group_layout(ids, adj, iters, random_state + 17 * gi)
              for gi, ids in enumerate(ids_list)]
    # 组的圆盘半径按词数开方给，词多的主题占地大，与前端气泡的面积口径一致
    nominal = [0.30 + 0.19 * np.sqrt(len(ids)) for ids in ids_list]
    # 打包用实际张开范围，不用名义半径：组内形状往往只用到名义盘的一部分，
    # 按名义半径排，邻组会空出一整圈
    radii = [max(0.18, float(np.hypot(shape[:, 0], shape[:, 1]).max()) * r * 1.06)
             for shape, r in zip(shapes, nominal)]
    centers = _pack(radii)
    pos = np.zeros((n_nodes, 2), dtype="float64")
    for ids, shape, c, r in zip(ids_list, shapes, centers, nominal):
        pos[ids] = c + shape * r
    pos = _separate(pos, rad_px)
    pos = _bridges(pos, adj, groups, rad_px)
    pos = _separate(pos, rad_px)
    pos = _fit_canvas(pos)
    # 铺满之后间隙按同一系数放大，再推一轮把相切坐实；推开若把图撑出可用区，
    # 系数回落，再推一次即可收敛，两轮足够
    for _ in range(2):
        pos = _separate(pos, rad_px)
    return pos.round(4).tolist()


def _network(topic_term_dists, vocab, term_frequency, corpus, top_terms, min_cooccur,
             random_state, id2word=None, topic_terms=15, global_terms=None,
             min_doc_freq=2, npmi_min=0.05, sem_min=0.10):
    """两档共现：每主题一张子网，另加一张全局语义网。

    主题子网回答「这个主题里哪些词是一伙的」，节点取该主题的高概率词。全局网回答
    「哪些词把主题连起来」，节点按频次与排他度的混合取，选池放宽到全语料高频区，
    否则跨主题的通用词会被排他度先筛掉，桥接边永远是零。

    两档的边权都以文档级 NPMI 为底，不用原始共现次数，否则高频词天然连成星形；
    全局网再叠一层 PPMI-SVD 词向量余弦，按共现五成五、语义四成五融合，并把余弦
    低于 sem_min 的边挡掉。共现只说明一起出现，语义余弦才说明意思是否相近。
    """
    freq = np.asarray(term_frequency, dtype="float64")
    tt = np.asarray(topic_term_dists, dtype="float64")
    k, v = tt.shape
    # 全局档节点上限：新参数 global_terms 优先；旧调用只给 top_terms 时回落到它，
    # 两者都没给或为 None 时沿用 40，默认口径和旧版本一致
    cap = top_terms if global_terms is None else global_terms
    if cap is None:
        cap = 40
    global_terms = int(cap)
    if global_terms < 1:
        raise ValueError("global_terms 必须是正整数，收到 %r" % (cap,))
    topic_terms = max(3, min(int(topic_terms), v))
    arg = tt.argmax(axis=0)
    mass = np.maximum(tt.sum(axis=0), 1e-12)
    # 排他度：这个词在它最强主题里占掉的比例，越接近 1 越专属于该主题
    excl = tt.max(axis=0) / mass

    picks = []
    for t in range(k):
        idx = [int(i) for i in np.argsort(-tt[t])[:topic_terms] if freq[i] > 0]
        picks.append(idx)

    # 全局档的候选池先按语料频次取前 400 词，算完共现再按文档频次与排他度筛。
    # 排他度高的词是主题专属词，彼此几乎不跨主题同现，真正搭桥的是通用词，
    # 选池只留排他度前十几个，跨主题边就永远是零
    hot = [i for i in range(v) if freq[i] > 0]
    hot.sort(key=lambda i: (-freq[i], i))
    hot = hot[:400]

    cand = sorted({i for lst in picks for i in lst} | set(hot))
    if not cand:
        empty = {"nodes": [], "edges": []}
        return {"docs": 0, "metric": "npmi", "topics": [], "global": empty,
                "nodes": [], "edges": []}
    keep = [vocab[i] for i in cand]
    if corpus:
        df, co, seen = _cooccurrence(corpus, keep, id2word=id2word)
    else:
        df = np.zeros(len(cand), dtype="int32")
        co = np.zeros((len(cand), len(cand)), dtype="int32")
        seen = 0
    slot = {i: n for n, i in enumerate(cand)}
    # 只出现过一两次的词 NPMI 极不稳定，单独出现一次就能算出满分边
    ok = df >= int(min_doc_freq)
    npmi = _npmi(np.where(ok, df, 0), np.where(ok[:, None] & ok[None, :], co, 0), seen)
    # 共现只说明「一起出现」，不说明「意思相近」。补一层 PPMI-SVD 词向量，
    # 用余弦把固定搭配式的共现压下去，边权再按共现与语义各半融合
    vec = _ppmi_vectors(co, df, seen)
    cos = np.dot(vec, vec.T) if vec is not None else None
    max_f = max([freq[i] for i in cand] + [1.0])
    # 小语料里固定要 6 篇同现，边会全被砍光，图就散成一堆孤点。
    # 这里按语料规模收紧门槛，大语料仍按调用方给的次数
    eff_min = max(1, min(int(min_cooccur), int(round(seen * 0.05))))
    # 语义门限随语料自适应：取固定下限与「够共现门槛的候选对」余弦 30 分位的较大者。
    # 不按全部候选对算，那些从未同现的词对余弦恒为零，会把分位压到 0，
    # 门限就等于没设
    sem_thr = float(sem_min)
    if cos is not None and len(cand) > 2:
        iu = np.triu_indices(len(cand), 1)
        cv = cos[iu][co[iu] >= eff_min]
        cv = cv[np.isfinite(cv)]
        if cv.size:
            sem_thr = max(float(sem_min), float(np.percentile(cv, 30)))
    # 全局档的选池：七成按频次与排他度的混合分取，保住各主题的簇心词；
    # 三成按纯频次补，把「景区」「游客」这类通用词放进来。桥接词恰恰排他度低，
    # 只按排他度取会把它们剪光，跨主题边随之归零；只按频次取又会全是大词
    hot_ok = [i for i in hot if df[slot[i]] >= int(min_doc_freq)] or list(hot)
    by_mix = sorted(hot_ok, key=lambda i: (-(freq[i] * (0.4 + 0.6 * excl[i])), i))
    by_freq = sorted(hot_ok, key=lambda i: (-freq[i], i))
    gsel = by_mix[:max(1, int(global_terms * 0.7))]
    have = set(gsel)
    for i in by_freq:
        if len(gsel) >= global_terms:
            break
        if i not in have:
            gsel.append(i)
            have.add(i)
    gidx = gsel

    def make(idx, weight_of, cross_only=False, mark_cross=False, prune=False, semi=False):
        idx = list(idx)
        if not idx:
            return {"nodes": [], "edges": [], "density": 0.0}
        edges = []
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                ia, ib = idx[a], idx[b]
                cross = int(arg[ia] != arg[ib])
                if cross_only and not cross:
                    continue
                c = int(co[slot[ia], slot[ib]])
                w = float(npmi[slot[ia], slot[ib]])
                cs = float(cos[slot[ia], slot[ib]]) if cos is not None else 0.0
                # 只画正相关的边：负 NPMI 是互斥，画成连线读者会理解成一起出现
                if c >= eff_min and w >= float(npmi_min) and w > 0:
                    # 语义档再卡一道余弦，共现了但意思不搭的边不进图
                    if semi and cos is not None and cs < sem_thr:
                        continue
                    mix = round(0.55 * w + 0.45 * max(cs, 0.0), 3) if semi else round(w, 3)
                    edges.append([a, b, round(w, 3), c, cross if mark_cross else 0,
                                  mix, round(cs, 3)])
        # 语义门限在短语料上可能把边全砍掉，退回到不卡余弦的一版，宁可弱也不空图
        if semi and not edges:
            return make(idx, weight_of, cross_only=cross_only, mark_cross=mark_cross,
                        prune=prune, semi=False)
        # 全局档在短语料里常常是几十个孤点加几条边，散点把网挤到一隅。
        # 有边词够多时只画它们，网才立得住；不够就保留全量，宁可散也不空
        if prune and edges:
            keep = sorted({e[0] for e in edges} | {e[1] for e in edges})
            if len(keep) >= 5:
                remap = {old: n for n, old in enumerate(keep)}
                idx = [idx[i] for i in keep]
                edges = [[remap[e[0]], remap[e[1]]] + list(e[2:]) for e in edges]
                # 只剩五六个词时整张图太单薄，按排他度补几个没边的词当背景，淡色画
                if len(idx) < 12:
                    have = set(idx)
                    for alt in gidx:
                        if len(idx) >= 12:
                            break
                        if alt not in have:
                            idx.append(alt)
                            have.add(alt)
        # 布局分组：全局档按词的最强主题分组，同一主题的词占同一块地，跨主题
        # 的边再密也拖不散；主题档按连通分量分组，几个小簇并排摆开而不是被斥力
        # 甩到四角。节点大小取频次占比，与前端圆半径同一口径，碰撞才判得准
        sizes = [float(np.sqrt(max(freq[i], 0) / max([freq[j] for j in idx] + [1.0])))
                 for i in idx]
        if mark_cross:
            groups = [int(arg[i]) for i in idx]
        else:
            groups = None
        xy = _layout(len(idx), edges, random_state=random_state,
                     groups=groups, sizes=sizes)
        deg = [0] * len(idx)
        for e in edges:
            deg[e[0]] += 1
            deg[e[1]] += 1
        nodes = [{"t": vocab[i], "f": int(freq[i]), "k": int(arg[i]),
                  "w": round(float(weight_of(i)), 4),
                  "d": deg[n],
                  "x": xy[n][0] if xy else 0.0,
                  "y": xy[n][1] if xy else 0.0}
                 for n, i in enumerate(idx)]
        # 密度按无向图算，实际边数除以可能边数，和文献计量的 density 一个口径
        possible = len(idx) * (len(idx) - 1) / 2.0
        dens = round(len(edges) / possible, 3) if possible else 0.0
        return {"nodes": nodes, "edges": edges, "density": dens}

    topics = []
    for t in range(k):
        top = max(float(tt[t].max()), 1e-12)
        sub = make(picks[t], lambda i, t=t, top=top: tt[t][i] / top)
        sub["k"] = t
        topics.append(sub)
    glob = make(gidx, lambda i: freq[i] / max_f, cross_only=False, mark_cross=True,
                prune=True, semi=True)
    return {"docs": int(seen), "metric": "npmi", "topics": topics, "global": glob,
            "nodes": glob["nodes"], "edges": glob["edges"],
            "semantic": {"dim": int(0 if vec is None else vec.shape[1]),
                         "min": round(float(sem_thr), 3), "mix": [0.55, 0.45]}}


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
    auto_slices = time_slices is None
    if time_slices is None:
        edges = np.linspace(0, n, n_slices + 1).astype(int)
        labels = ["第 %d 段" % (i + 1) for i in range(n_slices)]
        groups = [np.arange(edges[i], edges[i + 1]) for i in range(n_slices)]
    else:
        arr = np.asarray(time_slices)
        if arr.ndim != 1 or arr.shape[0] != n:
            raise ValueError("time_slices 是逐篇标签，长度 %d 与文档数 %d 不一致"
                             % (int(np.asarray(arr).size), n))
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
            "autoSlices": auto_slices,
            "counts": [int(len(g)) for g in groups],
            "nodes": nodes,
            "links": links,
            "born": [],
            "died": [],
            "threshold": 0.0,
            "topicCounts": [k] * len(shares),
            "mode": "single"}


def topic_coherence_scores(model=None, topics=None, corpus=None, texts=None,
                           dictionary=None, coherence="c_v", topn=20, processes=1):
    """每个主题一个一致性分数，供气泡图导出的词表附一列。

    两种给法：给 model 就按模型词表取每主题前 topn 词；也可以直接给 topics，
    即每主题一个词列表。c_v、c_uci、c_npmi 要 texts，u_mass 要 corpus 与
    dictionary。返回值直接交给 prepare_views 的 coherence 参数。

    分数只对同一语料、同一词典、同一 topn 可比，换语料或换 K 别横向比。
    """
    from pylda.models import CoherenceModel

    if model is None and not topics:
        raise ValueError("model 与 topics 至少给一个，否则没有主题可评")
    cm = CoherenceModel(model=model, topics=topics, corpus=corpus, texts=texts,
                        dictionary=dictionary, coherence=coherence, topn=topn,
                        processes=processes)
    per = [round(float(v), 6) for v in cm.get_coherence_per_topic()]
    return {"measure": str(coherence), "topn": int(topn),
            "overall": round(float(cm.get_coherence()), 6), "perTopic": per}


def prepare_views(topic_term_dists, doc_topic_dists, vocab, term_frequency=None,
                  corpus=None, max_docs=None, top_terms=40,
                  min_cooccur=6, random_state=42, id2word=None,
                  cloud_terms=60, stage_models=None, stage_corpora=None,
                  stage_shares=None, stage_labels=None, match_threshold=0.30,
                  flow_mode=None, time_slices=None, n_slices=None,
                  with_flow=None,
                  topic_terms=15, npmi_min=0.05, docmap_theta=True,
                  coherence=None, global_terms=None):
    """Build the payload for the extra canvases.

    Arguments follow :func:`prepare`. ``corpus`` is only needed by the
    co-occurrence network and accepts either token lists or gensim BoW vectors,
    the latter together with ``id2word``.

    The co-occurrence canvas ships one subnet per topic plus a global bridge
    view. ``topic_terms`` sets how many terms each subnet keeps, ``global_terms``
    caps the number of terms in the global bridge view, ``min_cooccur`` how many
    documents a pair must share, and ``npmi_min`` the NPMI floor; edge weight is
    document-level NPMI, so a pair of mid-frequency terms that always travel
    together outranks a frequent pair that merely meets often. ``top_terms`` is
    kept for old callers and is used when ``global_terms`` is omitted, so both
    explicit ``global_terms=80`` and legacy ``top_terms=80`` enlarge the global
    view; the default remains 40 nodes. Actual node count can be smaller after
    isolated-term pruning and never exceeds the high-frequency candidate pool.
    Global selection is corpus-internal frequency and topic distinctiveness
    only, so call those terms high-frequency or distinctiveness-weighted terms
    rather than a standard keyness metric.

    The evolution canvas has two modes. ``flow_mode="aligned"`` needs
    ``stage_models``, one fitted model per stage in time order, and realigns
    topics by their term distributions; that is the only way to show topic
    births and deaths. ``flow_mode="single"`` keeps the topic set from one
    model and only tracks how their shares move across slices given by
    ``time_slices`` or ``n_slices`` equal blocks; it is steadier but cannot
    show structural change.

    单模型口径的 ``time_slices`` 是逐篇标签，不是时间轴刻度：长度必须等于文档数，
    按标签值分组，段序取标签首次出现的顺序。所以先把文档按时间排好，再把时间戳
    归到年、季、月这类桶里传进来；直接传精确时间戳会让每个唯一时间点各成一段，
    段数等于时间点个数。不给标签时按 ``n_slices`` 把文档顺序切成等篇数的几块，
    同样以文档已按时间排序为前提。

    ``flow_mode=None`` derives the mode from the arguments: ``aligned`` when
    ``stage_models`` is given, ``single`` otherwise. Asking for ``aligned``
    without stage models raises ``ValueError`` instead of failing deeper in
    the alignment step.

    演变图默认不算：缺省既没有 ``flow_mode``、也没给 ``stage_models``、
    ``time_slices`` 或 ``n_slices`` 时，``flow`` 返回一份字段齐全的空骨架，
    各列表为空、``mode`` 为 None，页面据此不出演变页签。要它就显式给其中
    任意一个，或者 ``with_flow=True``；这些写法与旧版一致，旧调用不用改。
    语料没有时序信息时算出来的河道只是把语料均分成几段，读不出真实迁移，
    不值得占一个页签。``n_slices`` 缺省为 None，只有开启演变图时才回落到 4 段。

    ``docmap_theta`` 决定是否把抽样文档的主题矩阵放进页面，导出「文档×主题」
    那张表要用它；关掉页面体积更小，但文档分布只能导坐标与主导主题。
    ``max_docs`` 缺省不给，全部文档都进 UMAP，图上的点数就是语料篇数；
    语料上万时显式给个上限才抽样，抽样数会写进图注。
    ``coherence`` 接收 :func:`topic_coherence_scores` 的返回值，给了就写进
    payload，气泡图导出的词表会多一列该主题的一致性分数。
    """
    vocab = [str(v) for v in vocab]
    dist = _topic_distance(topic_term_dists)
    if flow_mode is not None and flow_mode not in ("aligned", "single"):
        raise ValueError("flow_mode 只接受 'aligned' 或 'single'，收到 %r" % (flow_mode,))
    # 演变图默认不出：显式给模式、给分阶段模型、给时间切片，或 with_flow=True 才画。
    # 这几种都是旧口径，旧调用不用改；什么都没给时语料多半没有时序信息，
    # 把语料均分成几段画出来的河道读不出真实迁移，不值得占一个页签
    want_flow = with_flow
    if want_flow is None:
        want_flow = (bool(flow_mode) or stage_models is not None
                     or time_slices is not None or n_slices is not None)
    if flow_mode:
        want_flow = True
    if not want_flow:
        # 不开演变时给一份字段齐全的空骨架，而不是 None：
        # 老代码里 views['flow']['slices'] 这类直接取下标的写法照样能跑，
        # 拿到的是空列表；页面按 nodes 为空判定，不画页签
        flow = {"slices": [], "counts": [], "nodes": [], "links": [],
                "born": [], "died": [], "threshold": 0.0,
                "topicCounts": [], "mode": None}
    else:
        mode = flow_mode or ("aligned" if stage_models else "single")
        if mode == "single":
            flow = _topic_flow_single(doc_topic_dists, time_slices,
                                      4 if n_slices is None else n_slices)
        elif not stage_models:
            raise ValueError("flow_mode='aligned' 需要 stage_models，每段一个已训练的模型；"
                             "只有单个模型时用 flow_mode='single'")
        else:
            flow = topic_flow(stage_models, stage_corpora=stage_corpora,
                              stage_shares=stage_shares, labels=stage_labels,
                              threshold=match_threshold)
    # jensenshannon 返回的距离是 JS 散度开方，这里还原成散度再取补：
    # 0 为两分布同一，越大越不同；自然对数下散度上限是 ln2 约 0.693，
    # 所以相似度下界是 1 减 ln2 约 0.307，到不了 0。
    # 按本图最大值归一化会让极差很小的多主题全部挤到 0 附近，刻度随数据变，
    # 跨图不可比，所以不做相对化。
    sim = np.clip(1.0 - dist ** 2, 0.0, 1.0)
    out = {
        "similarity": {
            "dist": dist.round(4).tolist(),
            "sim": sim.round(4).tolist()
        },
        "cluster": _cluster(dist),
        "docmap": _doc_map(doc_topic_dists, max_docs, random_state, docmap_theta),
        # 不算演变时这一项给 None 而不是删键：老代码里有直接读 views['flow'] 的写法，
        # 少一个键会抛 KeyError，给 None 只让页签消失
        "flow": flow,
        "cloud": _cloud(topic_term_dists, vocab, cloud_terms),
        "meta": {"docs": int(np.asarray(doc_topic_dists).shape[0]),
                 "topics": int(np.asarray(doc_topic_dists).shape[1]),
                 "flowAligned": bool(flow and flow.get("mode") == "aligned"),
                 "flowMode": flow.get("mode") if flow else None,
                 "threshold": float(match_threshold)}
    }
    if coherence:
        out["coherence"] = coherence
    if corpus is not None and term_frequency is not None:
        out["network"] = _network(topic_term_dists, vocab, term_frequency, corpus,
                                  top_terms, min_cooccur, random_state, id2word,
                                  topic_terms=topic_terms, global_terms=global_terms,
                                  npmi_min=npmi_min)
    return out




