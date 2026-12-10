# -*- coding: utf-8 -*-
"""LdaModel 与 LdaMulticore 的 M 步粒度差异，以及能否在不改接口的前提下抹平。

对照：
    LdaModel         update_every=1，窗口 = chunksize
    w11_upstream     上游口径，窗口 = chunksize*workers，异步流水线
    w11_align        内部 _MSTEP_CHUNKS=1，窗口 = chunksize，仍是异步流水线
    w11_align_sync   再加 _MSTEP_SYNC，一个窗口只放一个分片并等齐
    w1_align_sync    单 worker 严格同步，应当与 LdaModel 逐位相同

用法：
    D:\\Python38\\python.exe bench_mstep_align.py [篇数] [K] [passes] [chunksize]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from pylda.corpora import Dictionary
from pylda.models import CoherenceModel, LdaModel, LdaMulticore
from pylda.models import ldamulticore

PROJ = Path(r"F:\gensim-develop\LDA主题建模标准模板\output_pylda")
BASE = Path(__file__).resolve().parent


def load_corpus(dictionary, limit):
    texts = json.loads((PROJ / "corpus_tokens.json").read_text(encoding="utf-8"))[:limit]
    return [dictionary.doc2bow(t) for t in texts], texts


def top_ids(model, n=10):
    return [set(np.argsort(-row)[:n].tolist()) for row in model.get_topics()]


def aligned_overlap(a, b):
    """按主题一一对应算 top 词重合率。"""
    return sum(len(x & y) for x, y in zip(a, b)) / (len(a) * 10)


def best_overlap(logbeta_a, logbeta_b, n=10):
    """先按余弦把两边主题配上对再算重合，排除主题编号置换带来的假差异。"""
    pa, pb = np.exp(logbeta_a), np.exp(logbeta_b)
    na = pa / np.linalg.norm(pa, axis=1, keepdims=True)
    nb = pb / np.linalg.norm(pb, axis=1, keepdims=True)
    sim = na @ nb.T
    ta = [set(np.argsort(-r)[:n].tolist()) for r in pa]
    tb = [set(np.argsort(-r)[:n].tolist()) for r in pb]
    hit = 0
    for i in range(len(pa)):
        j = int(np.argmax(sim[i]))
        hit += len(ta[i] & tb[j])
    return hit / (len(pa) * n)


def run(tag, factory, corpus, texts, dictionary, K):
    wall = []
    model = None
    for _ in range(3):
        t0 = time.perf_counter()
        model = factory()
        wall.append(time.perf_counter() - t0)
    return {"tag": tag, "best": min(wall), "logbeta": model.state.get_Elogbeta().copy(),
            "c_v": CoherenceModel(model=model, texts=texts, dictionary=dictionary,
                                  coherence="c_v").get_coherence()}


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    passes = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 50
    workers = min(11, (os.cpu_count() or 4) - 1)

    dictionary = Dictionary.load(str(PROJ / "id2word.dict"))
    corpus, texts = load_corpus(dictionary, limit)
    common = dict(num_topics=K, id2word=dictionary, passes=passes, chunksize=chunk,
                  random_state=42, eval_every=0)

    runs = [run("LdaModel", lambda: LdaModel(corpus=corpus, update_every=1, **common),
                corpus, texts, dictionary, K)]
    runs.append(run("w%d upstream" % workers,
                    lambda: LdaMulticore(corpus=corpus, workers=workers, **common),
                    corpus, texts, dictionary, K))
    for tag, w, sync in [("w%d align" % workers, workers, False),
                         ("w%d align sync" % workers, workers, True),
                         ("w1 align sync", 1, True)]:
        ldamulticore._MSTEP_CHUNKS = 1
        ldamulticore._MSTEP_SYNC = sync
        try:
            runs.append(run(tag, lambda w=w: LdaMulticore(corpus=corpus, workers=w, **common),
                            corpus, texts, dictionary, K))
        finally:
            ldamulticore._MSTEP_CHUNKS = None
            ldamulticore._MSTEP_SYNC = False

    ref = runs[0]
    print("%d 篇，K=%d，passes=%d，chunksize=%d，workers=%d" % (len(corpus), K, passes, chunk, workers))
    print("%-18s %7s %11s %9s %9s %8s" % ("配置", "耗时s", "expElogbeta差", "top10同序", "top10配对", "c_v"))
    for r in runs:
        diff = np.mean(np.abs(np.exp(r["logbeta"]) - np.exp(ref["logbeta"])))
        print("%-18s %7.2f %11.2e %9.3f %9.3f %8.4f" % (
            r["tag"], r["best"], diff, aligned_overlap(top_ids_by(ref), top_ids_by(r)),
            best_overlap(ref["logbeta"], r["logbeta"]), r["c_v"]))


def top_ids_by(r):
    lg = r["logbeta"]
    return [set(np.argsort(-row)[:10].tolist()) for row in np.exp(lg)]


if __name__ == "__main__":
    main()
