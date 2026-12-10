# -*- coding: utf-8 -*-
"""窗口大小与 workers 的取舍曲线，口径固定为上游的 chunksize*workers。

用法：
    D:\\Python38\\python.exe bench_workers_sweep.py [篇数] [K] [passes] [chunksize]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from pylda.corpora import Dictionary
from pylda.models import CoherenceModel, LdaModel, LdaMulticore

PROJ = Path(r"F:\gensim-develop\LDA主题建模标准模板\output_pylda")
STEPS = {"n": 0}
ORIG = LdaModel.do_mstep


def wrapped(self, rho, other, extra_pass=False):
    STEPS["n"] += 1
    return ORIG(self, rho, other, extra_pass)


def top_sets(logbeta, n=10):
    return [set(np.argsort(-r)[:n].tolist()) for r in np.exp(logbeta)]


def best_overlap(la, lb, n=10):
    pa, pb = np.exp(la), np.exp(lb)
    na = pa / np.linalg.norm(pa, axis=1, keepdims=True)
    nb = pb / np.linalg.norm(pb, axis=1, keepdims=True)
    sim = na @ nb.T
    ta, tb = top_sets(la, n), top_sets(lb, n)
    return sum(len(ta[i] & tb[int(np.argmax(sim[i]))]) for i in range(len(pa))) / (len(pa) * n)


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    passes = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 100

    d = Dictionary.load(str(PROJ / "id2word.dict"))
    texts = json.loads((PROJ / "corpus_tokens.json").read_text(encoding="utf-8"))[:limit]
    corpus = [d.doc2bow(t) for t in texts]
    kw = dict(num_topics=K, id2word=d, passes=passes, chunksize=chunk,
              random_state=42, eval_every=0)

    LdaModel.do_mstep = wrapped
    try:
        STEPS["n"] = 0
        t0 = time.perf_counter()
        ref = LdaModel(corpus, update_every=1, **kw)
        t_ref = time.perf_counter() - t0
        ref_steps = STEPS["n"]
        ref_lb = ref.state.get_Elogbeta().copy()
        ref_cv = CoherenceModel(model=ref, texts=texts, dictionary=d,
                                coherence="c_v").get_coherence()

        print("%d 篇，K=%d，passes=%d，chunksize=%d" % (len(corpus), K, passes, chunk))
        print("%-16s %6s %7s %8s %11s %9s %8s" % ("配置", "窗口", "M步", "耗时s", "expElogbeta差", "top10配对", "c_v"))
        print("%-16s %6s %7d %8.2f %11s %9s %8.4f" % (
            "LdaModel", chunk, ref_steps, t_ref, "-", "-", ref_cv))
        for w in (11, 6, 3, 1):
            # 先跑一个 60 篇的小模型，把该 worker 数的进程池拉起来，否则计时全被冷启动吃掉
            LdaMulticore(corpus[:60], workers=w, num_topics=K, id2word=d, passes=1,
                         chunksize=chunk, random_state=42, eval_every=0)
            STEPS["n"] = 0
            t0 = time.perf_counter()
            m = LdaMulticore(corpus, workers=w, **kw)
            dt = time.perf_counter() - t0
            lb = m.state.get_Elogbeta()
            cv = CoherenceModel(model=m, texts=texts, dictionary=d,
                                coherence="c_v").get_coherence()
            print("%-16s %6d %7d %8.2f %11.2e %9.3f %8.4f" % (
                "Multicore w=%d" % w, chunk * w, STEPS["n"], dt,
                np.mean(np.abs(np.exp(lb) - np.exp(ref_lb))),
                best_overlap(ref_lb, lb), cv))
    finally:
        LdaModel.do_mstep = ORIG


if __name__ == "__main__":
    main()
