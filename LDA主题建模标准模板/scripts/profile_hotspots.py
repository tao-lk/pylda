# -*- coding: utf-8 -*-
"""函数级热点与并行开销对照。

cProfile 只能看到当前进程，而 LdaMulticore 的数学运算跑在 joblib 子进程里，
所以这里用单进程的 LdaModel 剖析真实计算热点，再单独量化并行与进程池的固定开销。

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe scripts\profile_hotspots.py
"""
import cProfile
import io
import json
import pstats
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
TOKENS = BASE / "output_pylda" / "corpus_tokens.json"
WORKERS = 11

from pylda.corpora import Dictionary  # noqa: E402
from pylda.models import CoherenceModel, LdaModel, LdaMulticore  # noqa: E402


def top(prof, title, n=12):
    buf = io.StringIO()
    pstats.Stats(prof, stream=buf).sort_stats("tottime").print_stats(n)
    print(f"\n=== {title}，按自身耗时排序前 {n} 名")
    started = False
    for line in buf.getvalue().splitlines():
        if "ncalls" in line:
            started = True
        if started:
            print(line)


def timed(label, fn, *a, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    print(f"  {label:<44}{time.perf_counter() - t0:8.2f}s")
    return out


def main():
    texts = json.loads(TOKENS.read_text(encoding="utf-8"))
    d = Dictionary(texts)
    d.filter_extremes(no_below=10, no_above=0.5)
    bow = [d.doc2bow(t) for t in texts]
    print(f"语料 {len(bow)} 篇，词典 {len(d)} 词，K=3，passes=8")

    print("\n=== 一、真实计算热点，单进程 LdaModel")
    prof = cProfile.Profile()
    prof.enable()
    single = LdaModel(corpus=bow, num_topics=3, id2word=d, passes=8,
                      random_state=42, chunksize=1000, eval_every=None)
    prof.disable()
    top(prof, "LdaModel 训练 单进程", n=14)

    print("\n=== 二、并行与进程池的固定开销")
    timed("LdaModel 单进程 passes=8", LdaModel, corpus=bow, num_topics=3,
          id2word=d, passes=8, random_state=42, chunksize=1000, eval_every=None)
    timed("LdaModel 单进程 passes=15", LdaModel, corpus=bow, num_topics=3,
          id2word=d, passes=15, random_state=42, chunksize=1000, eval_every=None)
    timed("LdaMulticore 11 进程 passes=8 首次", LdaMulticore, corpus=bow, num_topics=3,
          id2word=d, passes=8, random_state=42, chunksize=1000, workers=WORKERS,
          eval_every=None)
    timed("LdaMulticore 11 进程 passes=8 第二次", LdaMulticore, corpus=bow, num_topics=3,
          id2word=d, passes=8, random_state=42, chunksize=1000, workers=WORKERS,
          eval_every=None)
    timed("LdaMulticore 11 进程 passes=15", LdaMulticore, corpus=bow, num_topics=3,
          id2word=d, passes=15, random_state=42, chunksize=1000, workers=WORKERS,
          eval_every=None)

    print("\n=== 三、一致性 c_v 的 processes 开销")
    model = single
    scores = {}
    for proc in (1, 2, 4, 4):
        score = timed(f"c_v processes={proc}", lambda p=proc: CoherenceModel(
            model=model, texts=texts, dictionary=d, coherence="c_v", processes=p).get_coherence())
        scores[proc] = score
    print(f"  processes=1 与 4 的结果差 {abs(scores[1] - scores[4]):.3e}")

    print("\n=== 四、workers 与 chunksize 扫描，固定 passes=8")
    for workers, chunk in ((2, 1000), (4, 1000), (8, 1000), (11, 1000),
                           (4, 6000), (11, 6000)):
        timed(f"workers={workers:<3}chunksize={chunk}", LdaMulticore, corpus=bow,
              num_topics=3, id2word=d, passes=8, random_state=42, chunksize=chunk,
              workers=workers, eval_every=None)


if __name__ == "__main__":
    main()
