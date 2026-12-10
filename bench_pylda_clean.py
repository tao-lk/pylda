# -*- coding: utf-8 -*-
"""可重复的 pylda 性能基线：每项重复多次，取最小值与中位数。

上一轮测到 LdaMulticore(workers=11) 33s，本轮同配置只 8.57s，
差异来自机器负载，所以这里每项重复 3 次并报最小值。

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe bench_pylda_clean.py
"""
import json
import statistics
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
TOKENS = BASE / "LDA主题建模标准模板" / "output_pylda" / "corpus_tokens.json"
REPEAT = 3


def load():
    from pylda.corpora import Dictionary
    texts = json.loads(TOKENS.read_text(encoding="utf-8"))
    d = Dictionary(texts)
    d.filter_extremes(no_below=10, no_above=0.5)
    return texts, d, [d.doc2bow(t) for t in texts]


def bench(label, fn, repeat=REPEAT):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    print(f"  {label:<42}最小 {min(times):6.2f}s  中位 {statistics.median(times):6.2f}s  "
          f"三次 {[round(t, 2) for t in times]}")
    return min(times)


def main():
    from pylda.models import CoherenceModel, LdaModel, LdaMulticore

    texts, d, bow = load()
    print(f"语料 {len(bow)} 篇，词典 {len(d)} 词，每项重复 {REPEAT} 次")

    print("\n=== 一、训练，K=3，passes=8，chunksize=1000")
    base = bench("LdaModel 单进程", lambda: LdaModel(
        corpus=bow, num_topics=3, id2word=d, passes=8, random_state=42,
        chunksize=1000, eval_every=None))
    for workers in (2, 4, 11):
        bench(f"LdaMulticore workers={workers}", lambda w=workers: LdaMulticore(
            corpus=bow, num_topics=3, id2word=d, passes=8, random_state=42,
            chunksize=1000, workers=w, eval_every=None))

    print("\n=== 二、一致性 c_v，同一个模型")
    model = LdaModel(corpus=bow, num_topics=3, id2word=d, passes=8, random_state=42,
                     chunksize=1000, eval_every=None)
    for proc in (1, 4, 11):
        bench(f"CoherenceModel processes={proc}", lambda p=proc: CoherenceModel(
            model=model, texts=texts, dictionary=d, coherence="c_v",
            processes=p).get_coherence(), repeat=2)

    print("\n=== 三、困惑度")
    bench("log_perplexity", lambda: model.log_perplexity(bow))

    print(f"\n参照：单进程训练最小 {base:.2f}s")


if __name__ == "__main__":
    main()
