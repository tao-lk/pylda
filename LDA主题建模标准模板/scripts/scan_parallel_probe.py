# -*- coding: utf-8 -*-
"""验证「K 之间并行」是否比「模型内部多进程」更快且数值不变。

现状是 02 每次训练一个 K、模型内部开 11 个 worker；本机实测这种切分反而更慢，
因为单篇文档只有几十微秒的计算量，摊不平进程派发成本。
本脚本改成每个 K 用一个单进程 LdaModel，K 与 K 之间用进程池并行，
因此既拿到并行度，又保持单进程的确定性。

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe scripts\scan_parallel_probe.py
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
TOKENS = BASE / "output_pylda" / "corpus_tokens.json"
KS = list(range(2, 21))
PASSES = 8
SEED = 42
CHUNKSIZE = 1000

_CACHE = {}


def build():
    from pylda.corpora import Dictionary
    texts = json.loads(TOKENS.read_text(encoding="utf-8"))
    d = Dictionary(texts)
    d.filter_extremes(no_below=10, no_above=0.5)
    bow = [d.doc2bow(t) for t in texts]
    return texts, d, bow


def _init(texts):
    from pylda.corpora import Dictionary
    d = Dictionary(texts)
    d.filter_extremes(no_below=10, no_above=0.5)
    _CACHE["texts"] = texts
    _CACHE["d"] = d
    _CACHE["bow"] = [d.doc2bow(t) for t in texts]


def run_k(k):
    from pylda.models import CoherenceModel, LdaModel
    texts, d, bow = _CACHE["texts"], _CACHE["d"], _CACHE["bow"]
    t0 = time.perf_counter()
    m = LdaModel(corpus=bow, num_topics=k, id2word=d, passes=PASSES,
                 random_state=SEED, chunksize=CHUNKSIZE, eval_every=None)
    t1 = time.perf_counter()
    m.log_perplexity(bow)
    t2 = time.perf_counter()
    cv = CoherenceModel(model=m, texts=texts, dictionary=d, coherence="c_v",
                        processes=1).get_coherence()
    t3 = time.perf_counter()
    return {"K": k, "coherence_cv": cv, "train": t1 - t0, "ppl": t2 - t1, "cv": t3 - t2}


def main():
    texts, d, bow = build()
    _CACHE.update({"texts": texts, "d": d, "bow": bow})
    print(f"语料 {len(bow)} 篇，词典 {len(d)} 词，K={KS[0]} 到 {KS[-1]}，passes={PASSES}")

    t0 = time.perf_counter()
    seq = [run_k(k) for k in KS]
    seq_total = time.perf_counter() - t0
    print(f"\n串行单进程，每个 K 一个进程            {seq_total:7.1f}s")

    results = {}
    for workers in (4, 11):
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(texts,)) as ex:
            rows = list(ex.map(run_k, KS))
        dt = time.perf_counter() - t0
        results[workers] = rows
        print(f"K 之间并行，进程池 {workers:>2} 个                {dt:7.1f}s")

    print("\n=== 数值一致性，以串行为基准")
    base = {r["K"]: r["coherence_cv"] for r in seq}
    for workers, rows in results.items():
        worst = max(abs(r["coherence_cv"] - base[r["K"]]) for r in rows)
        print(f"  进程池 {workers:>2}：c_v 最大绝对差 {worst:.3e}")

    print("\n=== 单个 K 的平均耗时构成")
    for label, rows in [("串行", seq), ("并行 11", results[11])]:
        tr = sum(r["train"] for r in rows) / len(rows)
        tp = sum(r["ppl"] for r in rows) / len(rows)
        tc = sum(r["cv"] for r in rows) / len(rows)
        print(f"  {label:<8}训练 {tr:5.2f}s  困惑度 {tp:5.2f}s  c_v {tc:5.2f}s")

    best = min(base.items(), key=lambda kv: -kv[1])
    print(f"\n最优 K 仍为 {best[0]}，c_v={best[1]!r}")

    import pandas as pd
    out = pd.DataFrame(results[11]).drop(columns=["train", "ppl", "cv"])
    out.to_csv(BASE / "output_prof" / "K指标_单进程并行.csv", index=False, encoding="utf-8-sig")

    ref_path = BASE / "output" / "K值选择指标.csv"
    if ref_path.exists():
        ref = pd.read_csv(ref_path).rename(columns={"coherence_cv": "c_v_历史11进程"})
        cmp = out.rename(columns={"coherence_cv": "c_v_单进程"})
        cmp = ref[["K", "c_v_历史11进程"]].merge(cmp[["K", "c_v_单进程"]], on="K")
        cmp["差值"] = cmp["c_v_单进程"] - cmp["c_v_历史11进程"]
        print("\n=== c_v 对比，历史 11 进程 对 单进程")
        print(cmp.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        hist_best = int(ref.loc[ref["c_v_历史11进程"].idxmax(), "K"])
        new_best = int(cmp.loc[cmp["c_v_单进程"].idxmax(), "K"])
        print(f"历史最优 K={hist_best}，单进程最优 K={new_best}")


if __name__ == "__main__":
    main()
