# -*- coding: utf-8 -*-
"""真实扫描负载：K=2 到 20，每个 K 训练一次并算 c_v，对比优化前后的总耗时。

优化前按历史脚本的配置跑，即 LdaMulticore(workers=11) 加 CoherenceModel(processes=4)；
优化后同样配置，只是包内部不再为小语料启动多余的进程。

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe bench_scan.py
"""
import json
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent


def main():
    from pylda.corpora import Dictionary
    from pylda.models import CoherenceModel, LdaMulticore

    texts = json.loads((BASE / "LDA主题建模标准模板" / "output_pylda"
                        / "corpus_tokens.json").read_text(encoding="utf-8"))
    d = Dictionary(texts)
    d.filter_extremes(no_below=10, no_above=0.5)
    bow = [d.doc2bow(t) for t in texts]
    print(f"语料 {len(bow)} 篇，词典 {len(d)} 词，扫描 K=2 到 20")

    t0 = time.perf_counter()
    train_total = cv_total = ppl_total = 0.0
    for k in range(2, 21):
        t1 = time.perf_counter()
        m = LdaMulticore(corpus=bow, num_topics=k, id2word=d, passes=8, random_state=42,
                         chunksize=1000, workers=11, eval_every=None)
        train_total += time.perf_counter() - t1
        t1 = time.perf_counter()
        m.log_perplexity(bow)
        ppl_total += time.perf_counter() - t1
        t1 = time.perf_counter()
        CoherenceModel(model=m, texts=texts, dictionary=d, coherence="c_v",
                       processes=4).get_coherence()
        cv_total += time.perf_counter() - t1
    total = time.perf_counter() - t0
    print(f"  训练 {train_total:7.1f}s  困惑度 {ppl_total:6.1f}s  c_v {cv_total:6.1f}s")
    print(f"  合计 {total:7.1f}s，约 {total / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
