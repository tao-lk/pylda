# -*- coding: utf-8 -*-
"""用改动前保存的基准数组逐位校验进程池复用，并测出加速比。

基准文件由改动前的代码生成：bench_out/base_w{workers}_c{chunksize}.npy

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe bench_verify_pool.py
"""
import json
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def main():
    from pylda.corpora import Dictionary
    from pylda.models import LdaMulticore

    texts = json.loads((BASE / "LDA主题建模标准模板" / "output_pylda"
                        / "corpus_tokens.json").read_text(encoding="utf-8"))
    d = Dictionary(texts)
    d.filter_extremes(no_below=10, no_above=0.5)
    bow = [d.doc2bow(t) for t in texts]

    # 只有 workers=1 可逐位复现；workers 大于 1 时多进程结果按到达顺序合并，
    # 原版自身每次运行就差 1e-3 量级，不能拿某个基准数组当唯一真值。
    cases = [(1, 1000), (1, 2000), (1, 10000)]
    print("用例  耗时  与基准最大差")
    for workers, chunk in cases:
        t0 = time.perf_counter()
        m = LdaMulticore(corpus=bow, num_topics=3, id2word=d, passes=8, random_state=42,
                         chunksize=chunk, workers=workers, eval_every=None)
        dt = time.perf_counter() - t0
        base = np.load(BASE / "bench_out" / ("base_w%d_c%d.npy" % (workers, chunk)))
        worst = float(np.max(np.abs(m.expElogbeta - base)))
        print("w=%d c=%-6d %5.2fs   %.3e" % (workers, chunk, dt, worst))

    print("\n连续训练 19 个模型，测复用后的总耗时")
    t0 = time.perf_counter()
    for k in range(2, 21):
        LdaMulticore(corpus=bow, num_topics=k, id2word=d, passes=8, random_state=42,
                     chunksize=1000, workers=11, eval_every=None)
    total = time.perf_counter() - t0
    print("19 个模型合计 %.1fs，单模型平均 %.2fs" % (total, total / 19))


if __name__ == "__main__":
    main()
