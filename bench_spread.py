# -*- coding: utf-8 -*-
"""连续训练 N 个同参数模型，各自存 expElogbeta，用来量化多 worker 场景的浮点波动。

用法：python bench_spread.py <workers> <N> <前缀>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def main():
    workers, n, prefix = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    from pylda.corpora import Dictionary
    from pylda.models import LdaMulticore

    texts = json.loads((BASE / "LDA主题建模标准模板" / "output_pylda"
                        / "corpus_tokens.json").read_text(encoding="utf-8"))
    d = Dictionary(texts)
    d.filter_extremes(no_below=10, no_above=0.5)
    bow = [d.doc2bow(t) for t in texts]

    times = []
    for i in range(n):
        t0 = time.perf_counter()
        m = LdaMulticore(corpus=bow, num_topics=3, id2word=d, passes=8, random_state=42,
                         chunksize=1000, workers=workers, eval_every=None)
        times.append(time.perf_counter() - t0)
        np.save(BASE / "bench_out" / ("%s_%d.npy" % (prefix, i)), m.expElogbeta.copy())
    print("w=%d %s 耗时 %s" % (workers, prefix, " ".join("%.2f" % t for t in times)))


if __name__ == "__main__":
    main()
