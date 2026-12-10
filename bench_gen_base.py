# -*- coding: utf-8 -*-
"""生成一个模型的 expElogbeta 存盘，用于新旧实现逐位比对。

用法：python bench_gen_base.py <workers> <chunksize> <输出文件名>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def main():
    workers, chunksize, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    from pylda.corpora import Dictionary
    from pylda.models import LdaMulticore

    texts = json.loads((BASE / "LDA主题建模标准模板" / "output_pylda"
                        / "corpus_tokens.json").read_text(encoding="utf-8"))
    d = Dictionary(texts)
    d.filter_extremes(no_below=10, no_above=0.5)
    bow = [d.doc2bow(t) for t in texts]

    best = None
    for _ in range(3):
        t0 = time.perf_counter()
        m = LdaMulticore(corpus=bow, num_topics=3, id2word=d, passes=8, random_state=42,
                         chunksize=chunksize, workers=workers, eval_every=None)
        dt = time.perf_counter() - t0
        if best is None or dt < best[0]:
            best = (dt, m.expElogbeta.copy())
    np.save(BASE / "bench_out" / out, best[1])
    print("w=%d c=%d 最好耗时 %.2fs 已存 %s" % (workers, chunksize, best[0], out))


if __name__ == "__main__":
    main()
