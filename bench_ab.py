# -*- coding: utf-8 -*-
"""逐个训练 N 个模型并打印每个耗时，用于新旧实现对照。

用法：python bench_ab.py <workers> <N>
第一个数反映冷启动成本，后面的数反映池复用后的稳态成本。
"""
import json
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent


def main():
    workers, n = int(sys.argv[1]), int(sys.argv[2])
    from pylda.corpora import Dictionary
    from pylda.models import LdaMulticore

    texts = json.loads((BASE / "LDA主题建模标准模板" / "output_pylda"
                        / "corpus_tokens.json").read_text(encoding="utf-8"))
    d = Dictionary(texts)
    d.filter_extremes(no_below=10, no_above=0.5)
    bow = [d.doc2bow(t) for t in texts]

    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        LdaMulticore(corpus=bow, num_topics=3, id2word=d, passes=8, random_state=42,
                     chunksize=1000, workers=workers, eval_every=None)
        times.append(time.perf_counter() - t0)
    print("w=%d 每模型耗时 %s" % (workers, " ".join("%.2f" % t for t in times)))


if __name__ == "__main__":
    main()
