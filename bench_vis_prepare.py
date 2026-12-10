# -*- coding: utf-8 -*-
"""量化 pylda.vis.prepare 的耗时结构。

case1 用模板项目的真实模型，K=3、词表 480。
case2 用合成分布放大到 K=20、词表 20000，看耗时随规模的增长点。

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe bench_vis_prepare.py
"""
import cProfile
import json
import pstats
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
PROJ = BASE / "LDA主题建模标准模板" / "output_pylda"


def real_inputs():
    from pylda.corpora import Dictionary
    from pylda.models import LdaModel

    model = LdaModel.load(str(PROJ / "lda_model"))
    d = model.id2word
    texts = json.loads((PROJ / "corpus_tokens.json").read_text(encoding="utf-8"))
    bow = [d.doc2bow(t) for t in texts]
    # get_topics 返回的已经是归一化的主题-词概率，不要再取 exp
    ttd = np.asarray(model.get_topics(), dtype=float)
    dtd = np.array([model.get_document_topics(x, minimum_probability=0.0) and
                    [p for _, p in model.get_document_topics(x, minimum_probability=0.0)]
                    for x in bow])
    dtd = dtd / dtd.sum(axis=1, keepdims=True)
    lengths = np.array([sum(c for _, c in doc) for doc in bow], dtype=float)
    vocab = [d[i] for i in range(len(d))]
    tf = np.zeros(len(d))
    for doc in bow:
        for i, c in doc:
            tf[i] += c
    return ttd, dtd, lengths, vocab, tf


def synth_inputs(K, V, N, seed=0):
    rng = np.random.default_rng(seed)
    ttd = rng.random((K, V)) ** 4
    ttd /= ttd.sum(axis=1, keepdims=True)
    dtd = rng.random((N, K))
    dtd /= dtd.sum(axis=1, keepdims=True)
    lengths = rng.integers(50, 500, size=N).astype(float)
    vocab = ["词%d" % i for i in range(V)]
    tf = rng.integers(1, 100, size=V).astype(float)
    return ttd, dtd, lengths, vocab, tf


def main():
    from pylda.vis import prepare

    cases = [("真实 K=3 V=480", real_inputs()), ("合成 K=20 V=20000", synth_inputs(20, 20000, 3000))]
    for name, args in cases:
        t0 = time.perf_counter()
        data = prepare(*args, R=30, lambda_step=0.01, n_jobs=-1)
        dt = time.perf_counter() - t0
        js = data.to_json()
        print("%s prepare %.2fs，JSON %.1f MB，tinfo %d 行，token.table %d 行"
              % (name, dt, len(js) / 1024 / 1024, len(data.topic_info), len(data.token_table)))

    print("\n合成用例的分函数耗时")
    pr = cProfile.Profile()
    pr.enable()
    prepare(*cases[1][1], R=30, lambda_step=0.01, n_jobs=-1)
    pr.disable()
    stats = pstats.Stats(pr)
    stats.sort_stats("cumulative").print_stats(12)


if __name__ == "__main__":
    main()
