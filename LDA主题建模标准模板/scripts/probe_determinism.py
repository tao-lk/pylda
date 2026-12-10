# -*- coding: utf-8 -*-
"""判定差异来源：包替换带来的差异，还是 LdaMulticore 多进程本身的不确定性。

在同进程内用完全相同的参数分别训练 gensim 与 pylda 的 LdaMulticore：
  A 组 workers=1    单进程，无调度顺序问题
  B 组 workers=11   与流水线一致，每种包各跑两次
每组比较 expElogbeta 与 get_topics 的最大绝对差。

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe scripts\probe_determinism.py
"""
import json
import os
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
TOKENS = BASE / "output_pylda" / "corpus_tokens.json"

PASSES = 8
NUM_TOPICS = 3
SEED = 42
WORKERS = max(1, (os.cpu_count() or 4) - 1)


def build_corpus():
    from pylda.corpora import Dictionary
    texts = json.loads(TOKENS.read_text(encoding="utf-8"))
    d = Dictionary(texts)
    d.filter_extremes(no_below=10, no_above=0.5)
    return texts, d, [d.doc2bow(t) for t in texts]


def train(model_cls, dictionary, bow, workers):
    return model_cls(
        corpus=bow, num_topics=NUM_TOPICS, id2word=dictionary,
        passes=PASSES, random_state=SEED, chunksize=1000,
        workers=workers, eval_every=None,
    )


def diff(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def main():
    from gensim.models import LdaMulticore as G
    from pylda.models import LdaMulticore as P

    texts, d, bow = build_corpus()
    print(f"语料 {len(bow)} 篇，词典 {len(d)} 词，workers={WORKERS}，passes={PASSES}，K={NUM_TOPICS}")

    print("\n--- A 组 workers=1，单进程")
    g1 = train(G, d, bow, 1)
    p1 = train(P, d, bow, 1)
    print(f"gensim vs pylda  expElogbeta 最大绝对差 {diff(g1.expElogbeta, p1.expElogbeta):.3e}")
    print(f"gensim vs pylda  get_topics  最大绝对差 {diff(g1.get_topics(), p1.get_topics()):.3e}")
    print(f"gensim vs pylda  alpha 相同  {np.array_equal(np.asarray(g1.alpha), np.asarray(p1.alpha))}")
    print(f"gensim vs pylda  log_perplexity 差 {abs(g1.log_perplexity(bow) - p1.log_perplexity(bow)):.3e}")

    print("\n--- B 组 workers=11，与流水线一致")
    g2, g3 = train(G, d, bow, WORKERS), train(G, d, bow, WORKERS)
    p2, p3 = train(P, d, bow, WORKERS), train(P, d, bow, WORKERS)
    print(f"gensim 自己跑两次   expElogbeta 最大绝对差 {diff(g2.expElogbeta, g3.expElogbeta):.3e}")
    print(f"pylda  自己跑两次   expElogbeta 最大绝对差 {diff(p2.expElogbeta, p3.expElogbeta):.3e}")
    print(f"gensim vs pylda     expElogbeta 最大绝对差 {diff(g2.expElogbeta, p2.expElogbeta):.3e}")

    print("\n--- C 组 一致性 c_v，processes 影响")
    from gensim.models import CoherenceModel as GC
    from pylda.models import CoherenceModel as PC
    for proc in (1, 4):
        cg = GC(model=g2, texts=texts, dictionary=d, coherence="c_v", processes=proc).get_coherence()
        cp = PC(model=p2, texts=texts, dictionary=d, coherence="c_v", processes=proc).get_coherence()
        print(f"processes={proc}  gensim={cg!r}  pylda={cp!r}  差 {abs(cg - cp):.3e}")


if __name__ == "__main__":
    main()
