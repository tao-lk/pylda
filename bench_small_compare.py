# -*- coding: utf-8 -*-
"""小数据上对比 gensim 与 pylda 的 LdaModel、LdaMulticore。

同一份语料、同一组参数、同一个 random_state。每项跑 REPEAT 次，分别记录首次耗时、
最快耗时，并给出同一实现内部各次结果之间的最大差，用来判断两个包之间的差异是否超过
多进程本身的不确定性。

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe bench_small_compare.py
"""
import json
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
NUM_DOCS = 300
NUM_TOPICS = 5
PASSES = 5
CHUNKSIZE = 50
REPEAT = 4


def load_corpus():
    from pylda.corpora import Dictionary

    texts = json.loads((BASE / "LDA主题建模标准模板" / "output_pylda"
                        / "corpus_tokens.json").read_text(encoding="utf-8"))[:NUM_DOCS]
    d = Dictionary(texts)
    d.filter_extremes(no_below=2, no_above=0.5)
    return texts, d, [d.doc2bow(t) for t in texts]


def top_words(beta, d, n=10):
    words = np.array([d[i] for i in range(len(d))])
    return [set(words[np.argsort(beta[k])[::-1][:n]]) for k in range(beta.shape[0])]


def pairwise_max(betas):
    return max(float(np.max(np.abs(a - b)))
               for i, a in enumerate(betas) for b in betas[i + 1:])


def main():
    import gensim
    import pylda

    texts, d, bow = load_corpus()
    common = dict(num_topics=NUM_TOPICS, passes=PASSES, chunksize=CHUNKSIZE,
                  random_state=42, eval_every=None)
    print("语料 %d 篇，词典 %d 词，K=%d，passes=%d，chunksize=%d，每项 %d 次"
          % (len(bow), len(d), NUM_TOPICS, PASSES, CHUNKSIZE, REPEAT))

    cases = [
        ("gensim LdaModel", lambda c, dd: gensim.models.LdaModel(corpus=c, id2word=dd, **common)),
        ("pylda  LdaModel", lambda c, dd: pylda.models.LdaModel(corpus=c, id2word=dd, **common)),
        ("gensim LdaMulticore w=11", lambda c, dd: gensim.models.LdaMulticore(corpus=c, id2word=dd, workers=11, **common)),
        ("pylda  LdaMulticore w=11", lambda c, dd: pylda.models.LdaMulticore(corpus=c, id2word=dd, workers=11, **common)),
        ("pylda  LdaMulticore w=1", lambda c, dd: pylda.models.LdaMulticore(corpus=c, id2word=dd, workers=1, **common)),
    ]

    gathered = []
    for name, factory in cases:
        times, betas = [], []
        for _ in range(REPEAT):
            t0 = time.perf_counter()
            m = factory(bow, d)
            times.append(time.perf_counter() - t0)
            betas.append(m.expElogbeta.copy())
        gathered.append((name, times, betas))

    ref = gathered[0][2][0]
    ref_top = top_words(ref, d)
    print("\n%-26s %9s %9s %10s %11s %8s" % ("实现", "首次", "最快", "与gensim", "自身波动", "top10重合"))
    for name, times, betas in gathered:
        diff = float(np.max(np.abs(betas[0] - ref)))
        spread = pairwise_max(betas) if len(betas) > 1 else 0.0
        ov = np.mean([len(a & b) / 10.0 for a, b in zip(top_words(betas[0], d), ref_top)])
        print("%-26s %8.2fs %8.2fs %10.3e %11.3e %7.1f%%"
              % (name, times[0], min(times), diff, spread, ov * 100))

    print("\n两个包同一类实现之间的差")
    for a, b in [(2, 3), (0, 1)]:
        cross = max(float(np.max(np.abs(x - y)))
                    for x in gathered[a][2] for y in gathered[b][2])
        print("  %-26s vs %-26s %.3e" % (gathered[a][0], gathered[b][0], cross))


if __name__ == "__main__":
    main()
