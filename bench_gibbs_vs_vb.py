# -*- coding: utf-8 -*-
"""同一份语料上对比现有的 online 变分贝叶斯与 collapsed Gibbs 采样。

pylda 的 LdaModel 实现的是 Hoffman 2010 的 online 变分贝叶斯，不是 Gibbs。这里补一个
标准 collapsed Gibbs 作对照，比较耗时与主题质量，主题质量用 c_v 一致性衡量，与推理方式无关。

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe bench_gibbs_vs_vb.py
"""
import json
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
NUM_TOPICS = 5
PASSES = 5
GIBBS_SWEEPS = 100
CASES = [300, 2000]
TOP_N = 10


def build(num_docs):
    from pylda.corpora import Dictionary

    texts = json.loads((BASE / "LDA主题建模标准模板" / "output_pylda"
                        / "corpus_tokens.json").read_text(encoding="utf-8"))[:num_docs]
    d = Dictionary(texts)
    d.filter_extremes(no_below=2, no_above=0.5)
    return texts, d, [d.doc2bow(t) for t in texts]


def flatten(bow):
    docs, words = [], []
    for doc_id, doc in enumerate(bow):
        for word_id, count in doc:
            for _ in range(int(count)):
                docs.append(doc_id)
                words.append(word_id)
    return np.array(docs, dtype=np.int64), np.array(words, dtype=np.int64)


def run_gibbs(bow, vocab_size, sweeps, alpha, eta, seed=42):
    rng = np.random.default_rng(seed)
    doc_of, word_of = flatten(bow)
    n_docs = len(bow)
    K = len(alpha)
    n_dk = np.zeros((n_docs, K), dtype=np.int64)
    n_wk = np.zeros((vocab_size, K), dtype=np.int64)
    n_k = np.zeros(K, dtype=np.int64)
    z = rng.integers(0, K, size=len(doc_of))
    for i in range(len(doc_of)):
        k = z[i]
        n_dk[doc_of[i], k] += 1
        n_wk[word_of[i], k] += 1
        n_k[k] += 1

    t0 = time.perf_counter()
    for _ in range(sweeps):
        for i in range(len(doc_of)):
            d, w, k = doc_of[i], word_of[i], z[i]
            n_dk[d, k] -= 1
            n_wk[w, k] -= 1
            n_k[k] -= 1
            p = (n_wk[w] + eta) / (n_k + vocab_size * eta) * (n_dk[d] + alpha)
            p /= p.sum()
            k = int(rng.choice(K, p=p))
            z[i] = k
            n_dk[d, k] += 1
            n_wk[w, k] += 1
            n_k[k] += 1
    elapsed = time.perf_counter() - t0
    phi = (n_wk + eta) / (n_k + vocab_size * eta)
    return phi.T, elapsed, len(doc_of)


def topics_of(beta, d, n=TOP_N):
    words = np.array([d[i] for i in range(len(d))])
    return [[str(w) for w in words[np.argsort(beta[k])[::-1][:n]]] for k in range(beta.shape[0])]


def cv(topics, texts, d):
    from pylda.models import CoherenceModel

    return CoherenceModel(topics=topics, texts=texts, dictionary=d, coherence="c_v").get_coherence()


def main():
    from pylda.models import LdaModel

    for num_docs in CASES:
        texts, d, bow = build(num_docs)
        K = NUM_TOPICS
        alpha = np.full(K, 1.0 / K)
        eta = 1.0 / K
        print("\n=== %d 篇，词表 %d，非零词项 %d，K=%d ==="
              % (len(bow), len(d), sum(len(x) for x in bow), K))

        t0 = time.perf_counter()
        vb = LdaModel(corpus=bow, id2word=d, num_topics=K, passes=PASSES,
                      random_state=42, eval_every=None)
        vb_time = time.perf_counter() - t0
        vb_topics = topics_of(vb.expElogbeta, d)
        print("online 变分贝叶斯  %d 轮 pass：%.2fs，c_v %.4f" % (PASSES, vb_time, cv(vb_topics, texts, d)))

        for sweeps in (GIBBS_SWEEPS, GIBBS_SWEEPS * 5):
            beta, dt, tokens = run_gibbs(bow, len(d), sweeps, alpha, eta)
            gt = topics_of(beta, d)
            print("collapsed Gibbs  %4d 轮 sweep：%.2fs，c_v %.4f，每轮 %.1f ms，%d 个词例"
                  % (sweeps, dt, cv(gt, texts, d), dt / sweeps * 1000, tokens))

        print("VB 主题前 10 词：%s" % " / ".join(vb_topics[0]))
        print("Gibbs 主题前 10 词：%s" % " / ".join(topics_of(beta, d)[0]))


if __name__ == "__main__":
    main()
