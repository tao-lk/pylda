# -*- coding: utf-8 -*-
"""检验 LDA 推理是否真的只按非零词项计算，以及稠密化会付什么代价。

做法：保持每篇文档的非零词项数不变，只把词项 id 拉开成更大的词表，
观察单篇推理耗时是否随词表规模上涨。若耗时基本不变，说明计算量由 nnz 决定而不是由 V 决定。

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe bench_sparsity.py
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse

BASE = Path(__file__).resolve().parent
NUM_TOPICS = 10
NUM_DOCS = 1000
REPEAT = 3


def best_time(fn, repeat=REPEAT):
    best = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


def main():
    from pylda.corpora import Dictionary
    from pylda.models import LdaModel

    texts = json.loads((BASE / "LDA主题建模标准模板" / "output_pylda"
                        / "corpus_tokens.json").read_text(encoding="utf-8"))
    d = Dictionary(texts)
    d.filter_extremes(no_below=10, no_above=0.5)
    base_bow = [d.doc2bow(t) for t in texts]
    nnz = sum(len(doc) for doc in base_bow)
    avg_nnz = nnz / len(base_bow)
    print("语料 %d 篇，词表 %d，非零词项合计 %d，平均每篇 %.1f 个"
          % (len(base_bow), len(d), nnz, avg_nnz))

    chunk = base_bow[:NUM_DOCS]
    vocab = len(d)

    print("\n同一批 %d 篇文档，只放大词表规模，nnz 固定" % NUM_DOCS)
    print("%8s %8s %10s %12s %14s" % ("词表V", "id步长", "推理耗时", "单篇微秒", "expElogbeta"))
    rows = []
    for stride in (1, 10, 100, 1000):
        V = (vocab - 1) * stride + 1
        corpus = [[(i * stride, c) for i, c in doc] for doc in chunk]
        id2word = {i * stride: str(i) for i in range(vocab)}
        model = LdaModel(id2word=id2word, num_topics=NUM_TOPICS, random_state=42,
                         dtype=np.float32, eval_every=None)
        dt = best_time(lambda: model.inference(corpus))
        beta_mb = model.expElogbeta.nbytes / 1024 / 1024
        rows.append((V, stride, dt, dt / NUM_DOCS * 1e6, beta_mb, corpus, model))
        print("%8d %8d %9.1fms %11.1f %12.5f MB" % (V, stride, dt * 1000, dt / NUM_DOCS * 1e6, beta_mb))

    print("\n稠密化的代价，以 V=%d 为例" % rows[-1][0])
    V, stride, sparse_ms, per_doc_us, beta_mb, corpus, model = rows[-1]
    n = len(corpus)
    dense_mb = n * V * 4 / 1024 / 1024
    bow_bytes = sum(len(doc) * 3 * 8 + len(doc) * 56 for doc in corpus)
    print("  稀疏 BOW 估算内存 %8.2f MB，按非零词项的元组开销算" % (bow_bytes / 1024 / 1024))
    print("  稠密 float32 矩阵 %8.2f MB，%d 篇 x %d 词" % (dense_mb, n, V))
    print("  稠密矩阵膨胀倍数 %.0f 倍" % (dense_mb * 1024 * 1024 / bow_bytes))

    X = np.zeros((n, V), dtype=np.float32)
    for r, doc in enumerate(corpus):
        for i, c in doc:
            X[r, i] = c
    beta = model.expElogbeta
    dt_dense = best_time(lambda: np.exp(X @ beta.T))
    print("  稠密一次 phi 内积 %8.1f ms" % (dt_dense * 1000))
    print("  稀疏整段推理     %8.1f ms，含 50 轮迭代" % (sparse_ms * 1000))
    print("  稠密的单轮成本已经是稀疏整段推理的 %.1f 倍" % (dt_dense / sparse_ms))

    print("\n同一批文档在进程间传输的开销，BOW 列表对比 CSC")
    Xc = sparse.vstack([
        sparse.csr_matrix((np.array([c for _, c in doc], dtype=np.float32),
                           (np.zeros(len(doc), dtype=np.int32), np.array([i for i, _ in doc], dtype=np.int32))),
                          shape=(1, V), dtype=np.float32)
        for doc in corpus
    ]).tocsc()

    def bow_bytes(docs):
        n = 0
        for doc in docs:
            n += 56 + len(doc) * (56 + 8)
        return n

    def csc_bytes(m):
        return m.data.nbytes + m.indices.nbytes + m.indptr.nbytes

    import pickle
    bow_p = len(pickle.dumps(corpus, protocol=4))
    csc_p = len(pickle.dumps(Xc, protocol=4))
    t_bow = best_time(lambda: pickle.loads(pickle.dumps(corpus, protocol=4)))
    t_csc = best_time(lambda: pickle.loads(pickle.dumps(Xc, protocol=4)))
    print("  BOW 列表  序列化 %.2f MB，反序列化 %.1f ms" % (bow_p / 1024 / 1024, t_bow * 1000))
    print("  CSC 矩阵  序列化 %.2f MB，反序列化 %.1f ms" % (csc_p / 1024 / 1024, t_csc * 1000))
    print("  实测体积比 %.1f 倍" % (bow_p / csc_p))

    t0 = time.perf_counter()
    for doc in corpus:
        sparse.csr_matrix((np.array([c for _, c in doc], dtype=np.float32),
                           (np.zeros(len(doc), dtype=np.int32), np.array([i for i, _ in doc], dtype=np.int32))),
                          shape=(1, V), dtype=np.float32)
    print("  BOW 转 CSC 单篇合计 %.1f ms" % ((time.perf_counter() - t0) * 1000))


if __name__ == "__main__":
    main()
