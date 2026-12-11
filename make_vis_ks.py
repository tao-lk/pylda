# -*- coding: utf-8 -*-
"""同一份语料在不同主题数下的可视化页，用于验收版式与图注。

语料用模板项目的分词结果 corpus_tokens.json，每个 K 现场训练一个 pylda 模型，
再走 prepare 与 prepare_views 出页面，产出 out_vis/主题气泡图_K<K>.html。

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe make_vis_ks.py 3 5 8 12 20
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import pylda.vis
from pylda.corpora import Dictionary
from pylda.models import LdaModel

BASE = Path(__file__).resolve().parent
OUT = BASE / "out_vis"
PROJ = BASE / "LDA主题建模标准模板" / "output_pylda"
SEED = 42


def build(k, texts, bow, id2word):
    """训练一个 K 主题模型，返回 prepare 需要的五个数组。"""
    model = LdaModel(corpus=bow, id2word=id2word, num_topics=k, passes=10, random_state=SEED)
    ttd = np.asarray(model.get_topics(), dtype=float)
    dtd = np.array([[p for _, p in model.get_document_topics(d, minimum_probability=0.0)]
                    for d in bow], dtype=float)
    dtd = dtd / dtd.sum(axis=1, keepdims=True)
    lengths = np.array([sum(c for _, c in doc) for doc in bow], dtype=float)
    vocab = [id2word[i] for i in range(len(id2word))]
    tf = np.zeros(len(id2word))
    for doc in bow:
        for i, c in doc:
            tf[i] += c
    return ttd, dtd, lengths, vocab, tf


def main():
    ks = [int(x) for x in sys.argv[1:]] or [3, 5, 8, 12, 20]
    texts = json.loads((PROJ / "corpus_tokens.json").read_text(encoding="utf-8"))
    id2word = Dictionary(texts)
    bow = [id2word.doc2bow(t) for t in texts]
    OUT.mkdir(exist_ok=True)
    print("语料 %d 篇，词表 %d" % (len(texts), len(id2word)))
    for k in ks:
        t0 = time.perf_counter()
        args = build(k, texts, bow, id2word)
        t1 = time.perf_counter()
        data = pylda.vis.prepare(*args, R=30, lambda_step=0.01)
        views = pylda.vis.prepare_views(args[0], args[1], args[3], args[4], corpus=texts)
        t2 = time.perf_counter()
        html = pylda.vis.prepared_data_to_html(
            data, lang="zh", views=views,
            title="文旅事件主题图谱 K=%d" % k,
            subtitle="语料 %d 篇，K=%d，圆面积表示主题占比" % (len(texts), k),
            caption="语料：模板项目 corpus_tokens.json，模型：pylda LdaModel passes=10 seed=42")
        path = OUT / ("主题气泡图_语料K%d.html" % k)
        path.write_text(html, encoding="utf-8")
        print("K=%-3d 训练 %.1fs  prepare+视图 %.1fs  体积 %.0fKB"
              % (k, t1 - t0, t2 - t1, len(html.encode("utf-8")) / 1024))


if __name__ == "__main__":
    main()
