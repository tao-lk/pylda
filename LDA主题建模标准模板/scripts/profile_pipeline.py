# -*- coding: utf-8 -*-
"""逐阶段计时：找出流水线里真正吃时间的位置。

不重写业务逻辑：导出步骤直接调用 03 模块里的函数，其余复用 lda_utils 与 pylda 的原调用，
因此测出来的分布就是真实分布。K 扫描部分在 K=2、3、8、20 四个点上实测后线性拟合，
再折算到 K=2 到 K=20 全区间，避免只测一个 K 带来的偏差。
产物写入 output_prof，不碰 output 与 output_pylda。

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe scripts\profile_pipeline.py
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
os.environ["LDA_OUTPUT_DIR"] = str(BASE / "output_prof")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from loguru import logger  # noqa: E402

from lda_utils import (DATA_XLSX, OUTPUT_DIR, ensure_dirs,  # noqa: E402
                       load_domain_stopwords, load_general_stopwords,
                       load_synonym_map, tokenize)

PROF_DIR = OUTPUT_DIR
K_POINTS = (2, 3, 8, 20)
K_RANGE = range(2, 21)
WORKERS = max(1, (os.cpu_count() or 4) - 1)

records = []


def timed(stage, step, key, fn, *a, k=None, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    dt = time.perf_counter() - t0
    records.append({"阶段": stage, "子步骤": step, "键": key, "K": k, "耗时s": dt})
    tag = f"K={k}" if k else ""
    print(f"  {stage:<10}{step:<36}{tag:<6}{dt:8.2f}s")
    return out


def load_script_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ensure_dirs()
    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    m03 = load_script_module("final_model_mod", "03_final_model.py")

    from pylda.corpora import Dictionary, MmCorpus
    from pylda.models import CoherenceModel, LdaMulticore

    print("\n=== 01 预处理")
    df = timed("01 预处理", "读取 Excel", "one", pd.read_excel, DATA_XLSX)
    docs = df["内容"].astype(str).tolist()
    stop = timed("01 预处理", "加载停用词表 四表通用加领域", "one",
                 lambda: load_general_stopwords() | load_domain_stopwords())
    syn = timed("01 预处理", "加载同义词映射", "one", load_synonym_map)

    def do_tokenize():
        return [t for t in (tokenize(d, stop, syn) for d in docs) if t]

    texts = timed("01 预处理", "jieba 分词清洗 6103 篇", "one", do_tokenize)
    timed("01 预处理", "写 corpus_tokens.json", "one",
          lambda: (PROF_DIR / "corpus_tokens.json").write_text(
              json.dumps(texts, ensure_ascii=False), encoding="utf-8"))

    print("\n=== 02 向量化与 K 扫描")
    d = timed("02 K 扫描", "建词典", "one", Dictionary, texts)
    timed("02 K 扫描", "词典 filter_extremes", "one", d.filter_extremes,
          no_below=10, no_above=0.5)
    bow = timed("02 K 扫描", "doc2bow 全量 5942 篇", "one",
                lambda: [d.doc2bow(t) for t in texts])

    for k in K_POINTS:
        m = timed("02 K 扫描", "LdaMulticore 训练 passes=8", "scan_train", LdaMulticore,
                  k=k, corpus=bow, num_topics=k, id2word=d, passes=8, random_state=42,
                  chunksize=1000, workers=WORKERS, eval_every=None)
        timed("02 K 扫描", "log_perplexity", "scan_ppl", m.log_perplexity, bow, k=k)
        timed("02 K 扫描", "CoherenceModel c_v processes=4", "scan_cv",
              lambda mm=m: CoherenceModel(model=mm, texts=texts, dictionary=d,
                                          coherence="c_v", processes=4).get_coherence(), k=k)

    timed("02 K 扫描", "MmCorpus 序列化", "one", MmCorpus.serialize,
          str(PROF_DIR / "corpus_bow.mm"), bow)
    d.save(str(PROF_DIR / "id2word.dict"))

    print("\n=== 03 最终模型")
    final = timed("03 最终模型", "LdaMulticore 训练 passes=15", "final_train", LdaMulticore,
                  corpus=bow, num_topics=3, id2word=d, passes=15, random_state=42,
                  chunksize=1000, workers=WORKERS, eval_every=None)
    timed("03 最终模型", "模型落盘", "one", final.save, str(PROF_DIR / "lda_model"))
    bow_mm = MmCorpus(str(PROF_DIR / "corpus_bow.mm"))

    from lda_utils import prepare_pyldavis
    import pyLDAvis
    vis = timed("03 最终模型", "prepare_pyldavis 含全量推断", "one",
                prepare_pyldavis, final, bow_mm, d, mds="mmds", sort_topics=False)
    timed("03 最终模型", "pyLDAvis 写 HTML", "one",
          pyLDAvis.save_html, vis, str(PROF_DIR / "pyLDAvis气泡图.html"))
    timed("03 最终模型", "导出文档主题分布", "one",
          m03._export_doc_topic, final, bow_mm, 3)
    timed("03 最终模型", "导出主题词权重表", "one", m03._export_topic_words, final, 3)

    print("\n=== 05 词云")
    def dominant_topics():
        out = {t: [] for t in range(final.num_topics)}
        for doc_id, doc in enumerate(bow_mm):
            topics = final.get_document_topics(doc, minimum_probability=0)
            out[max(topics, key=lambda x: x[1])[0]].append(doc_id)
        return out

    topic_docs = timed("05 词云", "5942 次 get_document_topics 定归属", "one", dominant_topics)

    from collections import Counter
    from wordcloud import WordCloud
    from lda_utils import CN_PATTERN, load_stopwords_all, find_chinese_font
    stop_all = load_stopwords_all()
    font = find_chinese_font()
    docs_of_t0 = topic_docs[0]

    def one_wordcloud():
        counter = Counter()
        for doc_id in docs_of_t0:
            counter.update(texts[doc_id])
        filtered = {w: c for w, c in counter.most_common()
                    if c >= 5 and len(w) >= 2 and CN_PATTERN.fullmatch(w) and w not in stop_all}
        wc = WordCloud(font_path=font, width=1400, height=900, background_color="white",
                       max_words=200, prefer_horizontal=0.9, collocations=False,
                       random_state=42).generate_from_frequencies(dict(list(filtered.items())[:200]))
        wc.to_file(str(PROF_DIR / "词云_probe.png"))

    timed("05 词云", "统计词频并渲染词云，单张", "wc", one_wordcloud)

    report()


def _fit_scan(df, key):
    sub = df[df["键"] == key].dropna(subset=["K"])
    coef = np.polyfit(sub["K"].astype(float), sub["耗时s"], 1)
    return float(sum(np.polyval(coef, k) for k in K_RANGE)), coef


def report():
    df = pd.DataFrame(records)

    scan_train, c_train = _fit_scan(df, "scan_train")
    scan_ppl, c_ppl = _fit_scan(df, "scan_ppl")
    scan_cv, c_cv = _fit_scan(df, "scan_cv")

    def one(key):
        return float(df[df["键"] == key]["耗时s"].sum())

    def pick(step):
        return float(df[df["子步骤"] == step]["耗时s"].sum())

    rows = [
        ("02 K 扫描", "LdaMulticore 训练 K=2 到 20 共 19 次", scan_train, 19),
        ("02 K 扫描", "CoherenceModel c_v K=2 到 20 共 19 次", scan_cv, 19),
        ("03 最终模型", "LdaMulticore 训练 passes=15", one("final_train"), 1),
        ("02 K 扫描", "log_perplexity K=2 到 20 共 19 次", scan_ppl, 19),
        ("03 最终模型", "prepare_pyldavis 含全量推断", pick("prepare_pyldavis 含全量推断"), 1),
        ("05 词云", "统计词频并渲染词云 3 张", one("wc") * 3, 3),
        ("01 预处理", "jieba 分词清洗 6103 篇", pick("jieba 分词清洗 6103 篇"), 1),
        ("03 最终模型", "导出文档主题分布", pick("导出文档主题分布"), 1),
        ("05 词云", "5942 次 get_document_topics 定归属", pick("5942 次 get_document_topics 定归属"), 1),
        ("01 预处理", "读取 Excel", pick("读取 Excel"), 1),
        ("02 K 扫描", "建词典与 doc2bow", float(
            df[df["子步骤"].isin(["建词典", "词典 filter_extremes", "doc2bow 全量 5942 篇"])]["耗时s"].sum()), 1),
        ("03 最终模型", "pyLDAvis 写 HTML", pick("pyLDAvis 写 HTML"), 1),
        ("03 最终模型", "导出主题词权重表", pick("导出主题词权重表"), 1),
        ("02 K 扫描", "MmCorpus 序列化", pick("MmCorpus 序列化"), 1),
        ("03 最终模型", "模型落盘", pick("模型落盘"), 1),
        ("01 预处理", "加载停用词与同义词", float(
            df[df["子步骤"].isin(["加载停用词表 四表通用加领域", "加载同义词映射"])]["耗时s"].sum()), 1),
        ("01 预处理", "写 corpus_tokens.json", pick("写 corpus_tokens.json"), 1),
    ]

    out = pd.DataFrame(rows, columns=["阶段", "子步骤", "合计耗时s", "次数"])
    out = out.sort_values("合计耗时s", ascending=False).reset_index(drop=True)
    total = out["合计耗时s"].sum()
    out["占比%"] = out["合计耗时s"] / total * 100
    out["累计占比%"] = out["占比%"].cumsum()
    out["排名"] = range(1, len(out) + 1)
    out = out[["排名", "阶段", "子步骤", "次数", "合计耗时s", "占比%", "累计占比%"]]
    out.round(2).to_csv(PROF_DIR / "耗时排名.csv", index=False, encoding="utf-8-sig")

    print("\n=== 折算到整条流水线的耗时排名")
    print(f"{'排名':<4}{'阶段':<12}{'子步骤':<36}{'次数':>4}{'合计s':>9}{'占比':>8}{'累计':>8}")
    for _, r in out.iterrows():
        print(f"{r['排名']:<4}{r['阶段']:<12}{r['子步骤']:<36}{r['次数']:>4}"
              f"{r['合计耗时s']:>9.1f}{r['占比%']:>7.1f}%{r['累计占比%']:>7.1f}%")
    print(f"\n折算总计 {total:.0f}s，约 {total / 60:.1f} 分钟")

    print("\n=== 按性质归并")
    groups = {
        "模型训练": scan_train + one("final_train"),
        "一致性 c_v": scan_cv,
        "困惑度": scan_ppl,
    }
    groups["其余全部"] = total - sum(groups.values())
    for name, v in sorted(groups.items(), key=lambda x: -x[1]):
        print(f"  {name:<10}{v:>8.1f}s  {v / total * 100:>6.1f}%")

    print("\n=== 拟合参数，用于外推到其它 K 范围")
    for label, coef in (("训练", c_train), ("c_v", c_cv), ("困惑度", c_ppl)):
        print(f"  {label:<6} 耗时 ≈ {coef[0]:.3f}×K + {coef[1]:.2f} 秒")
    print(f"\n已写入 {PROF_DIR / '耗时排名.csv'}")


if __name__ == "__main__":
    main()
