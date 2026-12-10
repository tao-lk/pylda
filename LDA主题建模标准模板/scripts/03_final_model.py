# -*- coding: utf-8 -*-
"""03 最终模型：以最优K训练LDA，输出pyLDAvis气泡图、文档-主题概率分布CSV、主题文档分布直方图、主题词权重表。"""
import argparse
import json

import pandas as pd
import pyLDAvis
import pyLDAvis.gensim_models as gensimvis
from gensim.corpora import Dictionary, MmCorpus
from gensim.models import LdaMulticore
from loguru import logger

from lda_utils import OUTPUT_DIR, ensure_dirs, setup_matplotlib_chinese

PASSES = 15
TOPN = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="随机数种子（默认42）")
    args = ap.parse_args()
    random_state = args.seed

    ensure_dirs()
    corpus = json.loads((OUTPUT_DIR / "corpus_tokens.json").read_text(encoding="utf-8"))
    dictionary = Dictionary.load(str(OUTPUT_DIR / "id2word.dict"))
    bow = MmCorpus(str(OUTPUT_DIR / "corpus_bow.mm"))
    best_k = json.loads((OUTPUT_DIR / "best_k.json").read_text(encoding="utf-8"))["best_k"]
    logger.info(f"最优K={best_k}，开始训练最终模型 (passes={PASSES}, seed={random_state})")

    import os
    workers = max(1, (os.cpu_count() or 4) - 1)
    model = LdaMulticore(
        corpus=bow,
        num_topics=best_k,
        id2word=dictionary,
        passes=PASSES,
        random_state=random_state,
        chunksize=1000,
        workers=workers,
        eval_every=None,
    )
    model.save(str(OUTPUT_DIR / "lda_model"))
    logger.success("最终模型已保存")

    logger.info("生成 pyLDAvis 气泡图")
    vis = gensimvis.prepare(model, bow, dictionary, mds="mmds", sort_topics=False)
    pyLDAvis.save_html(vis, str(OUTPUT_DIR / "pyLDAvis气泡图.html"))
    logger.success("pyLDAvis 气泡图已保存")

    _export_doc_topic(model, bow, best_k)
    _export_topic_words(model, best_k)


def _export_doc_topic(model, bow, best_k: int):
    logger.info("导出文档-主题概率分布")
    rows = []
    for doc_id, d in enumerate(bow):
        topics = model.get_document_topics(d, minimum_probability=0)
        probs = sorted(topics, key=lambda x: x[0])
        assert len(probs) == best_k
        topic_ids = [t for t, _ in probs]
        pvals = [p for _, p in probs]
        dom_idx = max(range(len(pvals)), key=lambda i: pvals[i])
        row = {
            "doc_id": doc_id,
            "dominant_topic": topic_ids[dom_idx] + 1,
            "dominant_prob": pvals[dom_idx],
        }
        for t, p in probs:
            row[f"主题{t + 1}"] = p
        rows.append(row)
    df = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "主题文档概率分布.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    counts = df["dominant_topic"].value_counts().sort_index()
    _plot_histogram(counts)
    dist_path = OUTPUT_DIR / "主题文档归属统计.csv"
    counts.rename("文档数").rename_axis("主题").to_csv(dist_path, encoding="utf-8-sig")
    logger.success(f"文档-主题概率分布已写入 {csv_path.name}")


def _plot_histogram(counts: pd.Series):
    import matplotlib.pyplot as plt

    setup_matplotlib_chinese()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(counts.index.astype(str), counts.values, color="#3182ce")
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(counts.values) * 0.01,
                str(v), ha="center", va="bottom", fontsize=10)
    ax.set_xlabel("主题（按主导主题归属）")
    ax.set_ylabel("文档数")
    ax.set_title("主题文档归属分布直方图")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = OUTPUT_DIR / "主题文档分布直方图.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.success(f"直方图已保存 {out}")


def _export_topic_words(model, best_k: int):
    logger.info("导出主题词与权重表")
    rows = []
    for t in range(best_k):
        for rank, (word_id, weight) in enumerate(
            model.get_topic_terms(t, topn=TOPN), start=1
        ):
            rows.append({
                "主题": t + 1,
                "排名": rank,
                "词语": model.id2word[word_id],
                "权重": weight,
            })
    df = pd.DataFrame(rows)
    path = OUTPUT_DIR / "主题词权重表.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    logger.success(f"主题词权重表已写入 {path.name}")
    for t in range(best_k):
        words = df[df["主题"] == t + 1]["词语"].tolist()
        logger.info(f"主题{t + 1}: {' / '.join(words[:10])}")


if __name__ == "__main__":
    main()
