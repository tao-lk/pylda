# -*- coding: utf-8 -*-
"""05 主题词云：每个主题一张词云图，基于该主题全部文档的语料高频词（过滤泛词/低频词/单字/非中文）。"""
import argparse
import json
from collections import Counter

from gensim.models import LdaModel
from loguru import logger
from wordcloud import WordCloud

from lda_utils import (CN_PATTERN, OUTPUT_DIR, WC_DIR, ensure_dirs,
                       find_chinese_font, load_stopwords_all)

MIN_COUNT = 5
MAX_WORDS = 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="随机数种子（控制词云布局，默认42）")
    args = ap.parse_args()

    ensure_dirs()
    model = LdaModel.load(str(OUTPUT_DIR / "lda_model"))
    corpus = json.loads((OUTPUT_DIR / "corpus_tokens.json").read_text(encoding="utf-8"))

    from gensim.corpora import MmCorpus
    bow_corpus = MmCorpus(str(OUTPUT_DIR / "corpus_bow.mm"))
    stop = load_stopwords_all()
    font = find_chinese_font()

    topic_docs = {t: [] for t in range(model.num_topics)}
    for doc_id, d in enumerate(bow_corpus):
        topics = model.get_document_topics(d, minimum_probability=0)
        dom = max(topics, key=lambda x: x[1])[0]
        topic_docs[dom].append(doc_id)

    for t, doc_ids in topic_docs.items():
        counter = Counter()
        for doc_id in doc_ids:
            counter.update(corpus[doc_id])
        filtered = {
            w: c for w, c in counter.most_common()
            if c >= MIN_COUNT and len(w) >= 2
            and CN_PATTERN.fullmatch(w) and w not in stop
        }
        if not filtered:
            logger.warning(f"主题{t + 1} 无可用词，跳过词云")
            continue
        top_items = dict(list(filtered.items())[:MAX_WORDS])
        wc = WordCloud(
            font_path=font,
            width=1400,
            height=900,
            background_color="white",
            max_words=MAX_WORDS,
            prefer_horizontal=0.9,
            collocations=False,
            random_state=args.seed,
        ).generate_from_frequencies(top_items)
        out = WC_DIR / f"topic_{t + 1:02d}_词云.png"
        wc.to_file(str(out))
        top5 = "、".join(list(filtered.keys())[:5])
        logger.info(f"主题{t + 1}: 文档{len(doc_ids)}篇 | 词云词型{len(filtered)} | Top5 {top5} → {out.name}")

    logger.success(f"全部词云已保存至 {WC_DIR}")


if __name__ == "__main__":
    main()
