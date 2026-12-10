# -*- coding: utf-8 -*-
"""04 主题质量检查：验证各主题Top词不含无意义词/噪声词/泛词/低频词/单字/非中文。"""
import json
from collections import Counter

import pandas as pd
from gensim.models import LdaModel
from loguru import logger

from lda_utils import (CN_PATTERN, OUTPUT_DIR, ensure_dirs,
                       load_stopwords_all)

TOPN = 20
LOW_FREQ_THRESHOLD = 20


def main():
    ensure_dirs()
    model = LdaModel.load(str(OUTPUT_DIR / "lda_model"))
    corpus = json.loads((OUTPUT_DIR / "corpus_tokens.json").read_text(encoding="utf-8"))
    stop = load_stopwords_all()

    freq = Counter()
    doc_freq = Counter()
    for tokens in corpus:
        freq.update(tokens)
        doc_freq.update(set(tokens))

    rows = []
    n_flag = 0
    for t in range(model.num_topics):
        for rank, (word_id, weight) in enumerate(
            model.get_topic_terms(t, topn=TOPN), start=1
        ):
            w = model.id2word[word_id]
            flags = []
            if len(w) < 2:
                flags.append("单字词")
            if not CN_PATTERN.fullmatch(w):
                flags.append("非中文词")
            if w in stop:
                flags.append("停用词残留")
            if freq[w] < LOW_FREQ_THRESHOLD or doc_freq[w] < 10:
                flags.append(f"低频词(总频{freq[w]}/文档{doc_freq[w]})")
            rows.append({
                "主题": t + 1,
                "排名": rank,
                "词语": w,
                "权重": round(float(weight), 6),
                "总词频": freq[w],
                "文档频次": doc_freq[w],
                "质量标记": ";".join(flags) if flags else "通过",
            })
            if flags:
                n_flag += 1

    df = pd.DataFrame(rows)
    path = OUTPUT_DIR / "主题质量检查报告.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")

    bad = df[df["质量标记"] != "通过"]
    if n_flag == 0:
        logger.success(
            f"质量检查通过：{model.num_topics}个主题 × Top{TOPN}词全部无单字/非中文/停用词残留/"
            f"泛词/低频词（低频阈值：总频<{LOW_FREQ_THRESHOLD} 或 文档频次<10）"
        )
    else:
        logger.warning(f"发现 {n_flag} 个需复核的词，详见 {path.name}")
        for _, r in bad.iterrows():
            logger.warning(
                f"主题{r['主题']} Top{r['排名']} {r['词语']}: {r['质量标记']}"
            )
    logger.info(f"检查报告已写入 {path}")


if __name__ == "__main__":
    main()
