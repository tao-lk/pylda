# -*- coding: utf-8 -*-
"""01 预处理：读取语料 → jieba分词(领域词典) → 单字/非中文过滤 → 同义词归并 → 停用词过滤。"""
import json

import pandas as pd
from loguru import logger
from tqdm import tqdm

from lda_utils import (DATA_XLSX, OUTPUT_DIR, clean_text, ensure_dirs,
                       load_domain_stopwords, load_general_stopwords,
                       load_synonym_map, tokenize)


def main():
    ensure_dirs()
    logger.info("加载停用词表与同义词映射")
    general = load_general_stopwords()
    domain = load_domain_stopwords()
    stop = general | domain
    syn = load_synonym_map()
    logger.info(f"通用停用词 {len(general)} | 领域停用词 {len(domain)} | 同义词映射 {len(syn)}")

    logger.info("读取语料")
    df = pd.read_excel(DATA_XLSX)
    docs = df["内容"].astype(str).tolist()
    logger.info(f"文档总数 {len(docs)}")

    corpus = []
    n_empty = 0
    total_tokens = 0
    for doc in tqdm(docs, desc="分词清洗"):
        tokens = tokenize(doc, stop, syn)
        if not tokens:
            n_empty += 1
            continue
        corpus.append(tokens)
        total_tokens += len(tokens)

    out = OUTPUT_DIR / "corpus_tokens.json"
    out.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    avg_len = total_tokens / max(len(corpus), 1)
    logger.success(
        f"有效文档 {len(corpus)} | 丢弃空文档 {n_empty} | "
        f"总token {total_tokens} | 平均长度 {avg_len:.1f} | 已写入 {out.name}"
    )


if __name__ == "__main__":
    main()
