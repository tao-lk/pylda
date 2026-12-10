# -*- coding: utf-8 -*-
"""语料探查：jieba分词并统计词频，输出到 scratch/词频探查.txt 供停用词表人工筛选。"""
import re
import unicodedata
from collections import Counter
from pathlib import Path

import jieba
import pandas as pd
from loguru import logger

logger.info("读取语料")
df = pd.read_excel("data/LDA数据.xlsx")
docs = df["内容"].astype(str).tolist()

# 零宽字符与不可见格式字符（U+200B-U+200F, U+FEFF）
ZW_SET = set(map(chr, list(range(0x200B, 0x2010)) + [0xFEFF]))
ZW_TABLE = {ord(ch): None for ch in ZW_SET}

logger.info("分词统计")
counter = Counter()
for doc in docs:
    doc = doc.translate(ZW_TABLE)
    for tok in jieba.cut(doc):
        tok = tok.strip()
        if tok:
            counter[tok] += 1

out = Path("scratch")
out.mkdir(exist_ok=True)
lines = []
lines.append("=== 多字中文词 Top 400 ===")
multi = [(w, c) for w, c in counter.most_common() if len(w) >= 2 and re.fullmatch("[一-鿿]+", w)]
for w, c in multi[:400]:
    lines.append(f"{c}\t{w}")
lines.append("")
lines.append("=== 单字词 Top 80 ===")
single = [(w, c) for w, c in counter.most_common() if len(w) == 1]
for w, c in single[:80]:
    lines.append(f"{c}\t{w}")
lines.append("")
lines.append("=== 含非中文字符的词 Top 80 ===")
noncn = [(w, c) for w, c in counter.most_common() if not re.fullmatch("[一-鿿]+", w) and len(w) >= 2]
for w, c in noncn[:80]:
    lines.append(f"{c}\t{w}")
(out / "词频探查.txt").write_text("\n".join(lines), encoding="utf-8")
logger.success(f"总词型 {len(counter)}，已写入 scratch/词频探查.txt")
