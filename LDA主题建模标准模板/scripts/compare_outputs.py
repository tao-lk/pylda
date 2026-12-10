# -*- coding: utf-8 -*-
"""比对 gensim 参考产物与 pylda 复现产物。

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe scripts\compare_outputs.py

逐项检查：语料与 BoW 的字节、词典语义、K 选择指标、最终模型参数、文档主题分布、
主题词权重、质量检查报告、归属统计、best_k.json。数值列按 rtol=0 atol=0 判定，
即要求逐位相同；不要求相同的项单独说明原因。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
REF = BASE / "output"
NEW = BASE / "output_pylda"

results = []


def record(name, ok, detail=""):
    results.append((name, "一致" if ok else "不一致", detail))
    print(f"[{'OK ' if ok else 'DIFF'}] {name}  {detail}")


def bytes_equal(name):
    a, b = REF / name, NEW / name
    if not a.exists() or not b.exists():
        record(name, False, "文件缺失")
        return
    ba, bb = a.read_bytes(), b.read_bytes()
    record(name, ba == bb, f"{len(ba)}B / {len(bb)}B")


def cmp_frame(name, key=None, float_cols=None):
    a = pd.read_csv(REF / name)
    b = pd.read_csv(NEW / name)
    if list(a.columns) != list(b.columns):
        record(name, False, f"列名不同 {list(a.columns)} vs {list(b.columns)}")
        return
    if key:
        a = a.sort_values(key).reset_index(drop=True)
        b = b.sort_values(key).reset_index(drop=True)
    if len(a) != len(b):
        record(name, False, f"行数 {len(a)} vs {len(b)}")
        return

    diffs = []
    for col in a.columns:
        if col in (float_cols or a.select_dtypes("number").columns):
            va = a[col].to_numpy(dtype=float)
            vb = b[col].to_numpy(dtype=float)
            d = float(np.max(np.abs(va - vb))) if len(va) else 0.0
            if d != 0.0:
                diffs.append(f"{col} 最大绝对差 {d:.3e}")
        else:
            ne = int((a[col].astype(str) != b[col].astype(str)).sum())
            if ne:
                diffs.append(f"{col} 有 {ne} 处文本不同")
    record(name, not diffs, "; ".join(diffs) if diffs else f"{len(a)} 行逐位相同")


def main():
    print("=== 一、字节级产物")
    for f in ("corpus_tokens.json", "corpus_bow.mm", "corpus_bow.mm.index"):
        bytes_equal(f)

    print("\n=== 二、词典语义")
    from gensim.corpora import Dictionary as GDict
    from pylda.corpora import Dictionary as PDict
    gd = GDict.load(str(REF / "id2word.dict"))
    pd_ = PDict.load(str(NEW / "id2word.dict"))
    same_t2i = gd.token2id == pd_.token2id
    same_cfs = gd.cfs == pd_.cfs
    record("id2word.dict token2id", same_t2i, f"{len(gd.token2id)} 词")
    record("id2word.dict cfs", same_cfs, f"总频次 {sum(gd.cfs.values())} / {sum(pd_.cfs.values())}")
    record("id2word.dict num_docs", gd.num_docs == pd_.num_docs, f"{gd.num_docs} / {pd_.num_docs}")

    print("\n=== 三、K 选择")
    cmp_frame("K值选择指标.csv", key="K")
    bj_a = json.loads((REF / "best_k.json").read_text(encoding="utf-8"))
    bj_b = json.loads((NEW / "best_k.json").read_text(encoding="utf-8"))
    same = all(bj_a.get(k) == bj_b.get(k) for k in ("best_k", "selection", "auto_best_k", "seed"))
    record("best_k.json 选择结果", same, f"ref={bj_a.get('best_k')}/{bj_a.get('selection')} new={bj_b.get('best_k')}/{bj_b.get('selection')}")
    for k in ("coherence_cv", "perplexity"):
        if k in bj_a and k in bj_b:
            d = abs(float(bj_a[k]) - float(bj_b[k]))
            record(f"best_k.json {k}", d == 0.0, f"{bj_a[k]} vs {bj_b[k]}")

    print("\n=== 四、最终模型")
    from gensim.models import LdaModel as GLda
    from pylda.models import LdaModel as PLda
    from gensim.corpora import MmCorpus as GMm
    from pylda.corpora import MmCorpus as PMm

    gm = GLda.load(str(REF / "lda_model"))
    pm = PLda.load(str(NEW / "lda_model"))
    gcorpus = GMm(str(NEW / "corpus_bow.mm"))
    pcorpus = PMm(str(NEW / "corpus_bow.mm"))

    record("num_topics", gm.num_topics == pm.num_topics, f"{gm.num_topics} / {pm.num_topics}")
    record("alpha", np.array_equal(np.asarray(gm.alpha), np.asarray(pm.alpha)),
           f"{np.asarray(gm.alpha).tolist()} / {np.asarray(pm.alpha).tolist()}")
    record("eta", np.array_equal(np.asarray(gm.eta), np.asarray(pm.eta)), "")
    record("expElogbeta", np.array_equal(gm.expElogbeta, pm.expElogbeta),
           f"最大绝对差 {np.max(np.abs(gm.expElogbeta - pm.expElogbeta)):.3e}")
    gt, pt = gm.get_topics(), pm.get_topics()
    record("get_topics", np.array_equal(gt, pt), f"最大绝对差 {np.max(np.abs(gt - pt)):.3e}")
    record("log_perplexity", abs(gm.log_perplexity(gcorpus) - pm.log_perplexity(pcorpus)) == 0.0,
           f"{gm.log_perplexity(gcorpus)} vs {pm.log_perplexity(pcorpus)}")
    head = list(range(min(500, len(gcorpus))))
    record("bound 前500篇", abs(gm.bound(gcorpus[head]) - pm.bound(pcorpus[head])) == 0.0,
           f"{gm.bound(gcorpus[head])} vs {pm.bound(pcorpus[head])}")
    sub = list(range(min(300, len(gcorpus))))
    g_gamma, _ = gm.inference(gcorpus[sub])
    p_gamma, _ = pm.inference(pcorpus[sub])
    record("inference 前300篇", np.array_equal(g_gamma, p_gamma),
           f"最大绝对差 {np.max(np.abs(g_gamma - p_gamma)):.3e}")

    print("\n=== 五、派生结果表")
    cmp_frame("主题文档概率分布.csv")
    cmp_frame("主题文档归属统计.csv", key="主题")
    cmp_frame("主题词权重表.csv", key=["主题", "排名"])
    cmp_frame("主题质量检查报告.csv", key=["主题", "排名"])

    print("\n=== 汇总")
    bad = [r for r in results if r[1] != "一致"]
    print(f"共 {len(results)} 项，一致 {len(results) - len(bad)} 项，不一致 {len(bad)} 项")
    for r in bad:
        print(f"  - {r[0]}: {r[2]}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
