# -*- coding: utf-8 -*-
"""06 随机种子对比实验：对每个种子跑完整流程(01→05)到独立目录，汇总指标并判定最优种子。

用法:
  python scripts/06_seed_experiment.py --seeds 42 0 1 123 2024   # 逐种子完整流程
  python scripts/06_seed_experiment.py --summarize               # 仅汇总已有结果并画对比图
  python scripts/06_seed_experiment.py --all 42 0 1 123 2024     # 完整流程 + 汇总
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from lda_utils import BASE, ensure_dirs, setup_matplotlib_chinese

SCRIPTS = BASE / "scripts"
OUT_ROOT = BASE / "output"
SEED_ROOT = OUT_ROOT / "种子对比实验"
PIPELINE = ["01_preprocess.py", "02_select_k.py", "03_final_model.py",
            "04_quality_check.py", "05_wordclouds.py"]


def seed_dir(seed: int) -> Path:
    return SEED_ROOT / f"seed_{seed}"


def run_pipeline_for_seed(seed: int):
    """用子进程在独立输出目录跑完整 01→05 流程。"""
    d = seed_dir(seed)
    d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["LDA_OUTPUT_DIR"] = str(d)
    env["PYTHONIOENCODING"] = "utf-8"
    logger.info(f"========== 种子 {seed} 开始完整流程 → {d.name} ==========")
    for script in PIPELINE:
        cmd = [sys.executable, "-X", "utf8", str(SCRIPTS / script), "--seed", str(seed)]
        logger.info(f"[seed {seed}] 运行 {script}")
        r = subprocess.run(cmd, cwd=str(BASE), env=env)
        if r.returncode != 0:
            logger.error(f"[seed {seed}] {script} 失败 (code={r.returncode})")
            return False
    logger.success(f"========== 种子 {seed} 完整流程完成 ==========")
    return True


def _topic_words(model_path: Path, topn=15):
    from gensim.models import LdaModel
    m = LdaModel.load(str(model_path))
    topics = []
    for t in range(m.num_topics):
        words = [m.id2word[w] for w, _ in m.get_topic_terms(t, topn=topn)]
        topics.append(words)
    return topics


def _jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _match_stability(topics_list):
    """跨种子主题稳定性：对每个种子，用贪心把其主题与参考(seed取第一个)主题配对，返回平均最佳Jaccard。"""
    if len(topics_list) < 2:
        return np.nan
    ref = topics_list[0]
    scores = []
    for other in topics_list[1:]:
        used = set()
        pair_scores = []
        for rtopic in ref:
            best, best_j = None, -1
            for j, otopic in enumerate(other):
                if j in used:
                    continue
                jj = _jaccard(rtopic, otopic)
                if jj > best_j:
                    best_j, best = jj, j
            if best is not None:
                used.add(best)
                pair_scores.append(best_j)
        scores.append(float(np.mean(pair_scores)) if pair_scores else 0.0)
    return float(np.mean(scores))


def collect_seed_metrics(seed: int):
    d = seed_dir(seed)
    bk = json.loads((d / "best_k.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(d / "K值选择指标.csv")
    qc = pd.read_csv(d / "主题质量检查报告.csv")
    dt = pd.read_csv(d / "主题文档概率分布.csv")

    # 最终模型一致性/困惑度（在最优K上重算）
    from gensim.corpora import Dictionary, MmCorpus
    from gensim.models import CoherenceModel, LdaModel
    corpus = json.loads((d / "corpus_tokens.json").read_text(encoding="utf-8"))
    dictionary = Dictionary.load(str(d / "id2word.dict"))
    bow = MmCorpus(str(d / "corpus_bow.mm"))
    model = LdaModel.load(str(d / "lda_model"))
    coh = CoherenceModel(model=model, texts=corpus, dictionary=dictionary,
                         coherence="c_v", processes=4).get_coherence()
    perp = float(np.exp(-model.log_perplexity(bow)))

    qc_pass = float((qc["质量标记"] == "通过").mean())
    mean_dom = float(dt["dominant_prob"].mean())
    topic_words = _topic_words(d / "lda_model")

    return {
        "seed": seed,
        "best_k": bk["best_k"],
        "best_k_coherence": bk["coherence_cv"],
        "best_k_perplexity": bk["perplexity"],
        "final_coherence": coh,
        "final_perplexity": perp,
        "qc_pass_rate": qc_pass,
        "mean_dominant_prob": mean_dom,
        "_topic_words": topic_words,
    }


def summarize():
    ensure_dirs()
    seeds = sorted(int(p.name.split("_")[1]) for p in SEED_ROOT.glob("seed_*")
                   if (p / "best_k.json").exists())
    if not seeds:
        logger.error("未找到任何种子结果，请先运行 --all 或 --seeds")
        return
    logger.info(f"汇总种子: {seeds}")

    rows = []
    all_topics = {}
    for s in seeds:
        m = collect_seed_metrics(s)
        all_topics[s] = m.pop("_topic_words")
        rows.append(m)
        logger.info(
            f"seed={s}: best_k={m['best_k']} final_coh={m['final_coherence']:.4f} "
            f"final_perp={m['final_perplexity']:.1f} qc={m['qc_pass_rate']:.0%} "
            f"dom={m['mean_dominant_prob']:.3f}"
        )

    stability = _match_stability([all_topics[s] for s in seeds])
    for r in rows:
        r["topic_stability"] = stability

    df = pd.DataFrame(rows)
    # 综合评分：min-max 归一化后加权（越接近1越好）
    def norm(s, higher_better=True):
        lo, hi = s.min(), s.max()
        if hi - lo < 1e-12:
            return pd.Series(np.ones(len(s)), index=s.index)
        v = (s - lo) / (hi - lo)
        return v if higher_better else 1 - v

    df["score"] = (
        0.35 * norm(df["final_coherence"], True)
        + 0.25 * norm(df["final_perplexity"], False)
        + 0.20 * norm(df["qc_pass_rate"], True)
        + 0.20 * norm(df["mean_dominant_prob"], True)
    ).round(4)

    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    out = SEED_ROOT / "种子对比汇总.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    best = df.iloc[0]
    logger.success(f"最优种子 = {int(best['seed'])} (score={best['score']}, "
                   f"final_coherence={best['final_coherence']:.4f})")
    logger.success(f"汇总表已写入 {out}")

    _plot_comparison(df, all_topics)
    return df


def _plot_comparison(df, all_topics):
    import matplotlib.pyplot as plt
    setup_matplotlib_chinese()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    x = np.arange(len(df))
    labels = [f"seed={int(s)}" for s in df["seed"]]
    colors = ["#c53030" if i == 0 else "#3182ce" for i in range(len(df))]

    axes[0].bar(x, df["final_coherence"], color=colors)
    axes[0].set_title("最终模型一致性 c_v（越高越好）")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=30)

    axes[1].bar(x, df["final_perplexity"], color=colors)
    axes[1].set_title("最终模型困惑度（越低越好）")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=30)

    axes[2].bar(x, df["score"], color=colors)
    axes[2].set_title("综合评分（越高越好，红色=最优）")
    axes[2].set_xticks(x); axes[2].set_xticklabels(labels, rotation=30)

    fig.suptitle(f"随机种子对比实验（综合评分=0.35一致性+0.25困惑度+0.20质检+0.20归属置信度；跨种子主题稳定性Jaccard={df['topic_stability'].iloc[0]:.3f}）",
                 fontsize=12)
    fig.tight_layout()
    out = SEED_ROOT / "种子对比.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.success(f"对比图已保存 {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="要运行的种子列表")
    ap.add_argument("--all", type=int, nargs="*", default=None,
                    help="运行完整流程后自动汇总")
    ap.add_argument("--summarize", action="store_true", help="仅汇总已有结果")
    args = ap.parse_args()

    if args.all is not None:
        seeds = args.all or [42]
        ok = True
        for s in seeds:
            if not run_pipeline_for_seed(s):
                ok = False
        if ok:
            summarize()
    elif args.seeds is not None:
        for s in args.seeds:
            run_pipeline_for_seed(s)
    elif args.summarize:
        summarize()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
