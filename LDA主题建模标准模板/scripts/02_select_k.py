# -*- coding: utf-8 -*-
"""02 主题数K选择：k=2~20 分别训练LDA，计算c_v一致性与困惑度，绘制左右子图曲线并选出最优K。

支持人工指定主题数：`--k 3` 时跳过自动择优、直接采用该 K（若已有指标 CSV 则复用，不重训），
脚本自动最优仅作为参考记入 best_k.json。
"""
import argparse
import json
import math
import os

import pandas as pd
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaMulticore
from loguru import logger

from lda_utils import OUTPUT_DIR, ensure_dirs

K_MIN, K_MAX = 2, 20
PASSES = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="随机数种子（默认42）")
    ap.add_argument("--k", type=int, default=None,
                    help="人工指定主题数K（跳过自动择优；已有指标CSV时直接复用，不重训）")
    ap.add_argument("--recompute", action="store_true",
                    help="配合--k使用时仍重新扫描K=2~20的指标")
    args = ap.parse_args()
    random_state = args.seed

    ensure_dirs()
    metrics_path = OUTPUT_DIR / "K值选择指标.csv"
    if args.k is not None and metrics_path.exists() and not args.recompute:
        df = pd.read_csv(metrics_path)
        if args.k in set(df["K"].astype(int)):
            logger.info(f"复用已有指标 {metrics_path.name}（K=2~{int(df['K'].max())}）")
        else:
            logger.warning(f"{metrics_path.name} 中不含 K={args.k}，重新扫描全部K")
            df = _scan_k(random_state)
    else:
        df = _scan_k(random_state)

    auto = df.sort_values(
        by=["coherence_cv", "perplexity"], ascending=[False, True]
    ).iloc[0]
    auto_k = int(auto["K"])

    if args.k is None:
        chosen_k = auto_k
        criterion = "coherence_cv最大优先，困惑度作为同等一致时的次级判据"
    else:
        chosen_k = int(args.k)
        criterion = (f"人工指定 K={chosen_k}；脚本自动最优为 K={auto_k}"
                     f"（coherence={auto['coherence_cv']:.4f}、perplexity={auto['perplexity']:.2f}），仅作参考")
    row = df.loc[df["K"].astype(int) == chosen_k].iloc[0]

    (OUTPUT_DIR / "best_k.json").write_text(
        json.dumps({
            "best_k": chosen_k,
            "selection": "manual" if args.k is not None else "auto",
            "auto_best_k": auto_k,
            "seed": random_state,
            "coherence_cv": float(row["coherence_cv"]),
            "perplexity": float(row["perplexity"]),
            "criterion": criterion,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tag = "人工指定" if args.k is not None else "最优"
    logger.success(
        f"{tag}K={chosen_k} (coherence={row['coherence_cv']:.4f}, "
        f"perplexity={row['perplexity']:.2f})；自动最优K={auto_k}"
    )

    _plot_curves(df, chosen_k, auto_k, manual=args.k is not None)


def _scan_k(random_state: int) -> pd.DataFrame:
    """扫描 K=2~20，训练LDA并计算一致性与困惑度，保存词典/BoW与指标CSV。"""
    corpus = json.loads((OUTPUT_DIR / "corpus_tokens.json").read_text(encoding="utf-8"))
    logger.info(f"加载分词语料 {len(corpus)} 篇 | seed={random_state}")

    dictionary = Dictionary(corpus)
    dictionary.filter_extremes(no_below=10, no_above=0.5)
    dictionary.compactify()
    bow = [dictionary.doc2bow(t) for t in corpus]
    vocab_size = len(dictionary)
    logger.info(f"词典规模 {vocab_size}")

    from gensim.corpora import MmCorpus
    dictionary.save(str(OUTPUT_DIR / "id2word.dict"))
    MmCorpus.serialize(str(OUTPUT_DIR / "corpus_bow.mm"), bow)
    logger.info("词典与BoW语料已保存")

    workers = max(1, (os.cpu_count() or 4) - 1)
    rows = []
    for k in range(K_MIN, K_MAX + 1):
        model = LdaMulticore(
            corpus=bow,
            num_topics=k,
            id2word=dictionary,
            passes=PASSES,
            random_state=random_state,
            chunksize=1000,
            workers=workers,
            eval_every=None,
        )
        lp = model.log_perplexity(bow)
        perplexity = math.exp(-lp)
        cm = CoherenceModel(
            model=model, texts=corpus, dictionary=dictionary,
            coherence="c_v", processes=4,
        )
        coherence = cm.get_coherence()
        rows.append({"K": k, "coherence_cv": coherence, "perplexity": perplexity})
        logger.info(f"k={k:2d}  coherence={coherence:.4f}  perplexity={perplexity:.2f}")

    df = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "K值选择指标.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return df


def _plot_curves(df: pd.DataFrame, chosen_k: int, auto_k: int = None, manual: bool = False):
    import matplotlib.pyplot as plt
    from lda_utils import setup_matplotlib_chinese

    setup_matplotlib_chinese()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    xmin, xmax = df["K"].min(), df["K"].max()
    xspan = xmax - xmin

    def _safe_label(ax, x, y, text):
        if x - xmin < xspan * 0.25:
            dx, ha = 12, "left"
        elif xmax - x < xspan * 0.25:
            dx, ha = -12, "right"
        else:
            dx, ha = 0, "center"
        ymin, ymax = ax.get_ylim()
        if y >= ymin + (ymax - ymin) * 0.75:
            dy, va = -10, "top"
        else:
            dy, va = 12, "bottom"
        ax.annotate(
            text, (x, y), textcoords="offset points",
            xytext=(dx, dy), ha=ha, va=va, color="white", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.35", fc="#c53030", ec="none"),
            zorder=6,
        )

    ax1.plot(df["K"], df["coherence_cv"], marker="o", color="#2b6cb0", lw=2,
             label="coherence (c_v)")
    b1 = df.loc[df["K"].astype(int) == chosen_k].iloc[0]
    ax1.scatter([chosen_k], [b1["coherence_cv"]], s=160, color="#c53030", zorder=5,
                label=f"{'选定' if manual else '最优'} K={chosen_k}")
    _safe_label(ax1, chosen_k, b1["coherence_cv"],
                f"{'人工选定' if manual else '最优'} K={chosen_k}\ncoherence={b1['coherence_cv']:.3f}")
    _mark_auto_ref(ax1, df, auto_k, "coherence_cv", chosen_k)
    ax1.set_xlabel("主题数 K")
    ax1.set_ylabel("一致性 Coherence (c_v)")
    ax1.set_title("主题一致性曲线")
    ax1.set_xticks(df["K"])
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", fontsize=9, framealpha=0.9)

    ax2.plot(df["K"], df["perplexity"], marker="s", color="#2f855a", lw=2,
             label="perplexity")
    b2 = df.loc[df["K"].astype(int) == chosen_k].iloc[0]
    ax2.scatter([chosen_k], [b2["perplexity"]], s=160, color="#c53030", zorder=5,
                label=f"{'选定' if manual else '最优'} K={chosen_k}")
    _safe_label(ax2, chosen_k, b2["perplexity"],
                f"{'人工选定' if manual else '最优'} K={chosen_k}\nperplexity={b2['perplexity']:.1f}")
    _mark_auto_ref(ax2, df, auto_k, "perplexity", chosen_k)
    ax2.set_xlabel("主题数 K")
    ax2.set_ylabel("困惑度 Perplexity (越低越好)")
    ax2.set_title("模型困惑度曲线")
    ax2.set_xticks(df["K"])
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper left", fontsize=9, framealpha=0.9)

    note = f"（人工选定 K={chosen_k}；灰空心=脚本自动最优 K={auto_k}）" if manual else "（k=2~20）"
    fig.suptitle(f"LDA 主题数选择：一致性与困惑度{note}", fontsize=14)
    fig.tight_layout()
    out = OUTPUT_DIR / "K值选择_一致性与困惑度曲线.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.success(f"曲线图已保存 {out}")


def _mark_auto_ref(ax, df: pd.DataFrame, auto_k, col: str, chosen_k: int):
    """人工指定K时，用灰空心圆标出脚本自动最优K作为参考。"""
    if auto_k is None or int(auto_k) == int(chosen_k):
        return
    r = df.loc[df["K"].astype(int) == int(auto_k)].iloc[0]
    ax.scatter([int(auto_k)], [r[col]], s=170, facecolors="none", edgecolors="#718096",
               linewidths=1.8, zorder=4, label=f"自动最优 K={int(auto_k)}")


if __name__ == "__main__":
    main()
