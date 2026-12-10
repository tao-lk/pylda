# -*- coding: utf-8 -*-
"""跨版本单进程对照：gensim 4.3.3 与 pylda 4.4.0 在 workers=1 下是否逐位相同。

分两次进程调用，因为两者不能同时从同一 PYTHONPATH 解析：
    set PYTHONPATH=F:\gensim-develop & python scripts\probe_cross_version.py --lib pylda
    set PYTHONPATH= & python scripts\probe_cross_version.py --lib gensim

结果写入 output_probe/expElogbeta_<lib>.npy，另打印 log_perplexity 的可复现精度。
"""
import argparse
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "output_probe"
TOKENS = BASE / "output_pylda" / "corpus_tokens.json"

PASSES = 8
NUM_TOPICS = 3
SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", choices=["gensim", "pylda"], required=True)
    args = ap.parse_args()

    if args.lib == "gensim":
        import gensim
        from gensim.corpora import Dictionary
        from gensim.models import LdaMulticore
    else:
        import pylda as gensim
        from pylda.corpora import Dictionary
        from pylda.models import LdaMulticore

    texts = json.loads(TOKENS.read_text(encoding="utf-8"))
    d = Dictionary(texts)
    d.filter_extremes(no_below=10, no_above=0.5)
    bow = [d.doc2bow(t) for t in texts]

    m = LdaMulticore(corpus=bow, num_topics=NUM_TOPICS, id2word=d, passes=PASSES,
                     random_state=SEED, chunksize=1000, workers=1, eval_every=None)

    OUT.mkdir(exist_ok=True)
    np.save(OUT / f"expElogbeta_{args.lib}.npy", m.expElogbeta)
    lp = m.log_perplexity(bow)
    print(f"{args.lib} {gensim.__version__}  workers=1  词典 {len(d)}  "
          f"log_perplexity={lp!r}  perplexity={np.exp(-lp)!r}")
    print("top5 主题词：")
    for t in range(NUM_TOPICS):
        print("  ", [w for w, _ in m.show_topic(t, topn=5)])


if __name__ == "__main__":
    main()
