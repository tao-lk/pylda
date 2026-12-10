# -*- coding: utf-8 -*-
"""诊断进程池绑定与派发，超时自动打印各线程栈。"""
import faulthandler
import json
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent


def main():
    faulthandler.dump_traceback_later(60, repeat=False)
    from pylda.corpora import Dictionary
    from pylda.models import ldamulticore
    from pylda.models import LdaMulticore

    texts = json.loads((BASE / "LDA主题建模标准模板" / "output_pylda"
                        / "corpus_tokens.json").read_text(encoding="utf-8"))
    d = Dictionary(texts)
    d.filter_extremes(no_below=10, no_above=0.5)
    bow = [d.doc2bow(t) for t in texts]

    model = LdaMulticore(num_topics=3, id2word=d, workers=2, passes=1,
                         random_state=42, eval_every=None)
    print("模型对象已建，开始取池", flush=True)
    t0 = time.perf_counter()
    entry = ldamulticore._shared_pool(2)
    print("池已建 %.2fs，队列 maxsize=%s" % (time.perf_counter() - t0,
                                             entry["job_queue"]._maxsize), flush=True)
    t0 = time.perf_counter()
    ok = ldamulticore._bind(entry, model, 2)
    print("绑定结果 %s，耗时 %.2fs，ack 到 %d 个进程" % (
        ok, time.perf_counter() - t0, len(entry["bound"])), flush=True)

    t0 = time.perf_counter()
    m = LdaMulticore(corpus=bow, num_topics=3, id2word=d, passes=1, random_state=42,
                     chunksize=1000, workers=2, eval_every=None)
    print("完整训练一次 %.2fs" % (time.perf_counter() - t0), flush=True)


if __name__ == "__main__":
    main()
