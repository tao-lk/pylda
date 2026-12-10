# -*- coding: utf-8 -*-
"""逐个点开补充视图页签并截图，顺便把画布上的异常打印出来。"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(r"F:\gensim-develop\out_vis")
HTML = Path(sys.argv[1] if len(sys.argv) > 1 else OUT / "主题气泡图_真实模型.html").as_uri()
STEM = sys.argv[2] if len(sys.argv) > 2 else "real"


def main():
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(channel="msedge")
        pg = b.new_page(viewport={"width": 1440, "height": 1320})
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.on("console", lambda m: errs.append("console:" + m.text) if m.type == "error" else None)
        pg.goto(HTML)
        pg.wait_for_function("window.__ldv")
        pg.wait_for_timeout(700)
        tabs = pg.eval_on_selector_all(".ldv-tabs button", "els => els.map(e => e.dataset.tab)")
        print("页签", tabs)
        for kind in tabs:
            pg.click('.ldv-tabs button[data-tab="%s"]' % kind)
            pg.wait_for_timeout(320)
            box = pg.query_selector("#ldv-canvas").bounding_box()
            pg.screenshot(path=str(OUT / ("view_%s_%s.png" % (STEM, kind))),
                          clip={"x": box["x"] - 2, "y": box["y"] - 2,
                                "width": box["width"] + 4, "height": box["height"] + 4})
            print(kind, "截图完成", box["width"], "x", box["height"])
        print("错误", errs[:5])
        b.close()


if __name__ == "__main__":
    main()
