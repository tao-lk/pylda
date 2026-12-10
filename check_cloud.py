# -*- coding: utf-8 -*-
"""词云页签验收：七种形状各截一张，检查落词数量与是否有异常。"""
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
        pg.goto(HTML)
        pg.wait_for_function("window.__ldv")
        pg.wait_for_timeout(600)
        pg.click('.ldv-tabs button[data-tab="cloud"]')
        pg.wait_for_timeout(400)
        shapes = pg.eval_on_selector_all("#ldv-shape option", "els => els.map(e => e.value)")
        for sh in shapes:
            pg.select_option("#ldv-shape", sh)
            pg.wait_for_timeout(400)
            box = pg.eval_on_selector("#ldv-canvas", "e => e.getBoundingClientRect().toJSON()")
            pg.screenshot(path=str(OUT / ("cloud_%s_%s.png" % (STEM, sh))),
                          clip={"x": box["x"], "y": box["y"],
                                "width": box["width"], "height": box["height"]})
            print(sh, "截图完成")
        print("形状", shapes)
        print("错误", errs[:4])
        b.close()


if __name__ == "__main__":
    main()
