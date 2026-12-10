# -*- coding: utf-8 -*-
"""词云分主题导出的验收：点导出，接住每一次下载，落盘成 PNG 后打印尺寸。"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(r"F:\gensim-develop\out_vis")
HTML = Path(sys.argv[1] if len(sys.argv) > 1 else OUT / "主题气泡图_真实模型.html").as_uri()
SHAPE = sys.argv[2] if len(sys.argv) > 2 else "circle"


def main():
    saved = []
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(channel="msedge")
        ctx = b.new_context(accept_downloads=True, viewport={"width": 1440, "height": 1000})
        pg = ctx.new_page()
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))

        def on_dl(d):
            path = OUT / ("exp_" + d.suggested_filename)
            d.save_as(str(path))
            saved.append((d.suggested_filename, str(path)))

        pg.on("download", on_dl)
        pg.goto(HTML)
        pg.wait_for_function("window.__ldv")
        pg.wait_for_timeout(600)
        pg.click('.ldv-tabs button[data-tab="cloud"]')
        pg.select_option("#ldv-shape", SHAPE)
        pg.wait_for_timeout(500)
        pg.evaluate("() => window.__ldv.exportPNG()")
        pg.wait_for_timeout(2500)
        state = pg.evaluate("() => window.__ldv.lastCloudExport")
        b.close()

    for name, path in saved:
        print("下载", name, path)
    print("lastCloudExport", state)
    print("错误", errs[:4])


if __name__ == "__main__":
    main()
