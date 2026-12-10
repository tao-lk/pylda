# -*- coding: utf-8 -*-
"""非气泡页签导出 PNG 的尺寸与容错检查。"""
from pathlib import Path

from playwright.sync_api import sync_playwright

HTML = Path(r"F:\gensim-develop\out_vis\主题气泡图_真实模型.html").as_uri()

with sync_playwright() as p:
    try:
        b = p.chromium.launch()
    except Exception:
        b = p.chromium.launch(channel="msedge")
    pg = b.new_page(viewport={"width": 1400, "height": 1320})
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(HTML)
    pg.wait_for_function("window.__ldv")
    for kind in ["sim", "network", "bubble"]:
        pg.click('.ldv-tabs button[data-tab="%s"]' % kind)
        pg.wait_for_timeout(200)
        with pg.expect_download() as dl:
            pg.click("[data-act='png']")
        info = pg.evaluate("() => window.__ldv.lastExport")
        print(kind, "导出尺寸", info, "档位", pg.evaluate("() => window.__ldv.fontScale"))
    print("错误", errs[:3])
    b.close()
