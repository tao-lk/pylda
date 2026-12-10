# -*- coding: utf-8 -*-
"""把四种视觉风格各截一张图，顺带确认切换时没有报错、配色确实换了。"""
from pathlib import Path

from playwright.sync_api import sync_playwright

HTML = Path(r"F:\gensim-develop\out_vis\主题气泡图_真实模型.html").as_uri()
OUT = Path(r"F:\gensim-develop\out_vis")
PNG_BTN = 'button[data-act="png"]'


def main():
    errs = []
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(channel="msedge")
        pg = b.new_page(viewport={"width": 1400, "height": 980})
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(HTML)
        pg.wait_for_function("window.__ldv")
        pg.wait_for_timeout(600)
        for style in ("bubble", "report", "academic", "dark"):
            pg.select_option("#ldv-style", style)
            pg.wait_for_timeout(300)
            state = pg.evaluate("() => [window.__ldv.styleName, window.__ldv.S.pageBg,"
                                " window.__ldv.palette[0], document.querySelector('.ldv').className]")
            print(style, state)
            pg.screenshot(path=str(OUT / ("style_%s.png" % style)), full_page=True)
            with pg.expect_download() as dl:
                pg.click(PNG_BTN)
            dl.value.save_as(str(OUT / ("style_%s_export.png" % style)))
        pg.select_option("#ldv-style", "bubble")
        pg.select_option("#ldv-theme", "okabe")
        pg.wait_for_timeout(300)
        print("okabe", pg.evaluate("() => [window.__ldv.styleName, window.__ldv.palette[0], window.__ldv.palette[2]]"))
        pg.screenshot(path=str(OUT / "theme_okabe.png"), full_page=True)
        print("导出", pg.evaluate("() => window.__ldv.lastExport"))
        print("错误", errs)
        b.close()


if __name__ == "__main__":
    main()
