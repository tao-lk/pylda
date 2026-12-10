# -*- coding: utf-8 -*-
"""确认 style/theme 可以作为出图参数预置，且切换语言后不会被 rebuild 冲掉。"""
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

import pylda.vis
from bench_vis_prepare import real_inputs

OUT = Path(r"F:\gensim-develop\out_vis\style_param_test.html")


def main():
    data = pylda.vis.prepare(*real_inputs(), R=30, lambda_step=0.01)
    html = pylda.vis.prepared_data_to_html(data, style="academic", theme="okabe",
                                           title="参数预置测试")
    OUT.write_text(html, encoding="utf-8")
    print("写出", OUT, len(html))

    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(channel="msedge")
        pg = b.new_page(viewport={"width": 1300, "height": 900})
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(OUT.as_uri())
        pg.wait_for_function("window.__ldv")
        pg.wait_for_timeout(500)
        print("初始", pg.evaluate("() => [window.__ldv.styleName, window.__ldv.themeName,"
                                 " document.querySelector('.ldv').className,"
                                 " document.querySelector('#ldv-style').value]"))
        pg.click('button[data-act="lang"]')
        pg.wait_for_timeout(400)
        print("切语言后", pg.evaluate("() => [window.__ldv.styleName, document.querySelector('.ldv').className,"
                                    " document.querySelector('#ldv-style').value,"
                                    " document.querySelector('#ldv-theme').value,"
                                    " document.querySelector('#ldv-style option').textContent]"))
        print("错误", errs)
        b.close()


if __name__ == "__main__":
    main()
