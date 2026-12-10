# -*- coding: utf-8 -*-
"""截 λ=0 与 λ=1 两档，确认右栏词表、条形与数字都跟着换。"""
from pathlib import Path

from playwright.sync_api import sync_playwright

HTML = Path(r"F:\gensim-develop\out_vis\主题气泡图_真实模型.html").as_uri()
OUT = Path(r"F:\gensim-develop\out_vis")


def set_lam(pg, v):
    pg.evaluate("""(v) => {
        const el = document.querySelector('#ldv-lam');
        el.value = v;
        el.dispatchEvent(new Event('input', {bubbles: true}));
    }""", v)
    pg.wait_for_timeout(300)


def main():
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(channel="msedge")
        pg = b.new_page(viewport={"width": 1400, "height": 980})
        pg.goto(HTML)
        pg.wait_for_function("window.__ldv")
        pg.wait_for_timeout(600)
        for v, name in (("1", "lambda1"), ("0", "lambda0")):
            set_lam(pg, v)
            pg.screenshot(path=str(OUT / ("lambda_%s.png" % name)), full_page=True)
            print(name, pg.evaluate("() => [document.querySelector('#ldv-terms-title').textContent,"
                                   " document.querySelector('#ldv-meta').textContent]"))
        b.close()


if __name__ == "__main__":
    main()
