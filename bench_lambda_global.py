# -*- coding: utf-8 -*-
"""K=20 下拖动 λ 的耗时，确认全局重排在几千行规模也不卡。"""
from pathlib import Path

from playwright.sync_api import sync_playwright

HTML = Path(r"F:\gensim-develop\out_vis\主题气泡图_K20.html").as_uri()


def main():
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(channel="msedge")
        pg = b.new_page(viewport={"width": 1400, "height": 980})
        pg.goto(HTML)
        pg.wait_for_function("window.__ldv")
        pg.wait_for_timeout(800)
        ms = pg.evaluate("""() => {
            const el = document.querySelector('#ldv-lam');
            const t0 = performance.now();
            for (let i = 0; i <= 20; i++) {
                el.value = String(i / 20);
                el.dispatchEvent(new Event('input', {bubbles: true}));
            }
            return (performance.now() - t0) / 21;
        }""")
        print("每次拖动平均 %.1f ms" % ms)
        print("λ=0 首行", pg.evaluate("() => Array.from(document.querySelectorAll('#ldv-rows .ldv-term')).slice(0,5).map(e=>e.textContent)"))
        b.close()


if __name__ == "__main__":
    main()
