# -*- coding: utf-8 -*-
"""拖动 λ 时右栏词表到底有没有变：全局视图与单主题视图各测一次。"""
from pathlib import Path

from playwright.sync_api import sync_playwright

HTML = Path(r"F:\gensim-develop\out_vis\主题气泡图_真实模型.html").as_uri()

ROWS = "() => Array.from(document.querySelectorAll('#ldv-rows .ldv-term')).slice(0, 6).map(e => e.textContent)"


def set_lam(pg, v):
    pg.evaluate("""(v) => {
        const el = document.querySelector('#ldv-lam');
        el.value = v;
        el.dispatchEvent(new Event('input', {bubbles: true}));
    }""", v)
    pg.wait_for_timeout(250)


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
        print("全局 λ=1", pg.evaluate(ROWS))
        set_lam(pg, "0")
        print("全局 λ=0", pg.evaluate(ROWS))
        print("全局标题", pg.evaluate("() => document.querySelector('#ldv-terms-title').textContent"))
        # 点第二个气泡进入单主题视图
        pg.evaluate("() => { const v = window.__ldv; v.selected = 2; v.refreshTopTerms(); v.renderTerms(); v.draw(); }")
        pg.wait_for_timeout(200)
        set_lam(pg, "1")
        print("主题2 λ=1", pg.evaluate(ROWS))
        set_lam(pg, "0")
        print("主题2 λ=0", pg.evaluate(ROWS))
        print("主题标题", pg.evaluate("() => document.querySelector('#ldv-terms-title').textContent"))
        b.close()


if __name__ == "__main__":
    main()
