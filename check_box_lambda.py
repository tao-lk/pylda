# -*- coding: utf-8 -*-
"""检查框选放大与 λ 联动：拉框后视野应变、拖 λ 后气泡短标签应变。"""
from pathlib import Path

from playwright.sync_api import sync_playwright

HTML = Path(r"F:\gensim-develop\out_vis\主题气泡图_真实模型.html").as_uri()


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

        print("初始视野", pg.evaluate("() => [window.__ldv.view.k.toFixed(3), window.__ldv.view.tx.toFixed(1)]"))
        print("初始标签", pg.evaluate("() => window.__ldv.topTerms"))

        # 点框选按钮，然后在画布上拖一个矩形
        pg.click("[data-act='box']")
        box = pg.evaluate("() => { var r = document.querySelector('#ldv-canvas').getBoundingClientRect();"
                          " return [r.x, r.y, r.width, r.height]; }")
        x, y, w, h = box
        pg.mouse.move(x + w * 0.15, y + h * 0.15)
        pg.mouse.down()
        pg.mouse.move(x + w * 0.45, y + h * 0.45, steps=8)
        pg.mouse.up()
        pg.wait_for_timeout(200)
        print("框选后视野", pg.evaluate("() => [window.__ldv.view.k.toFixed(3), window.__ldv.view.tx.toFixed(1),"
                                        " window.__ldv.selRect, window.__ldv.boxMode]"))

        # 复位后拖 λ 到 0，短标签应按独特性重排
        pg.click("[data-act='reset']")
        pg.evaluate("() => { var el = document.querySelector('#ldv-lam');"
                    " el.value = '0'; el.dispatchEvent(new Event('input', {bubbles: true})); }")
        pg.wait_for_timeout(200)
        print("λ=0 标签", pg.evaluate("() => window.__ldv.topTerms"))
        print("λ 显示", pg.evaluate("() => [document.querySelector('#ldv-lamv').textContent,"
                                     " document.querySelector('#ldv-meta').textContent.slice(0, 12)]"))
        pg.screenshot(path=r"F:\gensim-develop\out_vis\screenshot_box.png")
        print("错误", errs)
        b.close()


if __name__ == "__main__":
    main()
