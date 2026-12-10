# -*- coding: utf-8 -*-
"""框选两颗气泡看整体放大效果，再滚轮与复位，确认口径不乱跳。"""
from pathlib import Path

from playwright.sync_api import sync_playwright

HTML = Path(r"F:\gensim-develop\out_vis\主题气泡图_真实模型.html").as_uri()
OUT = Path(r"F:\gensim-develop\out_vis")

PROBE = """() => {
    const v = window.__ldv;
    return {k: +v.view.k.toFixed(3), prop: v.proportional, mag: +v.mag().toFixed(3),
            r2: Math.round(v.radius(1))};
}"""


def main():
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(channel="msedge")
        pg = b.new_page(viewport={"width": 1400, "height": 980})
        pg.goto(HTML)
        pg.wait_for_function("window.__ldv")
        pg.wait_for_timeout(700)
        box = pg.query_selector("#ldv-canvas").bounding_box()
        pg.click('button[data-act="box"]')
        pg.wait_for_timeout(150)
        # 同时框住气泡 2 与气泡 3
        x0, y0, x1, y1 = 20, 20, 1000, 520
        pg.mouse.move(box["x"] + x0, box["y"] + y0)
        pg.mouse.down()
        pg.mouse.move(box["x"] + x1, box["y"] + y1, steps=8)
        pg.mouse.up()
        pg.wait_for_timeout(400)
        print("框选后", pg.evaluate(PROBE))
        pg.screenshot(path=str(OUT / "box_zoom_two.png"), full_page=True)
        pg.mouse.move(box["x"] + 500, box["y"] + 400)
        pg.mouse.wheel(0, 300)
        pg.wait_for_timeout(300)
        print("滚轮缩小一格", pg.evaluate(PROBE))
        pg.click('button[data-act="reset"]')
        pg.wait_for_timeout(300)
        print("复位", pg.evaluate(PROBE))
        b.close()


if __name__ == "__main__":
    main()
