# -*- coding: utf-8 -*-
"""框左上角一块，检查画布是否被这块内容填满、圆是否还圆、半径倍数是否等于 k。"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

HTML = Path(r"F:\gensim-develop\out_vis\主题气泡图_真实模型.html").as_uri()
OUT = Path(r"F:\gensim-develop\out_vis")

PROBE = """() => {
    const v = window.__ldv;
    const pts = v.world.map((p, i) => {
        const q = v.toScreen(p.x, p.y);
        return [i, Math.round(q.x), Math.round(q.y), Math.round(v.radius(i))];
    });
    return {k: +v.view.k.toFixed(3), prop: v.proportional, r: pts.map(p => p[3]), pts: pts};
}"""


def main(box):
    x0, y0, x1, y1 = box
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(channel="msedge")
        pg = b.new_page(viewport={"width": 1400, "height": 980})
        pg.goto(HTML)
        pg.wait_for_function("window.__ldv")
        pg.wait_for_timeout(700)
        print("原位", pg.evaluate(PROBE))
        cbox = pg.query_selector("#ldv-canvas").bounding_box()
        pg.click('button[data-act="box"]')
        pg.wait_for_timeout(150)
        pg.mouse.move(cbox["x"] + x0, cbox["y"] + y0)
        pg.mouse.down()
        pg.mouse.move(cbox["x"] + x1, cbox["y"] + y1, steps=8)
        pg.mouse.up()
        pg.wait_for_timeout(400)
        print("放大后", pg.evaluate(PROBE))
        pg.screenshot(path=str(OUT / ("box_fill_%d_%d.png" % (x1 - x0, y1 - y0))), full_page=True)
        b.close()


if __name__ == "__main__":
    main((0, 0, 400, 300))
