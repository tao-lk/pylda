# -*- coding: utf-8 -*-
"""框选一颗气泡，量放大前后的半径、字号与间距，确认是等比放大而不是只把点散开。"""
from pathlib import Path

from playwright.sync_api import sync_playwright

HTML = Path(r"F:\gensim-develop\out_vis\主题气泡图_真实模型.html").as_uri()
OUT = Path(r"F:\gensim-develop\out_vis")

PROBE = """() => {
    const v = window.__ldv;
    const s = v.world.map((p, i) => {
        const q = v.toScreen(p.x, p.y);
        return [i, Math.round(q.x), Math.round(q.y), Math.round(v.radius(i))];
    });
    return {k: v.view.k, proportional: v.proportional, mag: v.mag(), pts: s};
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
        print("原位", pg.evaluate(PROBE))
        # 框住左上那颗气泡，留一点余量
        box = pg.query_selector("#ldv-canvas").bounding_box()
        pg.click('button[data-act="box"]')
        pg.wait_for_timeout(150)
        x0, y0, x1, y1 = 20, 30, 700, 470
        pg.mouse.move(box["x"] + x0, box["y"] + y0)
        pg.mouse.down()
        pg.mouse.move(box["x"] + x1, box["y"] + y1, steps=8)
        pg.mouse.up()
        pg.wait_for_timeout(400)
        print("放大后", pg.evaluate(PROBE))
        pg.screenshot(path=str(OUT / "box_zoom_ratio.png"), full_page=True)
        b.close()


if __name__ == "__main__":
    main()
