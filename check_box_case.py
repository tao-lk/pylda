# -*- coding: utf-8 -*-
"""框选多场景验收：半径倍数是否等于坐标倍数、选中气泡是否完整落在画布内。"""
from pathlib import Path

from playwright.sync_api import sync_playwright

HTML = Path(r"F:\gensim-develop\out_vis\主题气泡图_真实模型.html").as_uri()
OUT = Path(r"F:\gensim-develop\out_vis")

PROBE = """() => {
    const v = window.__ldv;
    const plotH = v.h - (v.legendH || 0);
    const pts = v.world.map((p, i) => {
        const q = v.toScreen(p.x, p.y);
        return {i: i, x: q.x, y: q.y, r: v.radius(i)};
    });
    const inside = pts.filter(p => p.x - p.r >= -0.5 && p.x + p.r <= v.w + 0.5 &&
                                   p.y - p.r >= -0.5 && p.y + p.r <= plotH + 0.5);
    return {k: +v.view.k.toFixed(3), plotH: Math.round(plotH), w: Math.round(v.w),
            all: pts.map(p => [p.i, Math.round(p.x), Math.round(p.y), Math.round(p.r)]),
            inside: inside.map(p => p.i)};
}"""


def main():
    boxes = [(0, 0, 400, 300), (0, 0, 700, 750), (600, 600, 980, 960), (300, 300, 360, 360)]
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(channel="msedge")
        pg = b.new_page(viewport={"width": 1440, "height": 1320})
        for box in boxes:
            pg.goto(HTML)
            pg.wait_for_function("window.__ldv")
            pg.wait_for_timeout(500)
            base = pg.evaluate(PROBE)
            cb = pg.query_selector("#ldv-canvas").bounding_box()
            pg.click('button[data-act="box"]')
            pg.mouse.move(cb["x"] + box[0], cb["y"] + box[1])
            pg.mouse.down()
            pg.mouse.move(cb["x"] + box[2], cb["y"] + box[3], steps=8)
            pg.mouse.up()
            pg.wait_for_timeout(350)
            after = pg.evaluate(PROBE)
            # 坐标倍数与半径倍数应当同一个数，偏差超过 3% 就说明两套口径没对齐
            ratios = []
            for a in after["all"]:
                o = [q for q in base["all"] if q[0] == a[0]][0]
                if o[3] > 10:
                    ratios.append(round(a[3] / o[3] / after["k"] * base["k"], 3))
            print("框", box, "k", after["k"], "半径/坐标偏差", sorted(set(ratios)),
                  "完整可见", after["inside"], "/", [q[0] for q in after["all"]])
            pg.screenshot(path=str(OUT / ("box_case_%d.png" % box[2])), clip={
                "x": cb["x"], "y": cb["y"], "width": cb["width"], "height": cb["height"]})
        b.close()


if __name__ == "__main__":
    main()
