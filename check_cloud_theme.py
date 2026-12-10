# -*- coding: utf-8 -*-
"""词云在深色风格、英文界面下的表现，以及形状下拉框只在该页签出现、框选放大是否生效。"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(r"F:\gensim-develop\out_vis")
HTML = Path(sys.argv[1] if len(sys.argv) > 1 else OUT / "主题气泡图_真实模型.html").as_uri()


def clip(pg, name):
    box = pg.eval_on_selector("#ldv-canvas", "e => e.getBoundingClientRect().toJSON()")
    pg.screenshot(path=str(OUT / name),
                  clip={"x": box["x"], "y": box["y"], "width": box["width"], "height": box["height"]})
    print(name, "ok")


def main():
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(channel="msedge")
        pg = b.new_page(viewport={"width": 1440, "height": 1320})
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(HTML)
        pg.wait_for_function("window.__ldv")
        pg.wait_for_timeout(600)

        # 形状下拉只在词云页签出现
        vis_bubble = pg.eval_on_selector(".ldv-shapepick", "e => getComputedStyle(e).display")
        pg.click('.ldv-tabs button[data-tab="cloud"]')
        pg.wait_for_timeout(400)
        vis_cloud = pg.eval_on_selector(".ldv-shapepick", "e => getComputedStyle(e).display")
        print("形状下拉 display 气泡/词云", vis_bubble, vis_cloud)

        # 深色风格
        pg.select_option("select#ldv-style", "dark") if pg.query_selector("select#ldv-style") else None
        pg.wait_for_timeout(300)
        styles = pg.evaluate("() => Object.keys(window.LDV_STYLE_PLUGINS.styles)")
        print("风格", styles)
        pg.select_option("#ldv-style", "dark")
        pg.wait_for_timeout(500)
        clip(pg, "cloud_dark_circle.png")

        # 英文界面
        pg.click('button[data-act="lang"]')
        pg.wait_for_timeout(500)
        pg.select_option("#ldv-shape", "cloud")
        pg.wait_for_timeout(400)
        clip(pg, "cloud_dark_en_cloud.png")

        # 回到中文浅色，测框选放大
        pg.click('button[data-act="lang"]')
        pg.select_option("#ldv-style", "bubble")
        pg.select_option("#ldv-shape", "circle")
        pg.wait_for_timeout(400)
        pg.click('button[data-act="box"]')
        pg.wait_for_timeout(200)
        box = pg.eval_on_selector("#ldv-canvas", "e => e.getBoundingClientRect().toJSON()")
        x0 = box["x"] + 20
        y0 = box["y"] + 40
        pg.mouse.move(x0, y0)
        pg.mouse.down()
        pg.mouse.move(x0 + 380, y0 + 320, steps=12)
        pg.mouse.up()
        pg.wait_for_timeout(500)
        vb = pg.evaluate("() => { const s = window.__ldv.vbox['cloud']; return s; }")
        print("词云页签 vbox", vb)
        clip(pg, "cloud_zoomed.png")
        print("错误", errs[:4])
        b.close()


if __name__ == "__main__":
    main()
