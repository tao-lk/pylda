# -*- coding: utf-8 -*-
"""检查 A+ 档位是否同时改变页面字号与导出 PNG 的字号。

导出图是 2 倍像素，标题区的墨迹浓度在不同档位下应当明显不同，
用这一点判断导出有没有吃 fontScale。
"""
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

HTML = Path(r"F:\gensim-develop\out_vis\主题气泡图_真实模型.html").as_uri()
OUT = Path(r"F:\gensim-develop\out_vis")
TMP = Path(r"F:\gensim-develop\bench_out\font_export")
TMP.mkdir(parents=True, exist_ok=True)


def ink_rows(png_path):
    from PIL import Image
    a = np.asarray(Image.open(png_path).convert("L"))
    dark = a < 120
    rows = np.where(dark.any(axis=1))[:1]
    return a.shape


def title_ink(png_path):
    """标题带内的深色像素数，字号越大墨迹越多。"""
    from PIL import Image
    a = np.asarray(Image.open(png_path).convert("L"))
    band = a[40:150, :]
    return int((band < 120).sum())


def export_once(pg, tag):
    with pg.expect_download() as info:
        pg.click("[data-act='png']")
    f = TMP / (tag + ".png")
    info.value.save_as(str(f))
    return f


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
        pg.wait_for_timeout(500)

        for tag, clicks in (("ts0", 0), ("ts1", 1), ("ts2", 2)):
            pg.reload()
            pg.wait_for_function("window.__ldv")
            pg.wait_for_timeout(600)
            for _ in range(clicks):
                pg.click("[data-act='font']")
                pg.wait_for_timeout(150)
            state = pg.evaluate("() => [getComputedStyle(document.querySelector('.ldv'))"
                                ".getPropertyValue('--ts').trim(), window.__ldv.fontScale]")
            f = export_once(pg, tag)
            print(tag, "页面 --ts/fontScale", state, "导出墨迹", title_ink(f), "尺寸", ink_rows(f))
        print("错误", errs)
        b.close()


if __name__ == "__main__":
    main()
