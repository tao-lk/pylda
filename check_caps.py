# -*- coding: utf-8 -*-
"""逐个页签读回页脚与绘图区的坐标，检查图注是否越界、是否压进绘图区。

页面渲染时 drawCap 会把页脚矩形挂在 v.capRect，box() 把绘图区挂在 v.boxRect，
这里从 window.__ldv 上读回来，比肉眼看图可靠。

用法：
    D:\Python38\python.exe check_caps.py out_vis\主题气泡图_K20.html
    D:\Python38\python.exe check_caps.py out_vis\*.html
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(r"F:\gensim-develop\out_vis")


def check(pg, uri, name):
    pg.goto(uri)
    pg.wait_for_function("window.__ldv")
    pg.wait_for_timeout(500)
    tabs = pg.eval_on_selector_all(".ldv-tabs button", "els => els.map(e => e.dataset.tab)")
    rows = []
    for kind in tabs:
        if kind == 'bubble':
            continue
        pg.click('.ldv-tabs button[data-tab="%s"]' % kind)
        # 画布是 requestAnimationFrame 里画的，等一帧再读，否则读到上一帧或空值
        pg.wait_for_timeout(400)
        info = pg.evaluate("""() => {
            const v = window.__ldv;
            return {h: v.h, w: v.w, cap: v.capRect, box: v.boxRect};
        }""")
        cap, bx = info["cap"], info["box"]
        if not cap:
            rows.append((kind, info["h"], None, None, None))
            continue
        bottom = cap["y"] + cap["h"]
        gap = round(cap["y"] - (bx["y"] + bx["h"]), 1) if bx else None
        rows.append((kind, info["h"], round(cap["y"], 1), round(bottom, 1), gap))
    print("== %s  画布高 %d" % (name, rows[0][1] if rows else 0))
    bad = 0
    for kind, h, top, bottom, gap in rows:
        if top is None:
            print("  %-8s 无页脚" % kind)
            continue
        flag = ""
        if bottom > h - 1 or top < 1:
            flag = "  <-- 越界"
            bad += 1
        if gap is not None and gap < 0:
            flag += "  <-- 压进绘图区"
            bad += 1
        print("  %-8s 页脚 %6.1f..%6.1f  距底 %5.1f  距绘图区底 %6.1f%s"
              % (kind, top, bottom, h - bottom, gap if gap is not None else 0, flag))
    return bad


def main():
    args = sys.argv[1:]
    paths = []
    for a in args:
        p = Path(a)
        if not p.is_absolute():
            p = Path(r"F:\gensim-develop") / a
        paths.append(p)
    if not paths:
        paths = sorted(OUT.glob("主题气泡图_*.html"))
    total = 0
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(channel="msedge")
        pg = b.new_page(viewport={"width": 1440, "height": 1320})
        for path in paths:
            total += check(pg, path.as_uri(), path.name)
        b.close()
    print("问题数", total)


if __name__ == "__main__":
    main()
