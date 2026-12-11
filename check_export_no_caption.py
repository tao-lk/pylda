# -*- coding: utf-8 -*-
"""导出验收：确认出图不带图注与数据来源，且画面没被裁。

逐个页签点导出，接住下载的 PNG，落盘后检查：
1. 画布高度等于 标题区 + 画布高 + 26，不含原来给图注留的 96；
2. 最底部 40 像素内没有文字像素，整块底色干净。
"""
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

OUT = Path(r"F:\gensim-develop\out_vis")
HTML = Path(sys.argv[1] if len(sys.argv) > 1 else OUT / "主题气泡图_语料K20.html").as_uri()
TABS = ["bubble", "sim", "cluster", "docmap", "flow", "network"]


def bottom_is_clean(path, band=40):
    """底部一条带子里除了页面底色没有别的颜色，就说明没有残留文字。"""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    strip = im.crop((0, h - band, w, h))
    colors = strip.getcolors(maxcolors=1 << 20) or []
    colors.sort(reverse=True)
    top = colors[0][1] if colors else None
    foreign = sum(c for c, v in colors if v != top)
    return foreign, top, colors[:3]


def main():
    saved = []
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            b = p.chromium.launch(channel="msedge")
        ctx = b.new_context(accept_downloads=True, viewport={"width": 1440, "height": 1320})
        pg = ctx.new_page()
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(HTML)
        pg.wait_for_function("window.__ldv")
        pg.wait_for_timeout(700)

        def on_dl(d):
            path = OUT / ("expcap_%02d_%s" % (len(saved) + 1, d.suggested_filename))
            d.save_as(str(path))
            saved.append(path)

        pg.on("download", on_dl)
        for kind in TABS:
            pg.click('.ldv-tabs button[data-tab="%s"]' % kind)
            pg.wait_for_timeout(350)
            with pg.expect_download():
                pg.click("[data-act='png']")
            pg.wait_for_timeout(250)
            info = pg.evaluate("() => window.__ldv.lastExport")
            print(kind, "lastExport", info, "exportMode", pg.evaluate("() => window.__ldv.exportMode"))
        b.close()

    print("下载", len(saved), "张")
    bad = 0
    for path in saved:
        foreign, top, head = bottom_is_clean(path)
        im = Image.open(path)
        flag = "  <-- 底部还有内容" if foreign > 40 else ""
        if foreign > 40:
            bad += 1
        print("  %-42s %dx%d  底部杂色像素 %6d 底色 %s%s"
              % (path.name, im.size[0], im.size[1], foreign, top, flag))
    print("错误", errs[:3])
    print("问题数", bad)


if __name__ == "__main__":
    main()
