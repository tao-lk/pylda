# -*- coding: utf-8 -*-
"""用 Playwright 打开生成的页面，采集控制台错误、渲染耗时、交互结果并截图。

用法：
    D:\Python38\python.exe verify_vis.py <html文件> [输出png]
"""
import json
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

base = Path(__file__).resolve().parent
target = sys.argv[1] if len(sys.argv) > 1 else str(base / "out_vis" / "主题气泡图_真实模型.html")
shot = sys.argv[2] if len(sys.argv) > 2 else str(base / "out_vis" / "screenshot.png")

errors = []
with sync_playwright() as p:
    try:
        browser = p.chromium.launch()
    except Exception:
        browser = p.chromium.launch(channel="msedge")
    page = browser.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=1)
    page.on("console", lambda m: errors.append("console.%s: %s" % (m.type, m.text))
            if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: errors.append("pageerror: %s" % e))

    t0 = time.perf_counter()
    page.goto(Path(target).as_uri())
    page.wait_for_selector("#ldv-canvas")
    page.wait_for_function("window.__ldv && document.querySelectorAll('.ldv-row').length > 0")
    load_ms = (time.perf_counter() - t0) * 1000

    info = page.evaluate("""() => {
        const v = window.__ldv;
        const cv = document.querySelector('#ldv-canvas');
        const ctx = cv.getContext('2d');
        const d = ctx.getImageData(0, 0, cv.width, cv.height).data;
        let painted = 0;
        for (let i = 0; i < d.length; i += 4) {
            if (d[i] < 250 || d[i+1] < 250 || d[i+2] < 250) painted++;
        }
        const rect = cv.getBoundingClientRect();
        const pos = v.toScreen(v.world[0].x, v.world[0].y);
        const xs = v.world.map(p => v.toScreen(p.x, p.y).x);
        const ys = v.world.map(p => v.toScreen(p.x, p.y).y);
        const chip = v.L.chips[1] || v.L.chips[0];
        return {
            rows: document.querySelectorAll('.ldv-row').length,
            painted: painted,
            bubbles: v.world.length,
            firstBubble: [rect.left + pos.x, rect.top + pos.y],
            radius: Math.round(v.radius(0) * 10) / 10,
            span: [Math.round(Math.max(...xs) - Math.min(...xs)),
                   Math.round(Math.max(...ys) - Math.min(...ys))],
            canvas: [cv.width, cv.height],
            legend: v.L.chips.length,
            legendChip: [rect.left + chip.x + 12, rect.top + v.h - v.L.height + 10 + chip.y + 10],
            firstTerms: [...document.querySelectorAll('.ldv-row .ldv-term')].slice(0, 5)
                          .map(e => e.textContent).join(','),
            title: document.querySelector('.ldv-title').textContent
        };
    }""")

    # 悬停第一个气泡
    page.mouse.move(info["firstBubble"][0], info["firstBubble"][1])
    page.wait_for_timeout(150)
    tip = page.evaluate("() => getComputedStyle(document.querySelector('#ldv-tip')).display")
    page.screenshot(path=shot, full_page=True)

    # 先在没有选中主题、中文界面的状态下导一次，看左右双栏的默认效果
    export_path = str(Path(shot).with_name(Path(shot).stem + "_export.png"))
    try:
        with page.expect_download(timeout=8000) as dl:
            page.click("[data-act='png']")
        dl.value.save_as(export_path)
    except Exception as exc:
        export_path = "导出失败: %s" % exc

    # 点击选中该主题
    page.mouse.click(info["firstBubble"][0], info["firstBubble"][1])
    page.wait_for_timeout(180)
    after_click = page.evaluate("() => document.querySelector('#ldv-terms-title').textContent")
    after_rows = page.evaluate("() => document.querySelectorAll('.ldv-row').length")

    # 点图例里的第二个色块，应当切到另一个主题
    page.mouse.click(info["legendChip"][0], info["legendChip"][1])
    page.wait_for_timeout(180)
    legend_click = page.evaluate("() => document.querySelector('#ldv-terms-title').textContent")

    # λ 拉到 0，前五个词应当从词频序变成独特性序
    page.eval_on_selector("#ldv-lam", "el => { el.value = 0; el.dispatchEvent(new Event('input')); }")
    page.wait_for_timeout(150)
    lam0 = page.evaluate("() => [...document.querySelectorAll('.ldv-row .ldv-term')]"
                         ".slice(0, 5).map(e => e.textContent).join(',')")
    page.eval_on_selector("#ldv-lam", "el => { el.value = 1; el.dispatchEvent(new Event('input')); }")
    page.wait_for_timeout(120)

    # 缩放，检查视图参数变化
    page.click("[data-act='zin']")
    page.click("[data-act='zin']")
    zoomed = page.evaluate("() => window.__ldv.view.k")
    page.click("[data-act='reset']")
    page.wait_for_timeout(120)

    # 切英文
    page.click("[data-act='lang']")
    page.wait_for_timeout(150)
    after_lang = page.evaluate("() => document.querySelector('.ldv-title').textContent")
    page.screenshot(path=str(Path(shot).with_name(Path(shot).stem + "_en.png")), full_page=True)

    # 导出 PNG 的尺寸，不触发真实下载
    png = page.evaluate("""() => {
        const t = document.createElement('canvas');
        return document.querySelector('#ldv-canvas').toDataURL('image/png').length;
    }""")

    browser.close()

print(json.dumps({"载入到首帧": "%.0f ms" % load_ms,
                  "渲染": info,
                  "悬停提示可见": tip,
                  "点击后标题": after_click,
                  "点击后词数": after_rows,
                  "点图例后标题": legend_click,
                  "λ=0 前五词": lam0,
                  "放大后 k": round(zoomed, 2),
                  "切英文标题": after_lang,
                  "canvas 导出字节": png,
                  "导出文件": export_path,
                  "错误": errors[:10]}, ensure_ascii=False, indent=1))
