# -*- coding: utf-8 -*-
"""把多个 K 值、多个页签的截图拼成一张总览，方便一次看完版式。

用法：
    D:\Python38\python.exe make_contact_sheet.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(r"F:\gensim-develop\out_vis")
KS = [3, 5, 8, 12, 20]
KINDS = ["bubble", "sim", "cluster", "docmap", "flow", "network", "cloud"]
ZH = {"bubble": "气泡图", "sim": "主题相似度", "cluster": "主题聚类", "docmap": "文档分布",
      "flow": "主题演变", "network": "关键词共现", "cloud": "主题词云"}
CELL = 320
GAP = 8
PAD = 14
LBL_W = 104
TOP_H = 34


def main():
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 17)
    sheet = Image.new("RGB", (PAD * 2 + LBL_W + len(KS) * (CELL + GAP),
                              PAD * 2 + TOP_H + len(KINDS) * (CELL + GAP)), "white")
    d = ImageDraw.Draw(sheet)
    for c, k in enumerate(KS):
        x = PAD + LBL_W + c * (CELL + GAP)
        d.text((x + 6, PAD + 6), "K=%d" % k, font=font, fill="#22303f")
    for r, kind in enumerate(KINDS):
        y = PAD + TOP_H + r * (CELL + GAP)
        d.text((PAD + 4, y + CELL // 2 - 10), ZH[kind], font=font, fill="#22303f")
        for c, k in enumerate(KS):
            p = OUT / ("view_ck%d_%s.png" % (k, kind))
            if not p.exists():
                continue
            im = Image.open(p).convert("RGB").resize((CELL, CELL), Image.LANCZOS)
            sheet.paste(im, (PAD + LBL_W + c * (CELL + GAP), y))
    out = OUT / "多K验证_七视图总览.png"
    sheet.save(out)
    print(out, sheet.size)


if __name__ == "__main__":
    main()
