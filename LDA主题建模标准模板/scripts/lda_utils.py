# -*- coding: utf-8 -*-
"""LDA 流水线共享工具：路径、停用词/同义词加载、中文字体、文本清洗与分词。"""
import os
import re
from pathlib import Path

import jieba

BASE = Path(__file__).resolve().parent.parent
DATA_XLSX = BASE / "data" / "LDA数据.xlsx"
STOP_GENERAL_DIR = BASE / "stopwords-master"
STOP_DOMAIN = BASE / "stopwords" / "领域停用词.txt"
SYN_MAP = BASE / "stopwords" / "同义词映射.txt"
USERDICT = BASE / "stopwords" / "领域词典.txt"
# 输出目录可通过环境变量 LDA_OUTPUT_DIR 重定向（种子对比实验用），默认 output/
OUTPUT_DIR = Path(os.environ.get("LDA_OUTPUT_DIR", str(BASE / "output")))
WC_DIR = OUTPUT_DIR / "词云"

CN_PATTERN = re.compile(r"[一-鿿]+")

# 零宽字符/不可见格式符
ZW_TABLE = {cp: None for cp in list(range(0x200B, 0x2010)) + [0xFEFF]}

_custom_dict_loaded = False


def ensure_dirs():
    OUTPUT_DIR.mkdir(exist_ok=True)
    WC_DIR.mkdir(exist_ok=True)


def load_jieba_userdict():
    global _custom_dict_loaded
    if not _custom_dict_loaded and USERDICT.exists():
        jieba.load_userdict(str(USERDICT))
        _custom_dict_loaded = True


def _read_words(path: Path):
    words = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        w = line.strip()
        if w and not w.startswith("#"):
            words.add(w)
    return words


def load_general_stopwords() -> set:
    words = set()
    for f in STOP_GENERAL_DIR.glob("*.txt"):
        words |= _read_words(f)
    return words


def load_domain_stopwords() -> set:
    return _read_words(STOP_DOMAIN)


def load_synonym_map() -> dict:
    mapping = {}
    for line in SYN_MAP.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0] != parts[1]:
            mapping[parts[0]] = parts[1]
    return mapping


def load_stopwords_all() -> set:
    return load_general_stopwords() | load_domain_stopwords()


def find_chinese_font() -> str:
    candidates = [
        "msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simkai.ttf", "simsun.ttc",
        "msyhl.ttc",
    ]
    font_dirs = [
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
        Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts",
    ]
    for d in font_dirs:
        for name in candidates:
            p = d / name
            if p.exists():
                return str(p)
    raise FileNotFoundError("未找到中文字体（msyh/simhei），无法绘制词云与图表")


def setup_matplotlib_chinese():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_path = find_chinese_font()
    font_manager.fontManager.addfont(font_path) if font_path.endswith((".ttf", ".otf")) else None
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    return font_path


def clean_text(text: str) -> str:
    text = text.translate(ZW_TABLE)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"\s+", "", text)
    return text


def tokenize(text: str, stop: set, syn: dict) -> list:
    load_jieba_userdict()
    tokens = []
    for tok in jieba.cut(clean_text(text)):
        tok = tok.strip()
        if len(tok) < 2:
            continue
        if not CN_PATTERN.fullmatch(tok):
            continue
        tok = syn.get(tok, tok)
        if len(tok) < 2 or not CN_PATTERN.fullmatch(tok):
            continue
        if tok in stop:
            continue
        tokens.append(tok)
    return tokens
