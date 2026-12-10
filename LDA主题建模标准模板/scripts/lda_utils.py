# -*- coding: utf-8 -*-
"""LDA 流水线共享工具：路径、停用词/同义词加载、中文字体、文本清洗与分词、pyLDAvis 适配。"""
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


def prepare_pyldavis(topic_model, corpus, dictionary, doc_topic_dist=None, **kwargs):
    """等价于 pyLDAvis.gensim_models.prepare，只是把内部对 gensim.matutils 的依赖换成 pylda.matutils。

    pyLDAvis 自带的 gensim 适配层会 import gensim，本函数保留它同样的数据抽取逻辑，
    使整条流水线不再需要 gensim。

    Parameters
    ----------
    topic_model : pylda.models.ldamodel.LdaModel
        训练好的 LDA 模型。
    corpus : MmCorpus 或 scipy CSC 矩阵
        训练语料。
    dictionary : pylda.corpora.dictionary.Dictionary
        与语料对应的词典。
    doc_topic_dist : 可选
        已有的文档-主题分布，传入时不再重复推断。
    **kwargs
        透传给 pyLDAvis.prepare，例如 mds、sort_topics。

    Returns
    -------
    pyLDAvis.PreparedData
    """
    import numpy as np
    import pyLDAvis
    from scipy.sparse import issparse
    from pylda import matutils

    if not matutils.ismatrix(corpus):
        corpus_csc = matutils.corpus2csc(corpus, num_terms=len(dictionary))
    else:
        corpus_csc = corpus
        corpus = matutils.Sparse2Corpus(corpus_csc)

    vocab = list(dictionary.token2id.keys())
    # 与 pyLDAvis 一致：零频词给一个小常数，避免气泡图里出现 0 频率
    beta = 0.01
    fnames_argsort = np.asarray(list(dictionary.token2id.values()), dtype=np.int_)
    term_freqs = corpus_csc.sum(axis=1).A.ravel()[fnames_argsort]
    term_freqs[term_freqs == 0] = beta
    doc_lengths = corpus_csc.sum(axis=0).A.ravel()

    assert term_freqs.shape[0] == len(dictionary), \
        f"词频与词典维度不一致 {term_freqs.shape[0]} != {len(dictionary)}"
    assert doc_lengths.shape[0] == len(corpus), \
        f"文档长度与语料条数不一致 {doc_lengths.shape[0]} != {len(corpus)}"

    if hasattr(topic_model, 'lda_alpha'):
        num_topics = len(topic_model.lda_alpha)
    else:
        num_topics = topic_model.num_topics

    if doc_topic_dist is None:
        if hasattr(topic_model, 'lda_beta'):
            gamma = topic_model.inference(corpus)
        else:
            gamma, _ = topic_model.inference(corpus)
        doc_topic_dists = gamma / gamma.sum(axis=1)[:, None]
    else:
        if isinstance(doc_topic_dist, list):
            doc_topic_dists = matutils.corpus2dense(doc_topic_dist, num_topics).T
        elif issparse(doc_topic_dist):
            doc_topic_dists = doc_topic_dist.T.todense()
        doc_topic_dists = doc_topic_dists / doc_topic_dists.sum(axis=1)

    assert doc_topic_dists.shape[1] == num_topics, \
        f"文档-主题维度与主题数不一致 {doc_topic_dists.shape[1]} != {num_topics}"

    if hasattr(topic_model, 'lda_beta'):
        topic = topic_model.lda_beta
    else:
        topic = topic_model.state.get_lambda()
    topic = topic / topic.sum(axis=1)[:, None]
    topic_term_dists = topic[:, fnames_argsort]

    assert topic_term_dists.shape[0] == doc_topic_dists.shape[1]

    opts = {
        'topic_term_dists': topic_term_dists,
        'doc_topic_dists': doc_topic_dists,
        'doc_lengths': doc_lengths,
        'vocab': vocab,
        'term_frequency': term_freqs,
    }
    opts.update(kwargs)
    return pyLDAvis.prepare(**opts)
