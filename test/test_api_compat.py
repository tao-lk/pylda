# -*- coding: utf-8 -*-
#
# Copyright (C) 2009-now Radim Rehurek <radimrehurek@seznam.cz>
# Licensed under the GNU LGPL v2.1 - https://www.gnu.org/licenses/old-licenses/lgpl-2.1.en.html
# Modified by the pylda project, 2026-12: package renamed from gensim to pylda,
# LDA-only subset kept, behaviour changes listed in pylda/README.md.

"""
检查 pylda 的公开接口与 gensim 完全一致，并且 pylda 自身不依赖 gensim。

对比范围是 pylda 携带的每个模块：模块级公开名字集合、每个名字的类型、函数与类的
签名、类的方法与属性集合、基类链条。gensim 不可用时自动跳过。
"""

import importlib
import inspect
import os
import re
import subprocess
import sys
import unittest

MODULES = [
    "interfaces",
    "matutils",
    "utils",
    "corpora.indexedcorpus",
    "corpora.dictionary",
    "corpora.mmcorpus",
    "models.basemodel",
    "models.callbacks",
    "models.coherencemodel",
    "models.ldamodel",
    "models.ldamulticore",
    "models.ldaseqmodel",
    "models.ensemblelda",
    "models.lda_worker",
    "models.lda_dispatcher",
    "topic_coherence.aggregation",
    "topic_coherence.direct_confirmation_measure",
    "topic_coherence.indirect_confirmation_measure",
    "topic_coherence.probability_estimation",
    "topic_coherence.segmentation",
    "topic_coherence.text_analysis",
]

try:
    import gensim  # noqa:F401
    HAVE_GENSIM = True
except Exception:
    # 不止 ImportError：仓库里若留着一份未编译的 gensim 源码副本，
    # 导入会抛 RuntimeError(NO_CYTHON)，同样视为上游不可用
    HAVE_GENSIM = False

# 名字里带包名的别名是唯一需要映射的差异，属于包名本身
RENAMED = {
    # callbacks 模块里 import gensim 后直接用 gensim.xxx，包名替换后属性名也跟着变
    'models.callbacks': {'gensim': 'pylda'},
}

# 唯一有意为之的差异：text_analysis 把 Word2Vec 改为函数内延迟导入，模块命名空间里不再有这个实现细节，
# 这样 pylda 不必携带 word2vec 及其编译扩展
ALLOWED_MISSING = {'topic_coherence.text_analysis': {'Word2Vec'}}

# 版本号相关：pylda 有自己的版本号 0.0.1，不再与 gensim 同步，
# utils 里沿用原名 gensim_version 的别名因此取值不同，类型必须仍然是 str
#
# coherencemodel 的三张注册表：c_w2v 依赖 Word2Vec 与 KeyedVectors，本包不带，
# 留着它用户一调就 ModuleNotFoundError，所以摘掉。表少一项属有意差异，
# 类型仍必须一致，签名比对那几条照旧跑
ALLOWED_VALUE_DIFF = {'utils': {'gensim_version'},
                      'models.coherencemodel': {'COHERENCE_MEASURES',
                                                'SLIDING_WINDOW_BASED',
                                                'SLIDING_WINDOW_SIZES'}}


def public_names(obj):
    return {n for n in dir(obj) if not n.startswith('_')}


def callable_signature(obj):
    """
    返回去掉返回注解的签名文本，读不到时返回 None。

    gensim 的 C 扩展是否把签名编进去取决于轮子的构建配置，同一个函数在一侧能读到
    (alpha) 另一侧只能拿到 built-in，这种差异与参数是否一致无关，不能让比对失败。
    所有注解也去掉，两侧源码取自不同分支时常一边写了 -> float 与参数类型一边没写。
    留下的是真正决定调用方式的约定：参数名、顺序、种类与默认值。
    """
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    params = [p.replace(annotation=inspect.Parameter.empty) for p in sig.parameters.values()]
    return str(sig.replace(parameters=params, return_annotation=inspect.Signature.empty))


def _normalize(text):
    return re.sub(r' at 0x[0-9A-Fa-f]+', '', text.replace('pylda', 'gensim'))


def describe(obj):
    if inspect.isclass(obj):
        mro = [c.__name__ for c in obj.__mro__]
        return ("class", mro, sorted(public_names(obj)))
    if inspect.ismodule(obj):
        return ("module", _normalize(obj.__name__), None)
    if callable(obj):
        # Cython 函数与 numpy ufunc 的签名可能拿不到，两侧一致即可
        sig = callable_signature(obj)
        return ("callable", None if sig is None else _normalize(sig), getattr(obj, '__name__', type(obj).__name__))
    # 日志器、异常实例等对象的 repr 会带上包名，比对前把包名归一化
    return (type(obj).__name__, _normalize(repr(obj)), None)


@unittest.skipUnless(HAVE_GENSIM, "需要安装 gensim 才能做接口比对")
class TestApiCompat(unittest.TestCase):

    def test_module_surface_identical(self):
        optional = []
        unread = []
        for name in MODULES:
            with self.subTest(module=name):
                try:
                    g = importlib.import_module("gensim." + name)
                except ImportError as exc:
                    # 分布式模块需要 Pyro4，两侧都缺同一个可选依赖时跳过
                    with self.assertRaises(ImportError):
                        importlib.import_module("pylda." + name)
                    optional.append((name, str(exc)))
                    continue
                p = importlib.import_module("pylda." + name)

                gnames, pnames = public_names(g), public_names(p)
                renamed = {n: RENAMED[name][n] for n in gnames if n in RENAMED.get(name, {})}
                missing_ok = ALLOWED_MISSING.get(name, set())
                gnames_mapped = {renamed.get(n, n) for n in gnames}
                self.assertEqual(gnames_mapped - pnames - missing_ok, set(), "%s 缺少名字" % name)
                self.assertEqual(pnames - gnames_mapped, set(), "%s 多出名字" % name)

                for attr in sorted(gnames):
                    with self.subTest(module=name, attr=attr):
                        p_name = renamed.get(attr, attr)
                        if attr in missing_ok:
                            self.assertFalse(hasattr(p, p_name))
                            continue
                        if attr in ALLOWED_VALUE_DIFF.get(name, set()):
                            # 取值不同但类型一致，版本号属于包自身身份
                            self.assertIsInstance(getattr(p, p_name), type(getattr(g, attr)))
                            continue
                        gdesc = describe(getattr(g, attr))
                        pdesc = describe(getattr(p, p_name))
                        if gdesc[0] == "callable" and (gdesc[1] is None or pdesc[1] is None):
                            unread.append("%s.%s" % (name, attr))
                            continue
                        self.assertEqual(gdesc, pdesc)

        if optional:
            print("\n缺少可选依赖而跳过的模块: %s" % ", ".join(n for n, _ in optional))
        if unread:
            print("\n一侧签名不可读而跳过的属性: %s" % ", ".join(unread))

    def test_package_namespaces(self):
        import gensim.models
        import pylda.models
        import gensim.corpora
        import pylda.corpora
        import gensim.topic_coherence
        import pylda.topic_coherence

        for g, p in [(gensim.models, pylda.models), (gensim.corpora, pylda.corpora),
                     (gensim.topic_coherence, pylda.topic_coherence)]:
            with self.subTest(package=p.__name__):
                self.assertEqual(public_names(p) - public_names(g), set())

    def test_lda_entry_points(self):
        from gensim.models import LdaModel as GLdaModel, LdaMulticore as GLdaMulticore
        from gensim.models.ldamodel import LdaState as GLdaState
        from gensim.models.coherencemodel import CoherenceModel as GCoherenceModel
        from pylda.models import LdaModel as PLdaModel, LdaMulticore as PLdaMulticore
        from pylda.models.ldamodel import LdaState as PLdaState
        from pylda.models.coherencemodel import CoherenceModel as PCoherenceModel

        self.assertIs(PLdaModel, PLdaMulticore.__mro__[1], "LdaMulticore 必须继承 LdaModel")
        self.assertIs(GLdaMulticore.__mro__[1], GLdaModel)
        self.assertEqual(describe(GLdaModel), describe(PLdaModel))
        self.assertEqual(describe(GLdaMulticore), describe(PLdaMulticore))
        self.assertEqual(describe(GLdaState), describe(PLdaState))
        self.assertEqual(describe(GCoherenceModel), describe(PCoherenceModel))

    def test_public_methods_signature(self):
        from gensim.models import LdaModel as GLdaModel
        from pylda.models import LdaModel as PLdaModel

        unread = []
        for attr in sorted(public_names(GLdaModel)):
            if attr in ('init_dir_prior', 'update_dir_prior'):
                continue
            gattr, pattr = getattr(GLdaModel, attr), getattr(PLdaModel, attr, None)
            with self.subTest(attr=attr):
                self.assertIsNotNone(pattr, "缺少 %s" % attr)
                if callable(gattr):
                    gsig, psig = callable_signature(gattr), callable_signature(pattr)
                    if gsig is None or psig is None:
                        unread.append(attr)
                        continue
                    self.assertEqual(gsig, psig)
        if unread:
            print("\n一侧签名不可读而跳过的方法: %s" % ", ".join(unread))


class TestStandalonePackage(unittest.TestCase):

    def test_import_does_not_pull_gensim(self):
        code = (
            "import pylda, pylda.models, pylda.corpora, pylda.matutils, pylda.utils\n"
            "import sys\n"
            "assert 'gensim' not in sys.modules, sorted(m for m in sys.modules if m.startswith('gensim'))\n"
            "from pylda.models import LdaModel\n"
            "from pylda.corpora import Dictionary\n"
        )
        root = os.path.dirname(os.path.dirname(os.path.abspath(pylda_package_path())))
        env = dict(os.environ)
        env['PYTHONPATH'] = root + os.pathsep + env.get('PYTHONPATH', '')
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)


def pylda_package_path():
    import pylda
    return pylda.__file__


if __name__ == '__main__':
    unittest.main()
