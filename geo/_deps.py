# -*- coding: utf-8 -*-
"""可选依赖的延迟加载。

geo 子包的重依赖都放在函数里 import，这样裸装 pylda 的
用户 import pylda 时不会被 pandas、shapely 拖住，缺失时也能
给出装哪个 extra 的提示，而不是一句 ModuleNotFoundError。
"""

import importlib


def require(name, extra='geo'):
    """导入一个可选依赖，缺失时提示对应的 extras。

    extra 与 setup.py 里的 extras_require 键一致，用户照着提示
    装就能补齐，不需要翻文档找包名。
    """
    try:
        return importlib.import_module(name)
    except ImportError as err:
        raise ImportError(
            "pylda.geo 需要 %s，安装方式 pip install pylda-topic[%s]" % (name, extra)
        ) from err
