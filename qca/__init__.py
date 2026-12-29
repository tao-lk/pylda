# -*- coding: utf-8 -*-
"""模糊集定性比较分析。

这一层单独成包，因为它处理的对象与主题模型无关：输入是
案例级条件表与结果变量，输出是必要性、真值表与布尔解。
集合论运算与 LDA 的矩阵运算没有共用代码，混在 geo 或 vis
里会让依赖边界变模糊。

matplotlib 只在 plot 子模块里按需导入，裸装 pylda 的
import 不受影响。
"""

_EXPORTS = {
    # 变量体系与编码
    'codebook': '_codebook',
    'make_coding_long': '_coding',
    'lexicon_code': '_coding',
    'manual_sheet': '_coding',
    'manual_check': '_coding',
    'to_raw_matrix': '_coding',
    'CODING_COLUMNS': '_coding',
    'METHODS': '_coding',
    'build_coding_prompt': '_llm_coding',
    'parse_coding_output': '_llm_coding',
    'validate_coding_items': '_llm_coding',
    'llm_code': '_llm_coding',
    'llm_coding_stability': '_llm_coding',
    'coding_review': '_review',
    # 校准
    'calibrate': '_calibrate',
    'calibrate_frame': '_calibrate',
    'calibrate_coded': '_calibrate',
    # 必要性
    'necessity': '_necessity',
    # 真值表
    'truthtable': '_truthtable',
    # 布尔最小化
    'minimize': '_minimize',
    'core_conditions': '_minimize',
    'solution_membership': '_minimize',
    # 出图
    'plot_xy': '_plot',
    'plot_solution': '_plot',
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    import importlib

    mod = importlib.import_module('.' + module, __name__)
    value = getattr(mod, name)
    globals()[name] = value
    return value


def __dir__():
    return __all__
