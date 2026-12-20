# -*- coding: utf-8 -*-
#
# Copyright (C) 2009-now Radim Rehurek <radimrehurek@seznam.cz>
# Licensed under the GNU LGPL v2.1 - https://www.gnu.org/licenses/old-licenses/lgpl-2.1.en.html
# Modified by the pylda project, 2026-12: package renamed from gensim to pylda,
# LDA-only subset kept, behaviour changes listed in pylda/README.md.

"""
Latent Dirichlet Allocation, extracted from Gensim 4.4.0.

Every module here is a copy of its Gensim counterpart that differs only in the
package name, so the public API is identical: the same class names, module paths,
argument lists, attributes and numeric behaviour. Only the LDA branch of Gensim
travels with the package, plus the corpus, matrix and logging helpers it needs.

The exceptions to that rule, and the modules left behind, are listed in README.md.

"""

__version__ = '0.2.35'

import logging

from pylda import corpora, matutils, interfaces, models, utils  # noqa:F401
from pylda import assess, construct, qca  # noqa:F401
from pylda import pmc  # noqa:F401
from pylda import _style  # noqa:F401
from pylda._perplexity import perplexity, predictive_perplexity  # noqa:F401
from pylda._style import (  # noqa:F401
    set_theme, get_theme, reset_theme, theme, colors, STYLES, TEXTS,
)


logger = logging.getLogger('pylda')
if not logger.handlers:  # To ensure reload() doesn't add another one
    logger.addHandler(logging.NullHandler())

# 随包分发的skill在import时同步到 ~/.agents/skills，版本变了才覆盖；
# 用户目录只读、没有权限、磁盘满都不该让建模起不来，异常一律吞掉
try:
    from pylda._skill_install import install as _install_skill

    _install_skill(__version__)
except Exception:  # noqa: BLE001
    pass

