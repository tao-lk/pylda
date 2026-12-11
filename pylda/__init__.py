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

__version__ = '0.0.1'

import logging

from pylda import corpora, matutils, interfaces, models, utils  # noqa:F401


logger = logging.getLogger('pylda')
if not logger.handlers:  # To ensure reload() doesn't add another one
    logger.addHandler(logging.NullHandler())
