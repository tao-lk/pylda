# -*- coding: utf-8 -*-
#
# Copyright (C) 2009-now Radim Rehurek <radimrehurek@seznam.cz>
# Licensed under the GNU LGPL v2.1 - https://www.gnu.org/licenses/old-licenses/lgpl-2.1.en.html
# Modified by the pylda project, 2026-12: package renamed from gensim to pylda,
# LDA-only subset kept, behaviour changes listed in pylda/README.md.

"""
This package contains the corpus I/O that the LDA workflow needs: the bag-of-words
dictionary, the matrix market reader/writer and the indexed corpus base class.

"""

# bring corpus classes directly into package namespace, to save some typing
from .indexedcorpus import IndexedCorpus  # noqa:F401 must appear before the other classes
from .mmcorpus import MmCorpus  # noqa:F401
from .dictionary import Dictionary  # noqa:F401
