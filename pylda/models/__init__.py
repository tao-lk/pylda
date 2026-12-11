# -*- coding: utf-8 -*-
#
# Copyright (C) 2009-now Radim Rehurek <radimrehurek@seznam.cz>
# Licensed under the GNU LGPL v2.1 - https://www.gnu.org/licenses/old-licenses/lgpl-2.1.en.html
# Modified by the pylda project, 2026-12: package renamed from gensim to pylda,
# LDA-only subset kept, behaviour changes listed in pylda/README.md.

"""
This package contains the LDA model family carried over from Gensim: the single
core and multicore trainers, the sequential model, the model ensemble, and the
coherence model that LDA training and evaluation depend on.

"""

# bring model classes directly into package namespace, to save some typing
from .coherencemodel import CoherenceModel  # noqa:F401
from .ldamodel import LdaModel  # noqa:F401
from .ldamulticore import LdaMulticore  # noqa:F401
from .ldaseqmodel import LdaSeqModel  # noqa:F401
from .ensemblelda import EnsembleLda  # noqa:F401
