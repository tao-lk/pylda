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
