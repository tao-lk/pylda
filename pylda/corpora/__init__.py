"""
This package contains the corpus I/O that the LDA workflow needs: the bag-of-words
dictionary, the matrix market reader/writer and the indexed corpus base class.

"""

# bring corpus classes directly into package namespace, to save some typing
from .indexedcorpus import IndexedCorpus  # noqa:F401 must appear before the other classes
from .mmcorpus import MmCorpus  # noqa:F401
from .dictionary import Dictionary  # noqa:F401
