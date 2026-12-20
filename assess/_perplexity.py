# -*- coding: utf-8 -*-
"""assess 包内的困惑度入口，复用根包的同一实现。"""

from .._perplexity import perplexity, predictive_perplexity

__all__ = ['perplexity', 'predictive_perplexity']