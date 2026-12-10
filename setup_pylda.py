#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# Copyright (C) 2011 Radim Rehurek <radimrehurek@seznam.cz>
# Licensed under the GNU LGPL v2.1 - https://www.gnu.org/licenses/old-licenses/lgpl-2.1.en.html

"""
Build the pylda package and its two Cython extensions.

Run with::

    python setup_pylda.py build_ext --inplace
    python setup_pylda.py install

The package layout mirrors gensim, so the importable package is ``pylda``.
"""

import os

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


ext_modules = [
    Extension('pylda._matutils', ['pylda/_matutils.pyx']),
    Extension('pylda.corpora._mmreader', ['pylda/corpora/_mmreader.pyx']),
]

README = os.path.join('pylda', 'README.md')
long_description = ''
if os.path.exists(README):
    with open(README, encoding='utf-8') as f:
        long_description = f.read()


class CustomBuildExt(build_ext):
    """Add the numpy headers, which both extensions need to compile."""

    def finalize_options(self):
        build_ext.finalize_options(self)
        self.include_dirs.append(numpy.get_include())


setup(
    name='pylda',
    version='0.0.1',
    description='Latent Dirichlet Allocation extracted from Gensim, drop-in for gensim.models.ldamodel',
    long_description=long_description,
    long_description_content_type='text/markdown',

    ext_modules=cythonize(ext_modules, language_level=3),
    cmdclass={'build_ext': CustomBuildExt},
    packages=['pylda', 'pylda.corpora', 'pylda.models', 'pylda.topic_coherence', 'pylda.test'],
    package_data={'pylda.test': ['test_data/*', 'test_data/DTM/*', 'test_data/ensemblelda/*']},

    license='LGPL-2.1-only',
    zip_safe=False,
    python_requires='>=3.9',
    install_requires=['numpy>=1.18.5', 'scipy>=1.7.0', 'smart_open>=1.8.1'],
    extras_require={
        'distributed': ['Pyro4>=4.27'],
    },
)
