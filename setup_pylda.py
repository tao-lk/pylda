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

The two extensions reach the numpy C API. The generated C shipped in the tree as
``_matutils_np1.c`` / ``_mmreader_np1.c`` is produced by Cython against numpy 1.x,
while the ``.pyx`` sources are compiled on the fly against numpy 2.x. Picking the
source by the local numpy major version is what lets one tree build on 3.8 through
3.12 without asking the user to pin Cython.
"""

import os

import numpy
from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

NP_MAJOR = int(numpy.__version__.split('.')[0])

ext_modules = [
    Extension(
        'pylda._matutils',
        ['pylda/_matutils_np1.c'] if NP_MAJOR < 2 else ['pylda/_matutils.pyx'],
    ),
    Extension(
        'pylda.corpora._mmreader',
        ['pylda/corpora/_mmreader_np1.c'] if NP_MAJOR < 2 else ['pylda/corpora/_mmreader.pyx'],
    ),
]

if NP_MAJOR >= 2:
    from Cython.Build import cythonize

    ext_modules = cythonize(ext_modules, language_level=3)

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

    ext_modules=ext_modules,
    cmdclass={'build_ext': CustomBuildExt},
    packages=find_packages(include=['pylda', 'pylda.*'], exclude=['pylda.umap.tests']),
    package_data={
        'pylda': ['vis/js/*.js', 'vis/js/*.css'],
        'pylda.test': ['test_data/*', 'test_data/DTM/*', 'test_data/ensemblelda/*'],
    },

    # TODO 换成实际仓库地址与维护者邮箱，PyPI 详情页会显示这两项
    url='https://github.com/your-name/pylda',
    project_urls={
        'Source': 'https://github.com/your-name/pylda',
        'Issues': 'https://github.com/your-name/pylda/issues',
        'Changelog': 'https://github.com/your-name/pylda/blob/master/CHANGELOG.md',
    },
    author='pylda contributors',
    keywords='lda topic model gensim pyLDAvis visualization',

    license='LGPL-2.1-only',
    license_files=['COPYING', 'THIRD_PARTY_NOTICES.md'],
    zip_safe=False,
    python_requires='>=3.8',
    # 扩展与 numpy 的 ABI 单向绑定，预编译 wheel 只能服务一代 numpy：
    # 3.8 永远只有 numpy 1.x，3.9 起的 wheel 一律用 numpy 2 编译，因此运行期也要求 2.x。
    # 3.9 以上坚持 numpy 1.x 的用户需从源码装并加 --no-build-isolation，见 docs/PUBLISHING.md
    install_requires=[
        'numpy>=1.18.5,<2; python_version<"3.9"',
        'numpy>=2.0; python_version>="3.9"',
        'scipy>=1.7.0',
        'smart_open>=1.8.1',
    ],
    extras_require={
        'distributed': ['Pyro4>=4.27'],
        'vis': ['pandas>=1.0.0', 'scikit-learn>=0.24.0', 'jinja2>=2.11.0', 'numba>=0.51.2', 'pynndescent>=0.5.0', 'funcy>=1.5', 'tqdm>=4.30', 'threadpoolctl>=3.1'],
    },
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: GNU Lesser General Public License v2 (LGPLv2)',
        'Operating System :: OS Independent',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: Implementation :: CPython',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Scientific/Engineering :: Information Analysis',
        'Topic :: Scientific/Engineering :: Visualization',
    ],
)

