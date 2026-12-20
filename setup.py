#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""构建 pylda。

仓库根就是包目录本身，因此用 package_dir 把 pylda 映射到当前目录，
安装后 import pylda 命中的是根下的 __init__.py。

两个 C 扩展都直接摸 numpy 的 C API。树里的 _matutils_np1.c 与
corpora/_mmreader_np1.c 是 Cython 对 numpy 1.x 生成的 C，numpy 2.x 环境
则当场编译 .pyx，靠这个分支让同一份源码在 3.8 到 3.12 都能装。
"""

import os

import numpy
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py

NP_MAJOR = int(numpy.__version__.split('.')[0])

ext_modules = [
    Extension(
        'pylda._matutils',
        ['_matutils_np1.c'] if NP_MAJOR < 2 else ['_matutils.pyx'],
    ),
    Extension(
        'pylda.corpora._mmreader',
        ['corpora/_mmreader_np1.c'] if NP_MAJOR < 2 else ['corpora/_mmreader.pyx'],
    ),
]

if NP_MAJOR >= 2:
    from Cython.Build import cythonize

    ext_modules = cythonize(ext_modules, language_level=3)

HERE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(HERE, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()


class CustomBuildExt(build_ext):
    """把 numpy 头文件加进扩展的编译参数。"""

    def finalize_options(self):
        build_ext.finalize_options(self)
        self.include_dirs.append(numpy.get_include())


class FlatBuildPy(build_py):
    """package_dir 把 pylda 指向仓库根，根下的 setup.py 会被当成包内模块收进去。"""

    def find_package_modules(self, package, package_dir):
        modules = build_py.find_package_modules(self, package, package_dir)
        return [m for m in modules if m[1] != 'setup']


setup(
    name='pylda-topic',
    version='0.2.35',
    description='Latent Dirichlet Allocation extracted from Gensim, drop-in for gensim.models.ldamodel',
    long_description=long_description,
    long_description_content_type='text/markdown',

    ext_modules=ext_modules,
    cmdclass={'build_ext': CustomBuildExt, 'build_py': FlatBuildPy},
    packages=[
        'pylda',
        'pylda.corpora',
        'pylda.models',
        'pylda.test',
        'pylda.topic_coherence',
        'pylda.umap',
        'pylda.vis',
        'pylda.geo',
        'pylda.assess',
        'pylda.construct',
        'pylda.qca',
        'pylda.pmc',
    ],
    package_dir={'pylda': '.'},
    package_data={
        'pylda': ['skills/pylda/*', 'skills/pylda/references/*',
                  'vis/js/*.js', 'vis/js/*.css', '*.c', '*.pyx',
                  'corpora/*.c', 'corpora/*.pyx'],
        'pylda.test': ['test_data/*', 'test_data/DTM/*'],
        'pylda.geo': ['*.md'],
    },

    url='https://github.com/tao-lk/pylda',
    project_urls={
        'Source': 'https://github.com/tao-lk/pylda',
        'Issues': 'https://github.com/tao-lk/pylda/issues',
    },
    author='tao-lk',
    author_email='15682528829@163.com',
    keywords='lda topic model gensim pyLDAvis visualization',

    license='LGPL-2.1-only',
    license_files=['LICENSE'],
    zip_safe=False,
    python_requires='>=3.8',
    # 扩展与 numpy 的 ABI 单向绑定，预编译 wheel 只能服务一代 numpy：
    # 3.8 永远只有 numpy 1.x，3.9 起的 wheel 一律用 numpy 2 编译，运行期也要求 2.x。
    # 3.9 以上坚持 numpy 1.x 的用户须从源码装，并加 --no-deps --no-build-isolation
    install_requires=[
        'numpy>=1.18.5,<2; python_version<"3.9"',
        'numpy>=2.0; python_version>="3.9"',
        'scipy>=1.7.0',
        'smart_open>=1.8.1',
    ],
    extras_require={
        'distributed': ['Pyro4>=4.27'],
        'vis': [
            'pandas>=1.0.0',
            'scikit-learn>=0.24.0',
            'jinja2>=2.11.0',
            'numba>=0.51.2',
            'pynndescent>=0.5.0',
            'funcy>=1.5',
            'tqdm>=4.30',
            'threadpoolctl>=3.1',
        ],
        # 地理分析按功能拆三档，裸装 pylda 不拉任何一个
        'geo': [
            'pandas>=1.0.0',
            'scikit-learn>=0.24.0',
            'shapely>=1.8.0',
            'matplotlib>=3.3.0',
        ],
        'geo3d': [
            'plotly>=5.0.0',
        ],
        'geoall': [
            'pandas>=1.0.0',
            'scikit-learn>=0.24.0',
            'shapely>=1.8.0',
            'matplotlib>=3.3.0',
            'plotly>=5.0.0',
        ],
        # 评价、构念映射与模糊集比较三个包共用这一档
        'analysis': [
            'pandas>=1.0.0',
            'scipy>=1.6.0',
            'matplotlib>=3.3.0',
        ],
        # 情感层只有词云图依赖 wordcloud，其余五图靠 matplotlib 即可
        'sentiment': [
            'pandas>=1.0.0',
            'scipy>=1.6.0',
            'matplotlib>=3.3.0',
            'wordcloud>=1.8.0',
        ],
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

