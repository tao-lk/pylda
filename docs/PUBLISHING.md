# 发布手册

从本地构建到 GitHub、PyPI、国内镜像与 conda 的完整流程。命令按 Windows 写，Linux 与 macOS 只差激活虚拟环境那句。

## 一、发布前必须确认的三处

1. `setup_pylda.py` 里的 `url`、`project_urls` 指向 `https://github.com/tao-lk/pylda`，换仓库时同步改这里
2. 同一处的 `author` 是 `tao-lk`，`author_email` 是 `15682528829@163.com`，这两项会公开显示在 PyPI 详情页
3. `version` 每次发版必须递增，PyPI 不允许覆盖已发布的同一个版本号，只能造新版本

版本号建议先走 `0.0.x` 一段，接口稳定后再进 `0.1.0`。`CHANGELOG.md` 的分支链接写的是 `main`，本地分支也要用 `main`，否则详情页的 Changelog 链接会 404。

## 二、本地构建与自检

本地跑一遍只为自检，正式发出去的 wheel 由 CI 的两代矩阵产出，见第九节。先把构建环境准备好，不要用系统解释器乱装：

```powershell
D:\Python312\python.exe -m venv .venv-build
.venv-build\Scripts\python.exe -m pip install -U pip build twine "numpy==1.26.0" -i https://mirrors.cloud.tencent.com/pypi/simple
```

本机 numpy 决定本地出来的 wheel 属于哪一代：装 1.26 就编出 numpy 1.x 的扩展，只有 numpy 1.x 环境能用；装 2.x 才是 3.9 以上要发的那一类。

Windows 上扩展编译要 MSVC。setuptools 认不出 VS 18，必须把 vcvarsall 的结果搬进当前进程，这段逻辑写在 `scripts/build_wheel.ps1` 里，直接跑即可：

```powershell
pwsh -NoProfile -File scripts\build_wheel.ps1
pwsh -NoProfile -File scripts\build_wheel.ps1 -Python D:\Python38\python.exe -Out dist_cp38
```

脚本做四件事：调 vcvarsall x64 并把 `set` 的输出注入当前进程；把 `VCToolsInstallDir\bin\Hostx64\x64` 提到 PATH 最前，否则 `D:\rtools45\usr\bin\link.exe` 会抢在 MSVC 的 link 前面；设 `DISTUTILS_USE_SDK=1` 与 `MSSdk=1` 让 setuptools 直接用这份环境；最后以 `--no-isolation` 调 build，确保用的是构建环境里那颗 numpy 而不是临时拉的。

sdist 不含扩展，不需要编译器，单独产一次即可：

```powershell
.venv-build\Scripts\python.exe -m build --sdist
.venv-build\Scripts\python.exe -m twine check dist/*
```

上传前先看三样东西：

```powershell
# sdist 里有没有前端 js 与 np1 的 C，期望 10 与 2
D:\Python312\python.exe -c "import tarfile,glob;t=tarfile.open(glob.glob('dist/*.tar.gz')[0]);n=t.getnames();print(len([x for x in n if '/vis/js/' in x]),[x.split('/')[-1] for x in n if x.endswith('_np1.c')])"

# wheel 里的 pyd 与 js
D:\Python312\python.exe -c "import zipfile,glob;z=zipfile.ZipFile(glob.glob('dist/*.whl')[0]);n=z.namelist();print([x for x in n if x.endswith('.pyd')]);print(len([x for x in n if 'vis/js/' in x]))"

# 换台干净虚拟环境装一遍，注意要离开源码目录，否则 import 到的是源码树
D:\Python312\python.exe -m venv tmp_install_test
tmp_install_test\Scripts\python.exe -m pip install dist_np2\*.whl "pylda[vis]" -i https://mirrors.cloud.tencent.com/pypi/simple
cd $env:TEMP
& F:\gensim-develop\tmp_install_test\Scripts\python.exe -c "import pylda, pylda.vis; print(pylda.__version__)"
```

装上 wheel 后必须真的跑一次 `prepare` 加 `prepare_views` 出个 HTML，这一步能同时验证扩展 ABI、package_data 的 js 与七张视图的依赖是否齐。已验证过的期望：干净 numpy 2.5.5 环境、K=3、六篇语料，产出约 110KB HTML，`views` 的键是 cloud、cluster、docmap、flow、meta、network、similarity。

sdist 必须包含 `pylda/_matutils_np1.c`、`pylda/corpora/_mmreader_np1.c` 与 `pylda/vis/js/*.js`，缺前者装不上，缺后者页面空白。这三项由 `MANIFEST.in` 保证。

## 三、先发 TestPyPI

TestPyPI 与 PyPI 是两套独立账号，需要单独注册，建议每次发版都先在那里试一遍。

```powershell
.venv-build\Scripts\python.exe -m twine upload --repository testpypi dist/*
D:\Python312\python.exe -m pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple pylda==0.0.1
```

`--extra-index-url` 不能省，TestPyPI 上没有 numpy、scipy、smart_open，只从它会找不到依赖。

## 四、发正式 PyPI

用 API token 上传，token 在 PyPI 的 Account settings 里生成，权限选整个账号或限定到项目。

```powershell
$env:TWINE_USERNAME = "__token__"
$env:TWINE_PASSWORD = "pypi-xxxxxxxx"
.venv-build\Scripts\python.exe -m twine upload dist/*
```

更推荐的是 Trusted Publishing，不存 token：在 PyPI 项目页的 Publishing 里填仓库地址、workflow 文件名 `publish.yml`、environment 名 `pypi`，之后打 tag 触发 release 就自动上传。本仓库的 `.github/workflows/publish.yml` 已经按这个方式写好。

## 五、国内镜像源不用单独上传

腾讯云、阿里云、中科大、华为云这些源都是从 PyPI 定时同步的，不需要你向它们上传任何东西。包一进 PyPI，几分钟到几小时后各源就有了。

默认用腾讯云，阿里云备用。清华 TUNA 偶有波动，遇到连不上就临时换回其他源，不要把它写进长期配置。

| 源 | index 地址 | 实测 |
| --- | --- | --- |
| 腾讯云 | `https://mirrors.cloud.tencent.com/pypi/simple` | 3.2 秒 |
| 阿里云 | `https://mirrors.aliyun.com/pypi/simple` | 3.3 秒 |
| 中科大 | `https://pypi.mirrors.ustc.edu.cn/simple` | 备用 |
| 华为云 | `https://repo.huaweicloud.com/repository/pypi/simple` | 备用 |

上面两个秒数是本机下 `pip download smart_open --no-deps` 与 `pip download six --no-deps` 的总耗时，含 pip 自身启动开销，两源实际差距不大，选腾讯云是因为稳定。

临时指定用 `-i`，长期换源写进用户级配置，一次配好后面所有命令都走腾讯云：

```powershell
pip config set global.index-url https://mirrors.cloud.tencent.com/pypi/simple
pip config set install.trusted-host mirrors.cloud.tencent.com
```

验证发布是否已同步：

```powershell
.venv-build\Scripts\python.exe -m pip download pylda --no-deps -i https://mirrors.cloud.tencent.com/pypi/simple -d tmp_dl
```

若刚发完几分钟内取不到，是同步还没跑完，换个镜像再试或等一会。真要让某个源立刻收录，只能联系该源维护者手动触发，频率受限。

## 六、uv

uv 读的是同一个 index，装法就是普通命令：

```powershell
uv add pylda
uv add "pylda[vis]"
uv pip install pylda --index-url https://mirrors.cloud.tencent.com/pypi/simple
```

uv 会挑与当前解释器匹配的 wheel，没有匹配就回落到 sdist 现编，此时需要本机有 C 编译器与 Cython。

## 七、conda

两条路，按投入选。

**conda-forge**：社区维护，正规路线。包进 PyPI 后，在 `conda-forge/staged-recipes` 提一个 PR，写 `meta.yaml`，声明源码地址、依赖、构建脚本。审核通过后自动生成 feedstock，后续版本靠 bot 自动提 PR。好处是 `conda install -c conda-forge pylda` 直接可用，多平台多 Python 版本由 conda-forge 的基础设施负责。

`meta.yaml` 的关键片段：

```yaml
package:
  name: pylda
  version: "0.0.1"
source:
  url: https://pypi.org/packages/source/p/pylda/pylda-0.0.1.tar.gz
  sha256: <填 sdist 的 sha256>
requirements:
  build:
    - python
    - setuptools
    - numpy
    - cython
  host:
    - python
    - numpy
    - scipy
  run:
    - python
    - numpy
    - scipy
    - smart_open
test:
  imports:
    - pylda
```

**自建 channel**：更快，但用户要加你的源。

```powershell
conda install -n base conda-build anaconda-client
conda build conda-recipe
anaconda upload -u tao-lk D:\conda-bld\win-64\pylda-0.0.1-*.tar.bz2
```

用户侧 `conda install -c tao-lk pylda`。Anaconda.org 免费账号就能建 channel。

## 八、GitHub 建仓与首推

```powershell
git remote add origin https://github.com/tao-lk/pylda.git
git branch -M main
git push -u origin main
```

仓库里已备好三个 workflow：

| 文件 | 触发 | 作用 |
| --- | --- | --- |
| `tests.yml` | push、PR | 3.8 到 3.12 乘三种系统跑移植过来的 LDA 测试 |
| `wheels.yml` | 打 `v*` tag 或手动 | cibuildwheel 出 cp38 与 cp39 到 cp312 的 wheel |
| `publish.yml` | 发 release 或手动 | sdist 加全套 wheel，Trusted Publishing 上传 PyPI |

发版流程：改版本号、提交、`git tag v0.0.1`、`git push --tags`、在 GitHub 上把这个 tag 发成 release，`publish.yml` 自动跑完上传。

## 九、wheel 矩阵与 numpy 两代的分工

这是本包发布时唯一需要特别小心的地方。扩展与 numpy 的 ABI 是单向硬绑定，实测 numpy 1.26 编的 pyd 在 numpy 2.2 下导入直接报 `numpy.core.multiarray failed to import`，反过来同样不行。所以一个 wheel 不可能同时服务两代 numpy。

现有的分工：

| Python | 编译用 numpy | 运行要求 | 原因 |
| --- | --- | --- | --- |
| 3.8 | 1.24.4 | numpy 1.x | numpy 2 不支持 3.8，天然只有 1.x |
| 3.9 到 3.12 | 2.x | numpy 2.x | numpy 2 编译的扩展只能在 2.x 上跑 |

后果是 3.9 到 3.12 且坚持 numpy 1.x 的用户装不了预编译 wheel，元数据里的 `numpy>=2.0` 会让他们装包时被升级 numpy。要留在 1.x 只有一条路，绕开依赖解析从源码现编：

```powershell
D:\Python310\python.exe -m pip install pylda --no-deps --no-build-isolation
```

`--no-deps` 连 scipy 与 smart_open 的检查也跳过了，装前自行确认。这条命令要求本机 numpy 在 1.x 且已装 Cython，`setup_pylda.py` 会自动走 `_np1.c` 分支，产物与运行期 numpy 对齐。

依赖声明写在 `setup_pylda.py` 的 `install_requires` 里，带环境标记：

```python
'numpy>=1.18.5,<2; python_version<"3.9"',
'numpy>=2.0; python_version>="3.9"',
```

这个标记与 wheel 的实际编译方式必须保持一致，改节二的分工表时同步改这里，否则会出现装得上但导入即崩的情况。

`CIBW_BEFORE_BUILD` 配 `CIBW_BUILD_FRONTEND: "build; args: --no-isolation"` 就是为了让 CI 用指定的 numpy 编译，而不是让构建隔离环境自己装最新 numpy。

## 十、许可与合规清单

发布件里必须带这几项，缺任何一项都可能被下游合规审查卡住。

- `COPYING` 与 `LICENSE`：LGPL-2.1 全文，两份内容一致
- `THIRD_PARTY_NOTICES.md`：gensim、pyLDAvis、mpld3、umap-learn、d3 的来源、许可证、改动范围
- 各源文件头部的原始版权声明与修改声明，LGPL-2.1 第 5 条要求被修改的文件带改动说明，33 个从 gensim 派生的文件都已加
- PyPI 元数据里的 `license` 与 `license_files`，`twine check` 会读这两项

发布后若有人要求源码，指向 GitHub 仓库即可满足 LGPL 的源码可得义务；同时在 release 页面挂一份 sdist，双保险。

## 十一、常见报错

| 报错 | 原因 | 处理 |
| --- | --- | --- |
| `File already exists` | 同一个版本号重复上传 | 改版本号重发，PyPI 不允许覆盖 |
| `InvalidDistribution: ... license` | 元数据里的 license 格式不合规 | 用 SPDX 标识 `LGPL-2.1-only`，并把全文放进 `license_files` |
| `numpy.core.multiarray failed to import` | wheel 与运行期 numpy 不是同一代 | 按第九节换 wheel 或从 sdist 现编 |
| `Microsoft Visual C++ 14.0 or greater is required` | Windows 缺编译器 | 装 Build Tools，或走 conda-forge 由它代编 |
| `ModuleNotFoundError: Cython` | numpy 2 环境从 sdist 装但没装 Cython | `pip install Cython`，或改用 `python_version<'3.9'` 的 wheel |
| 页面打开空白 | sdist 漏了 `pylda/vis/js` | 检查 `MANIFEST.in` 与 sdist 内容 |
