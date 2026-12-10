# pylda

从Gensim 4.4.0原样提取的LDA包。除包名不同外，模块路径、类名、方法签名、参数默认值、属性、数值行为都与gensim一致，代码可以直接把`gensim`换成`pylda`继续用。

包自身版本为0.0.1，与上游4.4.0解耦，后续按本包自己的节奏发版。`pylda.__version__`返回`0.0.1`，`utils.gensim_version`为同值别名，名字沿用上游不做改动。

## 携带范围

| 模块 | 内容 |
| --- | --- |
| `pylda.models.ldamodel` | `LdaModel`、`LdaState`、`update_dir_prior` |
| `pylda.models.ldamulticore` | `LdaMulticore` |
| `pylda.models.lda_worker` | `LdaWorker`，分布式worker |
| `pylda.models.lda_dispatcher` | `Dispatcher`，分布式调度 |
| `pylda.models.ldaseqmodel` | `LdaSeqModel`，LDA序列模型 |
| `pylda.models.ensemblelda` | `EnsembleLda`，LDA模型集成 |
| `pylda.models.coherencemodel` | `CoherenceModel` |
| `pylda.models.callbacks` | `Callback`、`PerplexityMetric`、`CoherenceMetric`、`DiffMetric`、`ConvergenceVisualizer` |
| `pylda.topic_coherence` | 一致性管道的分段、概率估计、确认度量、聚合 |
| `pylda.corpora.dictionary` | `Dictionary` |
| `pylda.corpora.mmcorpus` | `MmCorpus` |
| `pylda.corpora.indexedcorpus` | `IndexedCorpus`，语料基类 |
| `pylda.matutils` | 稀疏矩阵与BoW互转、`dirichlet_expectation`、`logsumexp`等 |
| `pylda.utils` | 语料判定、随机数、`SaveLoad`等 |
| `pylda.interfaces` | 转换接口基类 |
| `pylda._matutils`、`pylda.corpora._mmreader` | 两个Cython扩展 |

## 与gensim的差异

1. 包名，`import gensim`改为`import pylda`。
2. 上表中的23个源文件在还原包名后与gensim逐字节一致，实现零改动。
3. 唯一一处代码改动在`topic_coherence/text_analysis.py`：把`Word2Vec`从模块顶部导入改为`WordVectorsAccumulator.accumulate`内的延迟导入。原因是pylda不携带word2vec，而LDA常用的c_v、u_mass、c_uci、c_npmi四条一致性路径都不经过这个累加器。
4. 分布式对象前缀改为`pylda.lda_worker`与`pylda.lda_dispatcher`，与gensim的`gensim.lda_worker`区分开，同一台机器上两套包同时跑分布式时不会抢同名Pyro4对象。
5. `utils`里的版本别名保持上游名字`gensim_version`，不做改名，取值为本包版本0.0.1。
6. 根包`__version__`为`0.0.1`，声明与上游版本解耦。

## 编译与安装

两个Cython扩展必须编译，否则`matutils`在导入时会按上游逻辑抛出`NO_CYTHON`。

```bash
python setup_pylda.py build_ext --inplace
python setup_pylda.py install
```

依赖`numpy`、`scipy`、`smart_open`，分布式模式另需`Pyro4`。

## 用法

与gensim写法一致：

```python
from pylda.corpora import Dictionary, MmCorpus
from pylda.models import LdaModel, LdaMulticore, CoherenceModel

texts = [['human', 'interface', 'computer'], ['survey', 'user', 'computer', 'system']]
dictionary = Dictionary(texts)
corpus = [dictionary.doc2bow(text) for text in texts]

model = LdaModel(corpus, num_topics=2, id2word=dictionary, passes=10, random_state=42)
print(model.print_topics(num_topics=2, num_words=5))
print(model[corpus[0]])
print(CoherenceModel(model=model, texts=texts, dictionary=dictionary, coherence='c_v').get_coherence())
```

## 验证

`pylda/test`下是移植自gensim的官方LDA测试，只改了导入路径：

- `test_ldamodel.py`，覆盖训练、推理、增量更新、序列化、多核、一致性、旧版本模型加载
- `test_ldaseqmodel.py`、`test_ensemblelda.py`、`test_lda_callback.py`

`test_api_compat.py`是接口比对测试，逐模块核对公开名字集合、每个名字的类型、函数与类的签名、类的成员与基类链条，并确认导入pylda全程不会加载gensim。

```bash
python -m pytest pylda/test -q
```

## 不包含

word2vec、fasttext、doc2vec、hdp、lsi、nmf、tfidf、bm25、atmodel、phrases、poincare、translation_matrix等非LDA模型；`parsing`、`similarities`、`downloads`；除`Dictionary`与`MmCorpus`之外的语料格式。

## 许可

LGPL-2.1-only，继承自gensim。各文件保留上游版权声明与许可证头。
