# -*- coding: utf-8 -*-
"""内置 umap 与本机 scikit-learn 的参数名适配。

umap 上游 0.5.9 之后改用 sklearn 的 ``ensure_all_finite``，
而 1.5 及以前的 sklearn 只认 ``force_all_finite``。这里按被调函数签名翻译，
两边都能跑，不改上游调用点。
"""
import inspect

from sklearn.metrics import pairwise_distances as _pairwise_distances
from sklearn.utils import check_array as _check_array
from sklearn.utils import check_X_y as _check_X_y


def _translate(fn, kwargs):
    if "ensure_all_finite" not in kwargs:
        return kwargs
    value = kwargs.pop("ensure_all_finite")
    params = inspect.signature(fn).parameters
    # sklearn 1.6 起同时留着新旧两个名字，旧名只是转发并告警，优先用新名；
    # 1.5 及以前只有旧名，那条分支才是真正要保留参数的路径
    if "ensure_all_finite" in params:
        kwargs["ensure_all_finite"] = value
    elif "force_all_finite" in params:
        kwargs.setdefault("force_all_finite", value)
    return kwargs


def check_array(*args, **kwargs):
    return _check_array(*args, **_translate(_check_array, kwargs))


def check_X_y(*args, **kwargs):
    return _check_X_y(*args, **_translate(_check_X_y, kwargs))


def pairwise_distances(*args, **kwargs):
    return _pairwise_distances(*args, **_translate(_pairwise_distances, kwargs))
