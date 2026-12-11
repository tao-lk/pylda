#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# Author: Jan Zikes, Radim Rehurek
# Copyright (C) 2014 Radim Rehurek <me@radimrehurek.com>
# Licensed under the GNU LGPL v2.1 - https://www.gnu.org/licenses/old-licenses/lgpl-2.1.en.html
# Modified by the pylda project, 2026-12: package renamed from gensim to pylda,
# LDA-only subset kept, behaviour changes listed in pylda/README.md.

"""Online Latent Dirichlet Allocation (LDA) in Python, using all CPU cores to parallelize and speed up model training.

The parallelization uses multiprocessing; in case this doesn't work for you for some reason,
try the :class:`pylda.models.ldamodel.LdaModel` class which is an equivalent, but more straightforward and single-core
implementation.

The training algorithm:

* is **streamed**: training documents may come in sequentially, no random access required,
* runs in **constant memory** w.r.t. the number of documents: size of the
  training corpus does not affect memory footprint, can process corpora larger than RAM

Wall-clock `performance on the English Wikipedia <https://radimrehurek.com/gensim/wiki.html>`_ (2G corpus positions,
3.5M documents, 100K features, 0.54G non-zero entries in the final bag-of-words matrix), requesting 100 topics:


====================================================== ==============
 algorithm                                             training time
====================================================== ==============
 LdaMulticore(workers=1)                               2h30m
 LdaMulticore(workers=2)                               1h24m
 LdaMulticore(workers=3)                               1h6m
 old LdaModel()                                        3h44m
 simply iterating over input corpus = I/O overhead     20m
====================================================== ==============

(Measured on `this i7 server <http://www.hetzner.de/en/hosting/produkte_rootserver/ex40ssd>`_
with 4 physical cores, so that optimal `workers=3`, one less than the number of cores.)

This module allows both LDA model estimation from a training corpus and inference of topic distribution on new,
unseen documents. The model can also be updated with new documents for online training.

The core estimation code is based on the `onlineldavb.py script
<https://github.com/blei-lab/onlineldavb/blob/master/onlineldavb.py>`_, by
Matthew D. Hoffman, David M. Blei, Francis Bach:
`'Online Learning for Latent Dirichlet Allocation', NIPS 2010`_.

.. _'Online Learning for Latent Dirichlet Allocation', NIPS 2010: online-lda_
.. _'Online Learning for LDA' by Hoffman et al.: online-lda_
.. _online-lda: https://papers.neurips.cc/paper/2010/file/71f6278d140af599e06ad9bf1ba03cb0-Paper.pdf

Usage examples
--------------
The constructor estimates Latent Dirichlet Allocation model parameters based on a training corpus

.. sourcecode:: pycon

    >>> from pylda.test.utils import common_corpus, common_dictionary
    >>>
    >>> lda = LdaMulticore(common_corpus, id2word=common_dictionary, num_topics=10)

Save a model to disk, or reload a pre-trained model

.. sourcecode:: pycon

    >>> from pylda.test.utils import datapath
    >>>
    >>> # Save model to disk.
    >>> temp_file = datapath("model")
    >>> lda.save(temp_file)
    >>>
    >>> # Load a potentially pretrained model from disk.
    >>> lda = LdaModel.load(temp_file)

Query, or update the model using new, unseen documents

.. sourcecode:: pycon

    >>> other_texts = [
    ...     ['computer', 'time', 'graph'],
    ...     ['survey', 'response', 'eps'],
    ...     ['human', 'system', 'computer']
    ... ]
    >>> other_corpus = [common_dictionary.doc2bow(text) for text in other_texts]
    >>>
    >>> unseen_doc = other_corpus[0]
    >>> vector = lda[unseen_doc]  # get topic probability distribution for a document
    >>>
    >>> # Update the model by incrementally training on the new corpus.
    >>> lda.update(other_corpus)  # update the LDA model with additional documents

"""

import atexit as _atexit
import logging
import os as _os
import queue
import time as _time
import weakref as _weakref
from multiprocessing import Process as _Process, Pool, Queue, cpu_count

import numpy as np

from pylda import utils
from pylda.models.ldamodel import LdaModel, LdaState


logger = logging.getLogger(__name__)


class LdaMulticore(LdaModel):
    """An optimized implementation of the LDA algorithm, able to harness the power of multicore CPUs.
    Follows the similar API as the parent class :class:`~pylda.models.ldamodel.LdaModel`.

    """
    def __init__(self, corpus=None, num_topics=100, id2word=None, workers=None,
                 chunksize=2000, passes=1, batch=False, alpha='symmetric',
                 eta=None, decay=0.5, offset=1.0, eval_every=10, iterations=50,
                 gamma_threshold=0.001, random_state=None, minimum_probability=0.01,
                 minimum_phi_value=0.01, per_word_topics=False, dtype=np.float32):
        """

        Parameters
        ----------
        corpus : {iterable of list of (int, float), scipy.sparse.csc}, optional
            Stream of document vectors or sparse matrix of shape (`num_documents`, `num_terms`).
            If not given, the model is left untrained (presumably because you want to call
            :meth:`~pylda.models.ldamodel.LdaModel.update` manually).
        num_topics : int, optional
            The number of requested latent topics to be extracted from the training corpus.
        id2word : {dict of (int, str),  :class:`pylda.corpora.dictionary.Dictionary`}
            Mapping from word IDs to words. It is used to determine the vocabulary size, as well as for
            debugging and topic printing.
        workers : int, optional
            Number of workers processes to be used for parallelization. If None all available cores
            (as estimated by `workers=cpu_count()-1` will be used. **Note** however that for
            hyper-threaded CPUs, this estimation returns a too high number -- set `workers`
            directly to the number of your **real** cores (not hyperthreads) minus one, for optimal performance.
        chunksize :  int, optional
            Number of documents to be used in each training chunk.
        passes : int, optional
            Number of passes through the corpus during training.
        alpha : {float, numpy.ndarray of float, list of float, str}, optional
            A-priori belief on document-topic distribution, this can be:
                * scalar for a symmetric prior over document-topic distribution,
                * 1D array of length equal to num_topics to denote an asymmetric user defined prior for each topic.

            Alternatively default prior selecting strategies can be employed by supplying a string:
                * 'symmetric': (default) Uses a fixed symmetric prior of `1.0 / num_topics`,
                * 'asymmetric': Uses a fixed normalized asymmetric prior of `1.0 / (topic_index + sqrt(num_topics))`.
        eta : {float, numpy.ndarray of float, list of float, str}, optional
            A-priori belief on topic-word distribution, this can be:
                * scalar for a symmetric prior over topic-word distribution,
                * 1D array of length equal to num_words to denote an asymmetric user defined prior for each word,
                * matrix of shape (num_topics, num_words) to assign a probability for each word-topic combination.

            Alternatively default prior selecting strategies can be employed by supplying a string:
                * 'symmetric': (default) Uses a fixed symmetric prior of `1.0 / num_topics`,
                * 'auto': Learns an asymmetric prior from the corpus.
        decay : float, optional
            A number between (0.5, 1] to weight what percentage of the previous lambda value is forgotten
            when each new document is examined. Corresponds to :math:`\\kappa` from
            `'Online Learning for LDA' by Hoffman et al.`_
        offset : float, optional
            Hyper-parameter that controls how much we will slow down the first steps the first few iterations.
            Corresponds to :math:`\\tau_0` from `'Online Learning for LDA' by Hoffman et al.`_
        eval_every : int, optional
            Log perplexity is estimated every that many updates. Setting this to one slows down training by ~2x.
        iterations : int, optional
            Maximum number of iterations through the corpus when inferring the topic distribution of a corpus.
        gamma_threshold : float, optional
            Minimum change in the value of the gamma parameters to continue iterating.
        minimum_probability : float, optional
            Topics with a probability lower than this threshold will be filtered out.
        random_state : {np.random.RandomState, int}, optional
            Either a randomState object or a seed to generate one. Useful for reproducibility.
            Note that results can still vary due to non-determinism in OS scheduling of the worker processes.
        minimum_phi_value : float, optional
            if `per_word_topics` is True, this represents a lower bound on the term probabilities.
        per_word_topics : bool
            If True, the model also computes a list of topics, sorted in descending order of most likely topics for
            each word, along with their phi values multiplied by the feature length (i.e. word count).
        dtype : {numpy.float16, numpy.float32, numpy.float64}, optional
            Data-type to use during calculations inside model. All inputs are also converted.

        """
        self.workers = max(1, cpu_count() - 1) if workers is None else workers
        self.batch = batch

        if isinstance(alpha, str) and alpha == 'auto':
            raise NotImplementedError("auto-tuning alpha not implemented in LdaMulticore; use plain LdaModel.")

        super(LdaMulticore, self).__init__(
            corpus=corpus, num_topics=num_topics,
            id2word=id2word, chunksize=chunksize, passes=passes, alpha=alpha, eta=eta,
            decay=decay, offset=offset, eval_every=eval_every, iterations=iterations,
            gamma_threshold=gamma_threshold, random_state=random_state, minimum_probability=minimum_probability,
            minimum_phi_value=minimum_phi_value, per_word_topics=per_word_topics, dtype=dtype,
        )

    def update(self, corpus, chunks_as_numpy=False):
        """Train the model with new documents, by EM-iterating over `corpus` until the topics converge
        (or until the maximum number of allowed iterations is reached).

        Train the model with new documents, by EM-iterating over the corpus until the topics converge, or until
        the maximum number of allowed iterations is reached. `corpus` must be an iterable. The E step is distributed
        into the several processes.

        Notes
        -----
        This update also supports updating an already trained model (`self`) with new documents from `corpus`;
        the two models are then merged in proportion to the number of old vs. new documents.
        This feature is still experimental for non-stationary input streams.

        For stationary input (no topic drift in new documents), on the other hand,
        this equals the online update of `'Online Learning for LDA' by Hoffman et al.`_
        and is guaranteed to converge for any `decay` in (0.5, 1].

        Parameters
        ----------
        corpus : {iterable of list of (int, float), scipy.sparse.csc}, optional
            Stream of document vectors or sparse matrix of shape (`num_documents`, `num_terms`) used to update the
            model.
        chunks_as_numpy : bool
            Whether each chunk passed to the inference step should be a np.ndarray or not. Numpy can in some settings
            turn the term IDs into floats, these will be converted back into integers in inference, which incurs a
            performance hit. For distributed computing it may be desirable to keep the chunks as `numpy.ndarray`.

        """
        try:
            lencorpus = len(corpus)
        except TypeError:
            logger.warning("input corpus stream has no len(); counting documents")
            lencorpus = sum(1 for _ in corpus)
        if lencorpus == 0:
            logger.warning("LdaMulticore.update() called with an empty corpus")
            return

        self.state.numdocs += lencorpus

        if self.batch:
            updatetype = "batch"
            updateafter = lencorpus
        else:
            updatetype = "online"
            updateafter = self.chunksize * self.workers
            if _MSTEP_CHUNKS:
                updateafter = min(lencorpus, self.chunksize * _MSTEP_CHUNKS)
        eval_every = self.eval_every or 0
        evalafter = min(lencorpus, eval_every * updateafter)

        updates_per_pass = max(1, lencorpus / updateafter)
        logger.info(
            "running %s LDA training, %s topics, %i passes over the supplied corpus of %i documents, "
            "updating every %i documents, evaluating every ~%i documents, "
            "iterating %ix with a convergence threshold of %f",
            updatetype, self.num_topics, self.passes, lencorpus, updateafter,
            evalafter, self.iterations, self.gamma_threshold
        )

        if updates_per_pass * self.passes < 10:
            logger.warning(
                "too few updates, training might not converge; "
                "consider increasing the number of passes or iterations to improve accuracy"
            )

        # rho is the "speed" of updating; TODO try other fncs
        # pass_ + num_updates handles increasing the starting t for each pass,
        # while allowing it to "reset" on the first pass of each update
        def rho():
            return pow(self.offset + pass_ + (self.num_updates / self.chunksize), -self.decay)

        def process_result_queue(force=False):
            """
            Clear the result queue, merging all intermediate results, and update the
            LDA model if necessary.

            """
            merged_new = False
            while not result_queue.empty():
                kind, payload = result_queue.get()
                if kind != _RESULT:
                    # readiness and rebind acknowledgements share the queue with results
                    continue
                other.merge(payload)
                queue_size[0] -= 1
                merged_new = True

            if (force and merged_new and queue_size[0] == 0) or (other.numdocs >= updateafter):
                self.do_mstep(rho(), other, pass_ > 0)
                other.reset()
                if eval_every > 0 and (force or (self.num_updates / updateafter) % eval_every == 0):
                    self.log_perplexity(chunk, total_docs=lencorpus)

        logger.info("training LDA model using %i processes", self.workers)
        job_queue, result_queue, pool = self._acquire_pool()

        for pass_ in range(self.passes):
            queue_size, reallen = [0], 0
            other = LdaState(self.eta, self.state.sstats.shape)

            chunk_stream = utils.grouper(corpus, self.chunksize, as_numpy=chunks_as_numpy)
            for chunk_no, chunk in enumerate(chunk_stream):
                reallen += len(chunk)  # keep track of how many documents we've processed so far

                # put the chunk into the workers' input job queue
                while True:
                    try:
                        job_queue.put((_CHUNK, chunk_no, chunk, self.state), block=False)
                        queue_size[0] += 1
                        logger.info(
                            "PROGRESS: pass %i, dispatched chunk #%i = documents up to #%i/%i, "
                            "outstanding queue size %i",
                            pass_, chunk_no, chunk_no * self.chunksize + len(chunk), lencorpus, queue_size[0]
                        )
                        break
                    except queue.Full:
                        # in case the input job queue is full, keep clearing the
                        # result queue, to make sure we don't deadlock
                        process_result_queue()

                process_result_queue()
                if _MSTEP_SYNC:
                    # 一个窗口只放这么多分片，等它们全部回来并做完 M 步再继续
                    while queue_size[0] > 0:
                        process_result_queue(force=True)
            # endfor single corpus pass

            # wait for all outstanding jobs to finish
            while queue_size[0] > 0:
                process_result_queue(force=True)

            if reallen != lencorpus:
                raise RuntimeError("input corpus size changed during training (don't use generators as input)")
        # endfor entire update

        if pool is not None:
            # A pool created for this call only, because the cached one could not be
            # rebound to this model. It keeps the old behaviour of tearing down.
            pool.terminate()

    def _acquire_pool(self):
        """Return `(job_queue, result_queue, pool)` ready for this model.

        The returned queues are the ones the workers already read from. `pool` is None
        when the module-level pool was reused, otherwise it is a private pool that the
        caller must terminate.
        """
        entry = _shared_pool(self.workers)
        if entry is not None:
            if _bind(entry, self, self.workers):
                return entry["job_queue"], entry["result_queue"], None
            # A half bound pool would keep training the previous model, so drop it and
            # let the fallback path below serve this model instead.
            _ENTRIES.pop(self.workers, None)
            _close(entry)

        logger.warning("shared pool could not be rebound, falling back to a private pool")
        job_queue = Queue(maxsize=2 * self.workers)
        result_queue = Queue()
        pool = Pool(self.workers, _worker_loop, (job_queue, result_queue, self))
        return job_queue, result_queue, pool


def worker_e_step(input_queue, result_queue, worker_lda):
    """Perform E-step for each job.

    Parameters
    ----------
    input_queue : queue of (int, list of (int, float), :class:`~pylda.models.lda_worker.Worker`)
        Each element is a job characterized by its ID, the corpus chunk to be processed in BOW format and the worker
        responsible for processing it.
    result_queue : queue of :class:`~pylda.models.ldamodel.LdaState`
        After the worker finished the job, the state of the resulting (trained) worker model is appended to this queue.
    worker_lda : :class:`~pylda.models.ldamulticore.LdaMulticore`
        LDA instance which performed e step
    """
    logger.debug("worker process entering E-step loop")
    while True:
        logger.debug("getting a new job")
        chunk_no, chunk, w_state = input_queue.get()
        logger.debug("processing chunk #%i of %i documents", chunk_no, len(chunk))
        worker_lda.state = w_state
        worker_lda.sync_state()
        worker_lda.state.reset()
        worker_lda.do_estep(chunk)  # TODO: auto-tune alpha?
        del chunk
        logger.debug("processed chunk, queuing the result")
        result_queue.put(worker_lda.state)
        worker_lda.state = None
        logger.debug("result put")


# Job tags for the cached pool. Workers keep the model they were bound to and only
# rebuild it when a rebind job arrives, so a pool survives across models.
_CHUNK = "chunk"
_REBIND = "rebind"
_RESULT = "result"
_ACK = "ack"
_READY = "ready"

# A child re-imports numpy and this package on Windows, which takes about a second when
# the machine is idle and much longer when it is busy, so readiness is not probed with a
# short fixed timeout: the wait scales with the number of processes and gives up as soon
# as a process is found dead.
_READY_TIMEOUT_BASE = 30.0
_READY_TIMEOUT_PER_WORKER = 10.0

# M 步的聚合窗口，以 chunksize 为单位。None 表示沿用上游的 chunksize * workers。
# 设成 1 时窗口等于 chunksize，和 LdaModel 的 update_every=1 步数完全相同，
# 但每个窗口都要等齐结果再更新，并行度会掉，属于实验开关，默认不改上游行为。
_MSTEP_CHUNKS = None

# 与 _MSTEP_CHUNKS 配套的严格同步开关：派完一个窗口内的分片就等齐做完 M 步，
# 再派下一个窗口。默认关闭，开启后 worker 拿到的 lambda 不会是过期的，
# 但并行流水线被打断，只用于验证"步数对齐到底能不能复现 LdaModel"。
_MSTEP_SYNC = False

_ENTRIES = {}


def _worker_loop(input_queue, result_queue, initial_lda):
    """Worker loop shared by the cached pool and the one-off fallback pool."""
    worker_lda = initial_lda
    result_queue.put((_READY, _os.getpid()))
    while True:
        job = input_queue.get()
        if job is None:
            return
        if job[0] == _REBIND:
            worker_lda = job[1]
            result_queue.put((_ACK, _os.getpid()))
            continue
        _, chunk_no, chunk, w_state = job
        worker_lda.state = w_state
        worker_lda.sync_state()
        worker_lda.state.reset()
        worker_lda.do_estep(chunk)  # TODO: auto-tune alpha?
        del chunk
        result_queue.put((_RESULT, worker_lda.state))
        worker_lda.state = None


def _shared_pool(workers):
    """Return the cached pool entry for `workers`, creating it on first use.

    A child process costs about 0.3s to start on Windows, because it re-imports numpy,
    scipy and this package, so spawning a fresh set of workers for every model throws
    that cost away once per model. The pool is therefore kept for the life of the
    process and rebound to each new model instead.

    Returns None when the workers could not be started, in which case the caller falls
    back to a private pool.
    """
    entry = _ENTRIES.get(workers)
    if entry is not None:
        return entry

    job_queue = Queue(maxsize=2 * workers)
    result_queue = Queue()
    procs = [_Process(target=_worker_loop, args=(job_queue, result_queue, None))
             for _ in range(workers)]
    for proc in procs:
        proc.daemon = True
        proc.start()

    entry = {
        "job_queue": job_queue,
        "result_queue": result_queue,
        "procs": procs,
        "model_ref": None,
    }
    if not _wait_for(entry, _READY, workers):
        _close(entry)
        return None
    _ENTRIES[workers] = entry
    return entry


def _wait_for(entry, tag, count):
    """Collect `count` distinct process ids that reported `tag`, False on failure."""
    result_queue, procs = entry["result_queue"], entry["procs"]
    seen = set()
    deadline = _time.time() + _READY_TIMEOUT_BASE + _READY_TIMEOUT_PER_WORKER * len(procs)
    while len(seen) < count:
        if not all(proc.is_alive() for proc in procs):
            return False
        if _time.time() > deadline:
            return False
        try:
            kind, payload = result_queue.get(timeout=0.05)
        except queue.Empty:
            continue
        if kind == tag:
            seen.add(payload)
    return True


def _drain(result_queue):
    while True:
        try:
            result_queue.get_nowait()
        except queue.Empty:
            return


def _bind(entry, model, workers):
    """Bind every worker of `entry` to `model`, returning True on success.

    Workers announce the process id they acked from, so the parent can tell how many
    distinct workers hold the model. Identity is tracked with a weak reference rather
    than ``id(model)``: Python reuses object ids, so an id comparison would happily
    treat a brand new model as already bound and leave the workers training the
    previous one.
    """
    ref = entry["model_ref"]
    if ref is not None and ref() is model:
        return True

    job_queue = entry["job_queue"]
    _drain(entry["result_queue"])
    for _ in range(workers):
        job_queue.put((_REBIND, model))
    if not _wait_for(entry, _ACK, workers):
        return False
    entry["model_ref"] = _weakref.ref(model)
    return True


def _close(entry):
    for proc in entry["procs"]:
        if proc.is_alive():
            proc.terminate()
    for proc in entry["procs"]:
        proc.join(timeout=1.0)


def _shutdown_pools():
    for entry in list(_ENTRIES.values()):
        _close(entry)
    _ENTRIES.clear()


_atexit.register(_shutdown_pools)
