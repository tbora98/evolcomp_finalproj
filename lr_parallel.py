"""Parallel logistic-regression fitting for the feature-selection notebooks.

Each worker process receives the training data once. A task is the list of
column indices of one feature subset; the worker fits the model and sends the
fitted model back. liblinear with a fixed random_state is deterministic, so a
model fitted in a worker is identical to one fitted in the main process.
"""
import os
from multiprocessing import get_context

import numpy as np
from sklearn.linear_model import LogisticRegression

_WORKER = {}   # data held by each worker process


def _init_worker(X, y, seed):
    _WORKER["X"], _WORKER["y"], _WORKER["seed"] = X, y, seed


def fit(X, y, cols, seed):
    model = LogisticRegression(max_iter=1000, solver="liblinear", random_state=seed)
    model.fit(X[:, cols], y)
    return model


def _fit_task(cols):
    return fit(_WORKER["X"], _WORKER["y"], cols, _WORKER["seed"])


class LREvaluator:
    """Fits logistic-regression models on column subsets of X, in parallel.

    n_jobs : number of worker processes; None = all cores, 1 = no pool (serial)
    """

    def __init__(self, X, y, seed, n_jobs=None):
        self.X, self.y, self.seed = X, np.asarray(y), seed
        self.n_jobs = os.cpu_count() if n_jobs in (None, -1) else max(1, int(n_jobs))
        self.pool = None
        if self.n_jobs > 1:
            self.pool = get_context().Pool(self.n_jobs, initializer=_init_worker,
                                           initargs=(self.X, self.y, self.seed))

    def fit_many(self, col_lists):
        """Return one fitted model per list of column indices."""
        col_lists = list(col_lists)
        if not col_lists:
            return []
        if self.pool is None:
            return [fit(self.X, self.y, c, self.seed) for c in col_lists]
        chunk = max(1, len(col_lists) // (self.n_jobs * 4))
        return self.pool.map(_fit_task, col_lists, chunksize=chunk)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
