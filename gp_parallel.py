"""Parallel fitness evaluation for the GP notebooks.

Each GP tree is sent to the worker processes as its string, e.g.
"add(OCCP_rate, min(AGEP, SCHL))", and compiled there exactly the way
deap.gp.compile does it. No DEAP objects are pickled, so this works with
both the "fork" (Linux) and "spawn" (macOS, Windows) start methods.

All random choices (selection, crossover, mutation) stay in the main
process. Workers only score trees, which is deterministic, so a parallel
run gives exactly the same results as a serial run with the same seed.
"""
import os
from multiprocessing import get_context

import numpy as np
from sklearn.metrics import f1_score


def pdiv(a, b):
    """Protected division: a / b, or 1 where |b| is tiny (same as the notebooks)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(b) > 1e-6, a / np.where(np.abs(b) > 1e-6, b, 1.0), 1.0)


# Same names as the primitives registered in the notebooks' PrimitiveSet.
CONTEXT = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": pdiv,
           "neg": np.negative, "max": np.maximum, "min": np.minimum,
           "__builtins__": None}

_WORKER = {}   # data held by each worker process


def _init_worker(names, splits):
    _WORKER["names"] = names
    _WORKER["splits"] = splits


def compile_expr(expr, names):
    """Turn a tree string into a function, as deap.gp.compile does."""
    return eval(f"lambda {','.join(names)}: {expr}", CONTEXT, {})


def predict(expr, names, cols):
    with np.errstate(all="ignore"):
        out = compile_expr(expr, names)(*cols)
    out = np.nan_to_num(np.broadcast_to(np.asarray(out, float), cols[0].shape),
                        nan=0.0, posinf=0.0, neginf=0.0)
    return (out > 0).astype(int)                     # predict > $50k when f(x) > 0


def score(pred, y, sex):
    """F1, sex gap |P(ŷ=1 | male) − P(ŷ=1 | female)| and positive rate."""
    male, female = pred[sex == 1], pred[sex != 1]
    gap = 1.0 if len(male) == 0 or len(female) == 0 else abs(np.mean(male == 1) - np.mean(female == 1))
    return (float(f1_score(y, pred, zero_division=0)), float(gap), float(np.mean(pred == 1)))


def _score_task(task):
    expr, split = task
    cols, y, sex = _WORKER["splits"][split]
    return score(predict(expr, _WORKER["names"], cols), y, sex)


class GPEvaluator:
    """Scores GP tree strings on one or more data splits, in parallel.

    names  : input names, in the order of the PrimitiveSet arguments
    splits : {"train": (list_of_column_arrays, y, sex), "val": (...), ...}
    n_jobs : number of worker processes; None = all cores, 1 = no pool (serial)
    """

    def __init__(self, names, splits, n_jobs=None):
        self.names = list(names)
        self.splits = {k: ([np.asarray(c, float) for c in cols], np.asarray(y), np.asarray(sex))
                       for k, (cols, y, sex) in splits.items()}
        self.n_jobs = os.cpu_count() if n_jobs in (None, -1) else max(1, int(n_jobs))
        self.pool = None
        if self.n_jobs > 1:
            self.pool = get_context().Pool(self.n_jobs, initializer=_init_worker,
                                           initargs=(self.names, self.splits))

    def score(self, exprs, split):
        """Return [(F1, gap, positive_rate), ...] for a list of tree strings."""
        exprs = list(exprs)
        if not exprs:
            return []
        if self.pool is None:
            cols, y, sex = self.splits[split]
            return [score(predict(e, self.names, cols), y, sex) for e in exprs]
        chunk = max(1, len(exprs) // (self.n_jobs * 4))
        return self.pool.map(_score_task, [(e, split) for e in exprs], chunksize=chunk)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
