"""
Warm split: hide 20% of the known good pairs, and check whether the model finds them.

Why not split ingredients (the previous train_test_split on y_true.index)?
Our model does not learn from the pairs, it only has hyperparameters (alpha, max_df,
top_k_terms). Splitting the PAIRS lets us tune those hyperparameters on the train pairs,
then report the score once on pairs the tuning never saw. Every ingredient stays known.

A pair counts once in both directions: if (i, j) is hidden, (j, i) is hidden too.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

TEST_SIZE = 0.2
SEED = 42


@dataclass
class WarmSplit:
    y_train: pd.DataFrame          # relevance of train pairs (test pairs set to 0)
    y_test: pd.DataFrame           # relevance of test pairs only
    train_rows: np.ndarray         # ingredients with at least one train pair
    test_rows: np.ndarray          # ingredients with at least one test pair
    train_candidates: np.ndarray   # (N, N) bool: partners ranked during tuning
    test_candidates: np.ndarray    # (N, N) bool: partners ranked at test time

    def summary(self) -> str:
        n_train = int((self.y_train.to_numpy() > 0).sum())
        n_test = int((self.y_test.to_numpy() > 0).sum())
        return (f"warm split: {n_train} train / {n_test} test pair entries, "
                f"{len(self.train_rows)} train / {len(self.test_rows)} test ingredients")


def warm_split(y_true: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SEED) -> WarmSplit:
    """Split the good pairs of y_true (> 0) into train and test, symmetrically."""
    Y = np.clip(y_true.to_numpy(dtype=np.float32), 0, None)
    n = Y.shape[0]
    good = (Y > 0) | (Y.T > 0)                    # a pair is good if it is in either top list
    np.fill_diagonal(good, False)

    i, j = np.where(np.triu(good, 1))            # each unordered pair once
    rng = np.random.default_rng(seed)
    is_test = rng.random(len(i)) < test_size
    test = np.zeros((n, n), dtype=bool)
    test[i[is_test], j[is_test]] = True
    test |= test.T

    y_train = np.where(test, 0.0, Y)
    y_test = np.where(test, Y, 0.0)
    eye = np.eye(n, dtype=bool)

    return WarmSplit(
        y_train=pd.DataFrame(y_train, index=y_true.index, columns=y_true.columns),
        y_test=pd.DataFrame(y_test, index=y_true.index, columns=y_true.columns),
        train_rows=np.where((y_train > 0).any(axis=1))[0],
        test_rows=np.where((y_test > 0).any(axis=1))[0],
        # tuning: rank everything except the ingredient itself (test pairs look like non-pairs)
        train_candidates=~eye,
        # test: pairs already known from train are not ranked again
        test_candidates=~eye & ~(good & ~test),
    )
