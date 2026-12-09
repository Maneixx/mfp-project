"""
Ranking metrics: for each ingredient (row), how well does the model rank its true partners?

    Recall@k : share of the true partners found in the top k (divided by min(#true, k)).
    NDCG@k   : like recall, but rewards putting the strongest pairs (highest NPMI) first.
    AUC      : probability that a random true partner is ranked above a random non-partner
               (0.5 = random, 1.0 = perfect). Looks at the whole ranking, not only the top k.

Two fixes compared to the previous evaluate_ndcg_at_k (sklearn.metrics.ndcg_score on full rows):
1. The ingredient itself (diagonal) is never ranked. Before, a model that scored an ingredient
   high with itself lost one of its k slots (the baselines had this problem).
2. Ingredients with no true partner at all are skipped. Before, the ~300 ingredients that never
   appear in a recipe each counted as an NDCG of 0 and pulled the average down by about 40%.
So scores are higher than before, and comparable between models.
"""
import numpy as np
import pandas as pd

DEFAULT_K = 10


def _as_array(x: pd.DataFrame | np.ndarray) -> np.ndarray:
    return x.to_numpy(dtype=np.float64) if isinstance(x, pd.DataFrame) else np.asarray(x, dtype=np.float64)


def _rows(eval_indices, y_true, n: int) -> np.ndarray:
    """Row positions to evaluate: integer positions, or labels of a DataFrame index."""
    if eval_indices is None:
        return np.arange(n)
    idx = np.asarray(eval_indices)
    if isinstance(y_true, pd.DataFrame) and not np.issubdtype(idx.dtype, np.integer):
        return y_true.index.get_indexer(idx)       # labels (e.g. ingredient names)
    return idx.astype(int)                         # integer row positions


def evaluate_ranking(
    s_pred: pd.DataFrame | np.ndarray,
    y_true: pd.DataFrame | np.ndarray,
    k: int = DEFAULT_K,
    eval_indices: list | np.ndarray | pd.Index | None = None,
    candidate_mask: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Mean Recall@k, NDCG@k and AUC over the evaluated rows.

    s_pred         : (N, N) model scores, higher = better partner.
    y_true         : (N, N) relevance, > 0 for true partners (e.g. shrunk NPMI), 0 otherwise.
    eval_indices   : rows (ingredients) to evaluate; default all.
    candidate_mask : (N, N) bool, which partners are ranked for each row; default every other
                     ingredient. The warm split uses it to leave out pairs already known.
    """
    if s_pred.shape != y_true.shape:
        raise ValueError(f"Shape mismatch: s_pred {s_pred.shape} vs y_true {y_true.shape}")
    if isinstance(s_pred, pd.DataFrame) and isinstance(y_true, pd.DataFrame):
        s_pred = s_pred.loc[y_true.index, y_true.columns]

    S, Y = _as_array(s_pred), _as_array(y_true)
    n = Y.shape[0]
    rng = np.random.default_rng(seed)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    recalls, ndcgs, aucs = [], [], []

    for i in _rows(eval_indices, y_true, n):
        cand = np.arange(n) != i
        if candidate_mask is not None:
            cand &= candidate_mask[i]
        cand = np.where(cand)[0]
        rel = np.clip(Y[i, cand], 0, None)
        n_rel = int((rel > 0).sum())
        if n_rel == 0:
            continue                                   # nothing to find for this ingredient

        s = np.nan_to_num(S[i, cand], nan=-np.inf) + rng.random(len(cand)) * 1e-9  # random tie-break
        order = np.argsort(-s)
        top = rel[order[:k]]

        recalls.append((top > 0).sum() / min(n_rel, k))
        ideal = np.sort(rel)[::-1][:k]
        ndcgs.append((top @ discounts[: len(top)]) / (ideal @ discounts[: len(ideal)]))

        n_neg = len(cand) - n_rel
        if n_neg > 0:
            ranks = np.empty(len(cand))
            ranks[order] = np.arange(len(cand), 0, -1)        # best score -> highest rank
            aucs.append((ranks[rel > 0].sum() - n_rel * (n_rel + 1) / 2) / (n_rel * n_neg))

    return {
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "auc": float(np.mean(aucs)) if aucs else 0.0,
        "n_ingredients": len(recalls),
    }


def evaluate_ndcg_at_k(
    s_pred: pd.DataFrame | np.ndarray,
    y_true: pd.DataFrame | np.ndarray,
    k: int = DEFAULT_K,
    eval_indices: list | np.ndarray | pd.Index | None = None,
    candidate_mask: np.ndarray | None = None,
) -> float:
    """Kept for existing code and notebooks: NDCG@k only (now with the two fixes above)."""
    return evaluate_ranking(s_pred, y_true, k=k, eval_indices=eval_indices,
                            candidate_mask=candidate_mask)[f"ndcg@{k}"]
