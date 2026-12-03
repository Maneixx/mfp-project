import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score

def ndcg_at_k(predicted_list: list[str], recipes_list: list[str], k: int = 10) -> float:
    """
    The function computes a model score called NDCG@k,
    which compares a list of k predicted ingredients versus k actual ingredients that pair well together.
    The scoring takes into account how many ingredients figues in both list and is sensitive to the position
    of common ingredients in the list. Higher up ingredients wieghts more in the scoring metrics.
    """
    predicted_k = predicted_list[:k]
    gt_k = recipes_list[:k]

    # Build combined candidate vocabulary
    vocab = list(dict.fromkeys(gt_k + predicted_k))

    # Map order in each list to descending numeric scores (10 down to 1)
    gt_scores = {item: (k - idx) for idx, item in enumerate(gt_k)}
    pred_scores = {item: (k - idx) for idx, item in enumerate(predicted_k)}

    y_true = np.array([[gt_scores.get(item, 0.0) for item in vocab]])
    y_score = np.array([[pred_scores.get(item, 0.0) for item in vocab]])

    return float(ndcg_score(y_true, y_score, k=k))


#To use a train test split as indices in this function, this code can be used:
# train_idx, test_idx = train_test_split(y_true.index, test_size=0.2, random_state=42)


def evaluate_ndcg_at_k(
    s_pred: pd.DataFrame,
    y_true: pd.DataFrame,
    k: int = 10,
    eval_indices: pd.Index | list | np.ndarray | None = None,
) -> float:
    """
    Compute mean NDCG@k across ingredient rows between prediction dataframe and pairing score df from recipes (y_true).
    Both df must be ingredients x ingredients dataframe with pairing scores as intersection
    Evaluation indices are the indices used for evaluation, from train_test_split function. (example above)
    """
    #Shape must be the same between two dataframe
    if s_pred.shape != y_true.shape:
        raise ValueError(f"Shape mismatch: s_pred {s_pred.shape} vs y_true {y_true.shape}")

    # Ensure row/column labels match (auto-aligns if labels exist in a different order)
    if not s_pred.index.equals(y_true.index) or not s_pred.columns.equals(y_true.columns):
        if set(s_pred.index) == set(y_true.index) and set(s_pred.columns) == set(y_true.columns):
            s_pred = s_pred.loc[y_true.index, y_true.columns]
        else:
            raise ValueError("s_pred and y_true must share the exact same index and column labels.")

    y_true_arr = y_true.to_numpy(dtype=np.float32)
    s_pred_arr = s_pred.to_numpy(dtype=np.float32)
    n = y_true_arr.shape[0]

    if eval_indices is None:
        row_positions = np.arange(n)
    else:
        eval_list = list(eval_indices)
        # Accept either index labels (e.g., ingredient names / entity_ids) or integer positions
        if not isinstance(y_true.index, pd.RangeIndex) and all(idx in y_true.index for idx in eval_list):
            row_positions = y_true.index.get_indexer(eval_list)
        else:
            row_positions = np.asarray(eval_list, dtype=int)

    row_scores = []
    for i in row_positions:
        # Exclude self-pairing (diagonal element j == i)
        candidates = np.arange(n) != i
        y_true_row = y_true_arr[i, candidates]

        # Skip ingredients with no positive ground-truth pairings
        if y_true_row.sum() <= 0:
            continue

        y_pred_row = s_pred_arr[i, candidates]
        score = ndcg_score(
            y_true_row.reshape(1, -1),
            y_pred_row.reshape(1, -1),
            k=k,
        )
        row_scores.append(score)

    return float(np.mean(row_scores)) if row_scores else 0.0
