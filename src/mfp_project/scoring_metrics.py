import numpy as np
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
