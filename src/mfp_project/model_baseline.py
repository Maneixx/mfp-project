from mfp_project.scoring_metrics import evaluate_ndcg_at_k
import pandas as pd
import numpy as np

def build_eval_random_baseline(
    y_true_answer_key: pd.DataFrame,
    evalutate = False) -> float:
    """
    This function create a baseline and evaluate it against the y_true_answer_key matrix,
    which contains pairing scores from recipes.
    It returns the baseline matrix.
    """

    # 1. Create a seeded random number generator
    rng = np.random.default_rng(42)

    # 2. Fill an (N, N) matrix with uniform random floats between 0 and 1
    n = len(y_true_answer_key)
    random_scores = rng.random((n, n), dtype=np.float32)

    # 3. Set diagonal (self-pairings) to 0.0
    np.fill_diagonal(random_scores, 0.0)

    # 4. Wrap in a DataFrame with the exact same labels as Y_true
    S_baseline_random = pd.DataFrame(
        random_scores,
        index=y_true_answer_key.index,
        columns=y_true_answer_key.columns,
    )

    # 5. Evaluate if needed
    if evalutate:
        print(evaluate_ndcg_at_k(S_baseline_random, y_true_answer_key, k=10))

    return S_baseline_random




def build_eval_frequent_baseline(
    y_true_answer_key: pd.DataFrame,
    df_ingredients_merged: pd.DataFrame,
    evaluate: bool = False,
    k: int = 10,
) -> pd.DataFrame:
    """
    This function create a popularity baseline matrix based on recipe_count and optionally
    evaluate it against the y_true_answer_key matrix.
    Returns the baseline matrix.
    """
    # 1. Extract recipe_count aligned to y_true_answer_key's columns
    if y_true_answer_key.columns.equals(pd.RangeIndex(len(df_ingredients_merged))):
        # y_true_answer_key uses 0-based row positions (0..N-1)
        counts = df_ingredients_merged["recipe_count"].to_numpy(dtype=np.float32)
    else:
        # y_true_answer_key is labeled by entity_id or ingredient_name
        id_col = "entity_id" if y_true_answer_key.columns.dtype.kind in "iu" else "ingredient_name"
        counts = (
            df_ingredients_merged.set_index(id_col)
            .loc[y_true_answer_key.columns, "recipe_count"]
            .to_numpy(dtype=np.float32)
        )

    # 2. Fill an (N, N) matrix by repeating the popularity vector across all N rows
    n = len(y_true_answer_key)
    frequent_scores = np.tile(counts, (n, 1))

    # 3. Set diagonal (self-pairings) to 0.0
    np.fill_diagonal(frequent_scores, 0.0)

    # 4. Wrap in a DataFrame with the exact same labels as y_true_answer_key
    S_baseline_frequent = pd.DataFrame(
        frequent_scores,
        index=y_true_answer_key.index,
        columns=y_true_answer_key.columns,
    )

    # 5. Evaluate if needed
    if evaluate:
        score = evaluate_ndcg_at_k(S_baseline_frequent, y_true_answer_key, k=k)
        print(f"Frequent Baseline NDCG@{k}: {score:.4f}")

    return S_baseline_frequent
