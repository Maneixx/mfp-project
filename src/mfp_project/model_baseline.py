"""
Baselines: simple rankings any model must beat for its score to mean something.

    Random                    : random order (the floor).
    Popularity                : always suggest the ingredients used in the most recipes.
    Same category + popularity: most used ingredients of the same category group first.

`recipe_count` comes from the parquet, filled by build_pairings.py (all cuisines).

Run:
    python -m mfp_project.model_baseline      -> data/baseline_results.csv (warm test pairs)
"""
import numpy as np
import pandas as pd

from mfp_project.scoring_metrics import evaluate_ranking
from mfp_project.splits import WarmSplit


def build_eval_random_baseline(
    y_true_answer_key: pd.DataFrame,
    evaluate: bool = False,
    k: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Seeded uniform random scores; optionally print the three metrics on y_true."""
    rng = np.random.default_rng(seed)
    n = len(y_true_answer_key)
    S = pd.DataFrame(rng.random((n, n), dtype=np.float32),
                     index=y_true_answer_key.index, columns=y_true_answer_key.columns)
    if evaluate:
        print("Random baseline:", evaluate_ranking(S, y_true_answer_key, k=k))
    return S


def build_eval_frequent_baseline(
    y_true_answer_key: pd.DataFrame,
    mfp_ingredients_df: pd.DataFrame,
    evaluate: bool = False,
    k: int = 10,
) -> pd.DataFrame:
    """Popularity: every row ranks ingredients by recipe_count; optionally print the metrics."""
    assert len(mfp_ingredients_df) == len(y_true_answer_key), "Row count mismatch."
    counts = (pd.to_numeric(mfp_ingredients_df["recipe_count"], errors="coerce")
              .fillna(0.0).to_numpy(dtype=np.float32))
    S = pd.DataFrame(np.tile(counts, (len(counts), 1)),
                     index=y_true_answer_key.index, columns=y_true_answer_key.columns)
    if evaluate:
        print("Popularity baseline:", evaluate_ranking(S, y_true_answer_key, k=k))
    return S


def build_same_category_baseline(
    y_true_answer_key: pd.DataFrame,
    mfp_ingredients_df: pd.DataFrame,
    category_col: str = "category",
) -> pd.DataFrame:
    """Same category group first ("fruit - baie" -> "fruit"), then by popularity."""
    group = mfp_ingredients_df[category_col].astype(str).str.split("-").str[0].str.strip().to_numpy()
    same = (group[:, None] == group[None, :]).astype(np.float32)
    counts = (pd.to_numeric(mfp_ingredients_df["recipe_count"], errors="coerce")
              .fillna(0.0).to_numpy(dtype=np.float32))
    # popularity rank in [0, 1) so that "same group" always comes first
    pop = (counts.argsort().argsort() / len(counts)).astype(np.float32)
    S = same + pop[None, :]
    return pd.DataFrame(S, index=y_true_answer_key.index, columns=y_true_answer_key.columns)


def evaluate_baselines(split: WarmSplit, mfp_ingredients_df: pd.DataFrame, k: int = 10) -> list[dict]:
    """All baselines on the warm split's test pairs (same rows and candidates as the model)."""
    y = split.y_test
    baselines = {
        "Random": build_eval_random_baseline(y, k=k),
        "Popularity": build_eval_frequent_baseline(y, mfp_ingredients_df, k=k),
        "Same category + popularity": build_same_category_baseline(y, mfp_ingredients_df),
    }
    return [
        {"model": name, **evaluate_ranking(S, y, k=k, eval_indices=split.test_rows,
                                           candidate_mask=split.test_candidates)}
        for name, S in baselines.items()
    ]


if __name__ == "__main__":
    from mfp_project.model_train import DEFAULT_DF_PATH, load_y_true
    from mfp_project.splits import warm_split

    df = pd.read_parquet(DEFAULT_DF_PATH).reset_index(drop=True)
    split = warm_split(load_y_true(DEFAULT_DF_PATH))
    results = pd.DataFrame(evaluate_baselines(split, df))
    out_path = DEFAULT_DF_PATH.parent / "baseline_results.csv"
    results.to_csv(out_path, index=False)
    print(split.summary())
    print(results.round(4).to_string(index=False))
    print(f"Saved {out_path}")
