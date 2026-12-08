from pathlib import Path
import numpy as np
import pandas as pd

from mfp_project.scoring_metrics import evaluate_ndcg_at_k
from mfp_project.utils import build_ing_x_ing_from_top_pairing, parse_pairings


def get_project_root() -> Path:
    """Resolve the repository root in both scripts and Jupyter notebooks."""
    start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
    for parent in [start, *start.parents]:
        if (parent / "pyproject.toml").exists() or (parent / "raw_data").exists():
            return parent
    return start


def build_eval_random_baseline(
    y_true_answer_key: pd.DataFrame,
    evaluate: bool = False,
    k: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a seeded uniform random baseline matrix and optionally evaluate it."""
    rng = np.random.default_rng(seed)

    n = len(y_true_answer_key)
    random_scores = rng.random((n, n), dtype=np.float32)
    np.fill_diagonal(random_scores, 0.0)

    S_baseline_random = pd.DataFrame(
        random_scores,
        index=y_true_answer_key.index,
        columns=y_true_answer_key.columns,
    )

    if evaluate:
        score = evaluate_ndcg_at_k(S_baseline_random, y_true_answer_key, k=k)
        print(f"Random Baseline NDCG@{k}: {score:.6f}")

    return S_baseline_random


def build_eval_frequent_baseline(
    y_true_answer_key: pd.DataFrame,
    mfp_ingredients_df: pd.DataFrame,
    evaluate: bool = False,
    k: int = 10,
) -> pd.DataFrame:
    """Create a popularity baseline matrix based on recipe_count and optionally evaluate it."""
    assert len(mfp_ingredients_df) == len(y_true_answer_key), "Row count mismatch."
    assert list(mfp_ingredients_df.index) == list(y_true_answer_key.index), (
        "Row index mismatch between mfp_ingredients_df and y_true_answer_key."
    )

    counts = (
        pd.to_numeric(mfp_ingredients_df["recipe_count"], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )

    n = len(y_true_answer_key)
    frequent_scores = np.tile(counts, (n, 1))
    np.fill_diagonal(frequent_scores, 0.0)

    S_baseline_frequent = pd.DataFrame(
        frequent_scores,
        index=y_true_answer_key.index,
        columns=y_true_answer_key.columns,
    )

    if evaluate:
        score = evaluate_ndcg_at_k(S_baseline_frequent, y_true_answer_key, k=k)
        print(f"Frequent Baseline NDCG@{k}: {score:.6f}")

    return S_baseline_frequent


if __name__ == "__main__":
    k = 10
    seed = 42
    root_dir = get_project_root()
    clean_dir = root_dir / "clean_data"
    out_dir = root_dir / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load mfp_ingredients.csv with a clean 0..N-1 index
    mfp_ingredients_df = pd.read_csv(
        clean_dir / "mfp_ingredients.csv",
        converters={
            "top_pairings": parse_pairings,
            "flavor_profile": parse_pairings,
            "pubchem_id": parse_pairings,
        },
    ).reset_index(drop=True)

    # 2. Build 0..N-1 ground-truth matrix directly (already aligned to row order)
    y_true_df = build_ing_x_ing_from_top_pairing(
        mfp_ingredients_df,
        id_col="entity_id",
        pairings_col="top_pairings",
    )

    # 3. Run and evaluate both baselines
    S_random = build_eval_random_baseline(y_true_df, evaluate=True, k=k, seed=seed)
    random_score = float(evaluate_ndcg_at_k(S_random, y_true_df, k=k))

    S_frequent = build_eval_frequent_baseline(
        y_true_df, mfp_ingredients_df, evaluate=True, k=k
    )
    frequent_score = float(evaluate_ndcg_at_k(S_frequent, y_true_df, k=k))

    # 4. Export baseline results and parameters to CSV
    baseline_results_df = pd.DataFrame(
        [
            {
                "baseline_name": "random_uniform",
                "k": k,
                "seed": seed,
                "scoring_feature": "uniform_random_[0,1)",
                "n_ingredients": len(y_true_df),
                f"ndcg@{k}": random_score,
            },
            {
                "baseline_name": "frequent_popularity",
                "k": k,
                "seed": None,
                "scoring_feature": "recipe_count",
                "n_ingredients": len(y_true_df),
                f"ndcg@{k}": frequent_score,
            },
        ]
    )

    out_path = out_dir / "baseline_results.csv"
    baseline_results_df.to_csv(out_path, index=False)
    print(f"\nSaved baseline results to {out_path}:")
    print(baseline_results_df.to_string(index=False))
