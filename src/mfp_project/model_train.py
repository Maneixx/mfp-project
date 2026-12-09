"""
Tune and evaluate the hybrid similarity model (molecules + descriptor embeddings).

What changed:
- Ground truth from ALL cuisines (run `python -m mfp_project.build_pairings` first).
- Warm split (splits.py): hyperparameters are tuned on 80% of the good pairs, and the
  final score is reported once on the 20% of pairs the tuning never saw.
- Three metrics (scoring_metrics.py): Recall@10, NDCG@10, AUC.
- The final model is compared with the baselines (model_baseline.py) on the same test pairs.
- Faster sweep: S_mol is computed once per max_df and S_desc once per top_k_terms,
  instead of once per combination.

Run:
    python -m mfp_project.model_train
Outputs in data/: sweep_results.csv, best_params.json, evaluation_results.csv
"""
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from mfp_project.model_baseline import evaluate_baselines
from mfp_project.scoring_metrics import evaluate_ranking
from mfp_project.similarity_model import combine_similarities, sim_matrix_mol
from mfp_project.splits import WarmSplit, warm_split
from mfp_project.utils import build_ing_x_ing_from_top_pairing, parse_pairings

DEFAULT_K = 10               # top k ingredients list used for scoring
DEFAULT_TOP_K_TERMS = 12     # k descriptors fed to Qwen for embedding
DEFAULT_MAX_DF = 1.0         # max_df in molecule TF-IDF (float 1.0 = 100% of docs)
DEFAULT_ALPHA = 0.5          # S_mol and S_desc weighting factor
DEFAULT_RESCALE_DESC = True  # map S_desc from [-1, 1] to [0, 1] before combining

SWEEP_TOP_K_TERMS = (8, 12, 16)
SWEEP_MAX_DF = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
SWEEP_ALPHA = tuple(float(round(a, 2)) for a in np.linspace(0.0, 1.0, 21))


def get_project_root() -> Path:
    """Resolve the repository root in both scripts and Jupyter notebooks."""
    start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
    for parent in [start, *start.parents]:
        if (parent / "pyproject.toml").exists() or (parent / "data").exists():
            return parent
    return start


BASE_DIR = get_project_root()
DEFAULT_DF_PATH = BASE_DIR / "data" / "flav_full.parquet"
DEFAULT_DESC_CACHE = BASE_DIR / "data" / "desc_similarity.npz"


def _ensure_list_col(series: pd.Series) -> pd.Series:
    """Ensure list-like columns from Parquet are Python lists (handles stringified lists too)."""
    return series.apply(
        lambda x: parse_pairings(x)
        if isinstance(x, str)
        else ([] if x is None or (isinstance(x, float) and np.isnan(x)) else list(x))
    )


def load_data(
    df_path: Path | str = DEFAULT_DF_PATH,
    desc_cache_path: Path | str = DEFAULT_DESC_CACHE,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load flav_full.parquet (with 0..N-1 row index) and the precomputed S_desc cache."""
    df_clean = pd.read_parquet(df_path).reset_index(drop=True)
    cache = np.load(desc_cache_path)
    return df_clean, cache["S_desc"], cache["has_desc"]


def load_y_true(df_path: Path | str = DEFAULT_DF_PATH) -> pd.DataFrame:
    """Load flav_full.parquet and build a row-indexed (0..N-1) ground-truth matrix."""
    df_full = (
        pd.read_parquet(df_path, columns=["entity_id", "top_pairings"])
        .reset_index(drop=True)
    )
    assert df_full["entity_id"].is_unique, "Duplicate entity_id values found in the parquet."
    df_full["top_pairings"] = _ensure_list_col(df_full["top_pairings"])
    return build_ing_x_ing_from_top_pairing(df_full, id_col="entity_id", pairings_col="top_pairings")


def load_desc_similarity(
    top_k_terms: int = DEFAULT_TOP_K_TERMS,
    df_path: Path | str = DEFAULT_DF_PATH,
    desc_cache_path: Path | str = DEFAULT_DESC_CACHE,
    use_cache: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """S_desc for a given top_k_terms: from its cache, else computed with Qwen (slow)."""
    desc_cache_path = Path(desc_cache_path)
    n = len(pd.read_parquet(df_path, columns=["entity_id"]))
    target_cache = (
        desc_cache_path
        if top_k_terms == DEFAULT_TOP_K_TERMS
        else desc_cache_path.parent / f"desc_sim_top{top_k_terms}.npz"
    )
    if use_cache and target_cache.exists():
        cached = np.load(target_cache)
        if cached["S_desc"].shape == (n, n):
            return cached["S_desc"], cached["has_desc"]

    # Imported here so the rest of the module works without sentence-transformers / torch
    from mfp_project.build_desc_embeddings import compute_and_save_desc
    return compute_and_save_desc(
        df_path=Path(df_path), out_path=target_cache,
        model_name="Qwen/Qwen3-Embedding-0.6B", top_k_terms=top_k_terms,
    )


def build_S_hybrid(
    top_k_terms: int = DEFAULT_TOP_K_TERMS,
    max_df: float = DEFAULT_MAX_DF,
    alpha: float = DEFAULT_ALPHA,
    rescale_desc: bool = DEFAULT_RESCALE_DESC,
    df_path: Path | str = DEFAULT_DF_PATH,
    desc_cache_path: Path | str = DEFAULT_DESC_CACHE,
    use_cache: bool = True,
) -> np.ndarray:
    """The hybrid similarity matrix for one set of hyperparameters."""
    df_clean = pd.read_parquet(df_path).reset_index(drop=True)
    S_desc, has_desc = load_desc_similarity(top_k_terms, df_path, desc_cache_path, use_cache)
    S_mol, has_mol, *_ = sim_matrix_mol(df_clean, max_df=max_df)
    return combine_similarities(S_mol=S_mol, S_desc=S_desc, has_mol=has_mol, has_desc=has_desc,
                                alpha=alpha, rescale_desc=rescale_desc)


def model_train(
    y_true: pd.DataFrame,
    k: int = DEFAULT_K,
    top_k_terms: int = DEFAULT_TOP_K_TERMS,
    max_df: float = DEFAULT_MAX_DF,
    alpha: float = DEFAULT_ALPHA,
    rescale_desc: bool = DEFAULT_RESCALE_DESC,
    eval_indices: pd.Index | list | np.ndarray | None = None,
    candidate_mask: np.ndarray | None = None,
    df_path: Path | str = DEFAULT_DF_PATH,
    desc_cache_path: Path | str = DEFAULT_DESC_CACHE,
    use_cache: bool = True,
    verbose: bool = False,
    return_all: bool = False,
) -> float | dict[str, float]:
    """
    End-to-end pipeline: load data -> S_mol & S_desc -> S_hybrid -> score.
    Returns NDCG@k (as before), or all three metrics with return_all=True.
    """
    S_hybrid = build_S_hybrid(top_k_terms, max_df, alpha, rescale_desc, df_path, desc_cache_path, use_cache)
    assert S_hybrid.shape == y_true.shape, f"Shape mismatch: S_hybrid {S_hybrid.shape} vs y_true {y_true.shape}."

    metrics = evaluate_ranking(S_hybrid, y_true, k=k, eval_indices=eval_indices, candidate_mask=candidate_mask)
    if verbose:
        print(f"top_k={top_k_terms} | max_df={max_df} | alpha={alpha:.2f} -> "
              + " | ".join(f"{m}={v:.4f}" for m, v in metrics.items() if m != "n_ingredients"))
    return metrics if return_all else metrics[f"ndcg@{k}"]


def sweep_hyperparameters(
    y_true: pd.DataFrame,
    eval_indices: pd.Index | list | np.ndarray | None = None,
    candidate_mask: np.ndarray | None = None,
    top_k_terms_values: tuple[int, ...] | list[int] = SWEEP_TOP_K_TERMS,
    max_df_values: tuple[float, ...] | list[float] = SWEEP_MAX_DF,
    alpha_values: tuple[float, ...] | list[float] | np.ndarray = SWEEP_ALPHA,
    k: int = DEFAULT_K,
    df_path: Path | str = DEFAULT_DF_PATH,
    desc_cache_path: Path | str = DEFAULT_DESC_CACHE,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Grid-search top_k_terms, max_df and alpha. Sorted by NDCG@k, all three metrics reported."""
    df_clean = pd.read_parquet(df_path).reset_index(drop=True)
    descs = {t: load_desc_similarity(t, df_path, desc_cache_path, use_cache) for t in top_k_terms_values}
    mols = {m: sim_matrix_mol(df_clean, max_df=m)[:2] for m in max_df_values}

    results = []
    for top_k_terms, max_df, alpha in product(top_k_terms_values, max_df_values, alpha_values):
        (S_desc, has_desc), (S_mol, has_mol) = descs[top_k_terms], mols[max_df]
        S_hybrid = combine_similarities(S_mol=S_mol, S_desc=S_desc, has_mol=has_mol,
                                        has_desc=has_desc, alpha=float(alpha))
        metrics = evaluate_ranking(S_hybrid, y_true, k=k, eval_indices=eval_indices,
                                   candidate_mask=candidate_mask)
        metrics.pop("n_ingredients")
        results.append({"top_k_terms": int(top_k_terms), "max_df": round(float(max_df), 3),
                        "alpha": round(float(alpha), 3), **metrics})

    # Ties (e.g. alpha=1.0 ignores descriptors, so every top_k_terms scores the same)
    # go to the default top_k_terms, whose descriptor cache always exists
    df = pd.DataFrame(results)
    df["_default_top_k"] = df["top_k_terms"] == DEFAULT_TOP_K_TERMS
    return (df.sort_values(by=[f"ndcg@{k}", "_default_top_k"], ascending=False, kind="stable")
              .drop(columns="_default_top_k")
              .reset_index(drop=True))


def evaluate_on_test(
    split: WarmSplit,
    best: dict,
    df_full: pd.DataFrame,
    k: int = DEFAULT_K,
    df_path: Path | str = DEFAULT_DF_PATH,
) -> pd.DataFrame:
    """Hybrid model with the best parameters vs baselines, on the held-out test pairs."""
    S_hybrid = build_S_hybrid(best["top_k_terms"], best["max_df"], best["alpha"], df_path=df_path)
    hybrid = evaluate_ranking(S_hybrid, split.y_test, k=k, eval_indices=split.test_rows,
                              candidate_mask=split.test_candidates)
    rows = [{"model": "Hybrid model (tuned on train pairs)", **hybrid}]
    rows += evaluate_baselines(split, df_full, k=k)
    return pd.DataFrame(rows).sort_values(f"ndcg@{k}", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    out_dir = Path(DEFAULT_DF_PATH).parent
    k = DEFAULT_K
    metric_col = f"ndcg@{k}"

    # 1. Ground truth (from ALL cuisines, see build_pairings.py) and warm split of the pairs
    y_true = load_y_true(DEFAULT_DF_PATH)
    split = warm_split(y_true)
    print(split.summary())

    # 2. Tune the hyperparameters on the TRAIN pairs only
    results_df = sweep_hyperparameters(
        y_true=split.y_train,
        eval_indices=split.train_rows,
        candidate_mask=split.train_candidates,
    )
    results_df.to_csv(out_dir / "sweep_results.csv", index=False)
    print("\nTop 10 combinations on train pairs:")
    print(results_df.head(10).to_string(index=False))
    for param in ["top_k_terms", "max_df", "alpha"]:
        print(f"\nTrend by {param} (mean / max {metric_col} on train):")
        print(results_df.groupby(param)[metric_col].agg(["mean", "max"]).to_string())

    # 3. Evaluate the winning parameters ONCE on the test pairs, next to the baselines
    best = results_df.iloc[0].to_dict()
    best = {"top_k_terms": int(best["top_k_terms"]), "max_df": float(best["max_df"]),
            "alpha": float(best["alpha"]), **{f"train_{m}": float(best[m]) for m in
                                               [f"recall@{k}", metric_col, "auc"]}}
    df_full = pd.read_parquet(DEFAULT_DF_PATH).reset_index(drop=True)
    evaluation = evaluate_on_test(split, best, df_full, k=k)
    evaluation.to_csv(out_dir / "evaluation_results.csv", index=False)
    print("\nBest configuration on train:", best)
    print("\nScores on the held-out TEST pairs:")
    print(evaluation.round(4).to_string(index=False))

    # 4. Save best parameters (+ test scores) for the API / Streamlit
    hybrid_test = evaluation[evaluation["model"].str.startswith("Hybrid")].iloc[0]
    best.update({f"test_{m}": float(hybrid_test[m]) for m in [f"recall@{k}", metric_col, "auc"]})
    (out_dir / "best_params.json").write_text(json.dumps(best, indent=2))
    print(f"\nSaved sweep_results.csv, evaluation_results.csv and best_params.json in {out_dir}")
