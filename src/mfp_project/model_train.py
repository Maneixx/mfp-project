"""
This py contains a model_train function that runs the whole model at once.
It also contains a hyperparameter sweep function that can be run to optimize the model.
"""
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from mfp_project.scoring_metrics import evaluate_ndcg_at_k
from mfp_project.utils import build_ing_x_ing_from_top_pairing, parse_pairings
from mfp_project.build_desc_embeddings import compute_and_save_desc
from mfp_project.similarity_model import combine_similarities, sim_matrix_mol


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


def load_y_true(
    df_path: Path | str = DEFAULT_DF_PATH,
) -> pd.DataFrame:
    """Load flav_full.parquet and build a row-indexed (0..N-1) ground-truth matrix."""
    df_full = (
        pd.read_parquet(df_path, columns=["entity_id", "top_pairings"])
        .reset_index(drop=True)
    )
    assert df_full["entity_id"].is_unique, (
        "Duplicate entity_id values found in flav_full.parquet."
    )
    df_full["top_pairings"] = _ensure_list_col(df_full["top_pairings"])

    # Use entity_id solely to resolve top_pairings references into an N x N matrix
    y_by_id = build_ing_x_ing_from_top_pairing(
        df_full,
        "entity_id",
        "top_pairings",
    )

    # Align rows & columns to exact flav_full.parquet row order, then index by 0..N-1
    ordered_ids = df_full["entity_id"].tolist()
    y_true = y_by_id.reindex(index=ordered_ids, columns=ordered_ids, fill_value=0)
    y_true.index = df_full.index
    y_true.columns = df_full.index
    return y_true


def model_train(
    y_true: pd.DataFrame,
    k: int = DEFAULT_K,
    top_k_terms: int = DEFAULT_TOP_K_TERMS,
    max_df: float = DEFAULT_MAX_DF,
    alpha: float = DEFAULT_ALPHA,
    rescale_desc: bool = DEFAULT_RESCALE_DESC,
    eval_indices: pd.Index | list | np.ndarray | None = None,
    df_path: Path | str = DEFAULT_DF_PATH,
    desc_cache_path: Path | str = DEFAULT_DESC_CACHE,
    use_cache: bool = True,
    verbose: bool = False,
) -> float:
    """
    End-to-end training/evaluation pipeline:
    load data -> compute S_mol & S_desc -> combine into S_hybrid -> score NDCG@k.
    """
    df_path = Path(df_path)
    desc_cache_path = Path(desc_cache_path)

    # 1. Load df_clean with clean 0..N-1 row index and S_desc
    df_clean = pd.read_parquet(df_path).reset_index(drop=True)
    expected_shape = (len(df_clean), len(df_clean))

    target_cache = (
        desc_cache_path
        if top_k_terms == DEFAULT_TOP_K_TERMS
        else desc_cache_path.parent / f"desc_sim_top{top_k_terms}.npz"
    )

    S_desc, has_desc = None, None
    if use_cache and target_cache.exists():
        cached = np.load(target_cache)
        if cached["S_desc"].shape == expected_shape:
            S_desc, has_desc = cached["S_desc"], cached["has_desc"]

    if S_desc is None:
        S_desc, has_desc = compute_and_save_desc(
            df_path=df_path,
            out_path=target_cache,
            model_name="Qwen/Qwen3-Embedding-0.6B",
            top_k_terms=top_k_terms,
        )

    # 2. Compute molecular similarity on the exact same df_clean
    S_mol, has_mol, *_ = sim_matrix_mol(df_clean, max_df=max_df)

    # 3. Combine S_mol and S_desc into S_hybrid
    S_hybrid_arr = combine_similarities(
        S_mol=S_mol,
        S_desc=S_desc,
        has_mol=has_mol,
        has_desc=has_desc,
        alpha=alpha,
        rescale_desc=rescale_desc,
    )

    # 4. Wrap into a DataFrame matching 0..N-1 row indices and evaluate NDCG@k
    assert S_hybrid_arr.shape == y_true.shape, (
        f"Shape mismatch: S_hybrid {S_hybrid_arr.shape} vs y_true {y_true.shape}."
    )
    assert list(df_clean.index) == list(y_true.index), (
        "Row index mismatch between flav_full.parquet and y_true."
    )

    S_hybrid = pd.DataFrame(S_hybrid_arr, index=y_true.index, columns=y_true.columns)
    hybrid_score = evaluate_ndcg_at_k(
        s_pred=S_hybrid,
        y_true=y_true,
        k=k,
        eval_indices=eval_indices,
    )

    if verbose:
        print(
            f"NDCG@{k} | top_k={top_k_terms} | max_df={max_df} | "
            f"alpha={alpha:.2f} -> {hybrid_score:.6f}"
        )

    return float(hybrid_score)


def sweep_hyperparameters(
    y_true: pd.DataFrame,
    eval_indices: pd.Index | list | np.ndarray | None = None,
    top_k_terms_values: tuple[int, ...] | list[int] = SWEEP_TOP_K_TERMS,
    max_df_values: tuple[float, ...] | list[float] = SWEEP_MAX_DF,
    alpha_values: tuple[float, ...] | list[float] | np.ndarray = SWEEP_ALPHA,
    k: int = DEFAULT_K,
    df_path: Path | str = DEFAULT_DF_PATH,
    desc_cache_path: Path | str = DEFAULT_DESC_CACHE,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Grid-search top_k_terms, max_df, and alpha using model_train()."""
    metric_col = f"ndcg@{k}"
    results = []

    for top_k_terms, max_df, alpha in product(
        top_k_terms_values, max_df_values, alpha_values
    ):
        score = model_train(
            y_true=y_true,
            k=k,
            top_k_terms=int(top_k_terms),
            max_df=float(max_df),
            alpha=float(alpha),
            eval_indices=eval_indices,
            df_path=df_path,
            desc_cache_path=desc_cache_path,
            use_cache=use_cache,
            verbose=False,
        )
        results.append(
            {
                "top_k_terms": int(top_k_terms),
                "max_df": round(float(max_df), 3),
                "alpha": round(float(alpha), 3),
                metric_col: score,
            }
        )

    return (
        pd.DataFrame(results)
        .sort_values(by=metric_col, ascending=False)
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    out_dir = Path(DEFAULT_DF_PATH).parent
    metric_col = f"ndcg@{DEFAULT_K}"

    # 1. Load flav_full.parquet and build row-indexed (0..N-1) ground-truth y_true matrix
    y_true = load_y_true(DEFAULT_DF_PATH)

    # 2. Split query row indices into train (80%) and held-out test (20%)
    train_idx, test_idx = train_test_split(
        y_true.index, test_size=0.2, random_state=42, shuffle=True
    )

    # 3. Run hyperparameter sweep on train_idx
    results_df = sweep_hyperparameters(
        y_true=y_true,
        eval_indices=train_idx,
    )
    results_df.to_csv(out_dir / "sweep_results2.csv", index=False)

    print("Top 10 combinations on train:")
    print(results_df.head(10).to_string(index=False))

    print("\nTrend by top_k_terms (mean / max on train):")
    print(results_df.groupby("top_k_terms")[metric_col].agg(["mean", "max"]).to_string())

    print("\nTrend by max_df (mean / max on train):")
    print(results_df.groupby("max_df")[metric_col].agg(["mean", "max"]).to_string())

    print("\nTrend by alpha (mean / max on train):")
    print(results_df.groupby("alpha")[metric_col].agg(["mean", "max"]).to_string())

    # 4. Evaluate winning parameters once on held-out test_idx
    best = results_df.iloc[0]
    print("\nBest configuration on train:", best.to_dict())
    test_score = model_train(
        y_true=y_true,
        top_k_terms=int(best["top_k_terms"]),
        max_df=float(best["max_df"]),
        alpha=float(best["alpha"]),
        eval_indices=test_idx,
        verbose=True,
    )

    # 5. Save best parameters for downstream inference / Streamlit
    best_config = {
        "top_k_terms": int(best["top_k_terms"]),
        "max_df": float(best["max_df"]),
        "alpha": float(best["alpha"]),
        f"train_{metric_col}": float(best[metric_col]),
        f"test_{metric_col}": test_score,
    }
    (out_dir / "best_params2.json").write_text(json.dumps(best_config, indent=2))
