import numpy as np
import pandas as pd
import json
from pathlib import Path

from mfp_project.radars_functions import load_ing_name_to_id
from mfp_project.similarity_model import (
    DEFAULT_DF_PATH,
    DEFAULT_DESC_CACHE,
    load_data,
    sim_matrix_mol,
    combine_similarities,
)

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"

DEFAULT_MOL_TFIDF_PATH = DATA_DIR / "tfidf_mol.parquet"
DEFAULT_DESC_TFIDF_PATH = DATA_DIR / "tfidf_desc.parquet"
DEFAULT_MOL_ID_TO_NAME_PATH = DATA_DIR / "mol_id_to_name.json"
DEFAULT_ING_NAME_TO_ID_PATH = DATA_DIR / "ing_name_to_id.json"

#load ingredient name to id dictionnary
def load_ing_name_to_id(
    path: Path | str = DEFAULT_ING_NAME_TO_ID_PATH,
) -> dict[str, int]:
    """Load {ingredient_name: 0-based index} mapping from data/ing_name_to_id.json."""
    with open(path, encoding="utf-8") as f:
        return {str(k): int(v) for k, v in json.load(f).items()}

#Get S_hybrid (if needed)
def get_S_hybrid(
    df_path: str | Path = DEFAULT_DF_PATH,
    desc_cache_path: str | Path = DEFAULT_DESC_CACHE,
    max_df: float | int = 0.5,
    alpha: float = 1.0,
    rescale_desc: bool = True,
) -> pd.DataFrame:
    """Pipeline complet : charge les données, calcule la matrice hybride et retourne le DataFrame top_n."""
    df_clean, S_desc, has_desc = load_data(Path(df_path), Path(desc_cache_path))
    S_mol, has_mol, *_ = sim_matrix_mol(df_clean, max_df=max_df)

    S_hybrid = combine_similarities(
        S_mol=S_mol,
        S_desc=S_desc,
        has_mol=has_mol,
        has_desc=has_desc,
        alpha=alpha,
        rescale_desc=rescale_desc,
    )

    return S_hybrid

#Compute compatiblity metrics
def compute_pairing_metrics(
    ingredient1: str,
    ingredient2: str,
    S_hybrid: np.ndarray,
    dict_ing_name_to_id: dict[str, int],
    debug: bool = False,
) -> dict[str, float | str | None]:
    """
Compute hybrid similarity, global percentile rank, and compatibility tier for two ingredients.

Resolves normalized ingredient names via `dict_ing_name_to_id`, extracts their
`S_hybrid` score, and ranks it against all valid unique pairs (upper triangle)
to assign a 0-100 percentile and tier (`"Strong Molecular Bridge"`,
`"Complementary"`, `"Moderate Overlap"`, or `"Contrasting / Low Overlap"`).

Args:
    ingredient1: First ingredient name (case-insensitive).
    ingredient2: Second ingredient name (case-insensitive).
    S_hybrid: Symmetric `(N, N)` hybrid similarity matrix (`-1.0` for diagonal/missing).
    dict_ing_name_to_id: Mapping from lowercase ingredient names to matrix indices.
    debug: If True, prints warnings for missing or invalid entries.

Returns:
    dict with keys `"raw_score"` (`float | None`), `"percentile"` (`float | None`),
    and `"tier"` (`str`).
    """
    name1 = ingredient1.strip().lower()
    name2 = ingredient2.strip().lower()

    idx_1 = dict_ing_name_to_id.get(name1)
    idx_2 = dict_ing_name_to_id.get(name2)

    # 1. Check that both ingredients exist in the lookup dictionary
    missing = [
        name
        for name, idx in ((name1, idx_1), (name2, idx_2))
        if idx is None
    ]
    if missing:
        if debug:
            print(f"[DEBUG] Ingredient(s) not found in dictionary: {missing}")
        return {"raw_score": None, "percentile": None, "tier": "Unknown Ingredient"}

    # 2. Check matrix bounds
    n_rows, n_cols = S_hybrid.shape
    if not (0 <= idx_1 < n_rows and 0 <= idx_2 < n_cols):
        if debug:
            print(
                f"[DEBUG] Index out of bounds for S_hybrid {S_hybrid.shape}: "
                f"'{name1}'={idx_1}, '{name2}'={idx_2}"
            )
        return {"raw_score": None, "percentile": None, "tier": "Invalid Index"}

    # 3. Handle identical ingredients
    if idx_1 == idx_2:
        return {"raw_score": 1.0, "percentile": 100.0, "tier": "Identical Ingredient"}

    # 4. Extract raw score and guard against invalid (-1.0) entries
    raw_score = float(S_hybrid[idx_1, idx_2])
    if raw_score < 0:
        if debug:
            print(f"[DEBUG] No valid similarity score between '{name1}' and '{name2}'.")
        return {"raw_score": None, "percentile": None, "tier": "No Data"}

    # 5. Compute global percentile against upper triangle of valid pairs
    triu_vals = S_hybrid[np.triu_indices_from(S_hybrid, k=1)]
    valid_vals = triu_vals[triu_vals >= 0]
    percentile = float((valid_vals <= raw_score).mean() * 100.0)

    if percentile >= 90:
        tier = "Strong Molecular Bridge"
    elif percentile >= 70:
        tier = "Complementary"
    elif percentile >= 40:
        tier = "Moderate Overlap"
    else:
        tier = "Contrasting / Low Overlap"

    return {
        "raw_score": round(raw_score, 4),
        "percentile": round(percentile, 1),
        "tier": tier,
    }
