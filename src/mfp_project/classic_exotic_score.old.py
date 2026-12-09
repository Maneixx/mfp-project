import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"


#This function generate y_true, the ingredients x ingredients DataFrame with NPMI scores from recipes
def build_ing_x_ing_from_top_pairing(
    mfp_ingredients_df: pd.DataFrame,
    id_col: str = "entity_id",
    pairings_col: str = "top_pairings",
) -> pd.DataFrame:

    """
    Build an ingredients x ingredients matrix from the column 'top_pairings' of the
    mfp_ingredients_df with NPMI scores for each ingredients pairs.
    This df is called the anwer key matrix or y_true in subsequent functions.
    """
    n = len(mfp_ingredients_df)
    # 1. Map each entity_id (1..600) to its 0-based matrix index (0..599)
    id_to_idx = {eid: idx for idx, eid in enumerate(mfp_ingredients_df[id_col])}

    # 2. Initialize an empty (N, N) grid of zeros
    y_true = np.zeros((n, n), dtype=np.float32)

    # 3. Fill cell (i, j) with the shrunk NPMI score from top_pairings
    for i, pairs in enumerate(mfp_ingredients_df[pairings_col]):
        if pairs is None:
            continue
        for partner_id, shrunk_npmi in pairs:
            j = id_to_idx.get(partner_id)
            if j is not None and i != j:
                y_true[i, j] = max(0.0, float(shrunk_npmi))

    return pd.DataFrame(y_true)

#This function uses y_true, ingredients name and dictionnary
# to get classic (->0 or exotic ->1) score
#v2 : return -1 (not found) is score is 0.0
def find_npmi_pair(
    ingredient1: str,
    ingredient2: str,
    y_true: pd.DataFrame,
    dict_ing_name_to_id: dict[str, int],
) -> float:
    """Return the NPMI score between two ingredients, or -1.0 if unpaired/missing."""
    ing_id1 = dict_ing_name_to_id.get(ingredient1)
    ing_id2 = dict_ing_name_to_id.get(ingredient2)

    # 1. Check that both ingredients exist in the lookup dictionary
    if ing_id1 is None or ing_id2 is None:
        return -1.0

    # 2. Check that indices are valid 0-based positions within y_true bounds
    n_rows, n_cols = y_true.shape
    if not (0 <= ing_id1 < n_rows and 0 <= ing_id2 < n_cols):
        return -1.0

    # 3. Extract score and map NaN or 0.0 (unpaired entries in a zero-initialized matrix) to -1.0
    npmi_score = y_true.iloc[ing_id1, ing_id2]
    if pd.isna(npmi_score) or npmi_score == 0.0:
        return -1.0

    return float(npmi_score)
