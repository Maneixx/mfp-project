import numpy as np
import pandas as pd
import ast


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


def parse_pairings(val: str) -> list[tuple[int, float]]:
    """
    This function can be used at read_csv import to get clean impmort of lists
    For examples:
    mfp_ingredients_df = pd.read_csv(
    '../raw_data/dummy_merged.csv',
    converters={
        "top_pairings": parse_pairings,
        "flavor_profile": parse_pairings,
        "pubchem_id" : parse_pairings
        }
)
    """
    if not val or not val.strip():
        return []
    return ast.literal_eval(val)
