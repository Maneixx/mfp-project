import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MOL_TFIDF_PATH = BASE_DIR / "data" / "tfidf_mol.parquet"
DEFAULT_DESC_TFIDF_PATH = BASE_DIR / "data" / "tfidf_desc.parquet"


def load_tfidf_dfs(
    mol_tfidf_path: Path | str = DEFAULT_MOL_TFIDF_PATH,
    desc_tfidf_path: Path | str = DEFAULT_DESC_TFIDF_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load precomputed molecule and descriptor TF-IDF DataFrames for radar charts."""
    tfidf_mol_df = pd.read_parquet(mol_tfidf_path)
    # Cast PubChem IDs back from str (Parquet column requirement) to int for mol_id_to_name lookup
    tfidf_mol_df.columns = tfidf_mol_df.columns.astype(int)

    tfidf_desc_df = pd.read_parquet(desc_tfidf_path)

    return tfidf_mol_df, tfidf_desc_df


def get_tfidf_mol_weights(
    tfidf_mol_df: pd.DataFrame,
    ingredients_index_1: int,
    ingredients_index_2: int,
    n_mol: int = 6,
    only_shared: bool = True,
    ing_id_to_name: dict[int, str] | None = None,
    mol_id_to_name: dict | None = None,
) -> pd.DataFrame:
    """
    This function uses the tfidf weights from sim_matrix_mol and uses them
    to get top n_mol molecules in common between two ingredients, ranked descending.
    It accepts dictionnaries of ingredients ID - Ingredient name and Pubchem ID - molecules names.
    This dict can be built with:
    ing_id_to_name = dict(enumerate(df_flavorDB["entity_alias_readable"]))
    id_to_name = dict(zip(molecules_df["pubchem_id"], molecules_df["common_name"]))
    """
    # Use .iloc so 0-based positional indices (0..537) always work
    row_ing1 = tfidf_mol_df.iloc[ingredients_index_1]
    row_ing2 = tfidf_mol_df.iloc[ingredients_index_2]

    # 1. Select candidate molecules (strictly shared, or union if fewer than 3 shared)
    shared_mask = (row_ing1 > 0) & (row_ing2 > 0)
    if only_shared and shared_mask.sum() >= 3:
        # Protect against 3 or less molecule in common which break radat plots
        candidate_cols = tfidf_mol_df.columns[shared_mask]
    else:
        candidate_cols = tfidf_mol_df.columns[(row_ing1 > 0) | (row_ing2 > 0)]

    # 2. Rank by combined TF-IDF weight across both ingredients
    combined_scores = row_ing1[candidate_cols] + row_ing2[candidate_cols]
    top_mol_ids = combined_scores.nlargest(n_mol).index

    # 3. Map PubChem IDs -> molecule names (axis labels)
    mol_labels = (
        [mol_id_to_name.get(mol_id, str(mol_id)) for mol_id in top_mol_ids]
        if mol_id_to_name
        else top_mol_ids
    )

    # 4. Map 0-based ingredient positions -> ingredient names (column / legend labels)
    name_1 = (
        ing_id_to_name.get(ingredients_index_1, str(ingredients_index_1))
        if ing_id_to_name
        else "ingredient 1"
    )
    name_2 = (
        ing_id_to_name.get(ingredients_index_2, str(ingredients_index_2))
        if ing_id_to_name
        else "ingredient 2"
    )

    return pd.DataFrame(
        {
            name_1: row_ing1[top_mol_ids].to_numpy(),
            name_2: row_ing2[top_mol_ids].to_numpy(),
        },
        index=pd.Index(mol_labels, name="pub_chem_id"),
    )

def get_tfidf_desc_weights(
    tfidf_desc_df: pd.DataFrame,
    ingredients_index_1: int,
    ingredients_index_2: int,
    n_desc: int = 6,
    only_shared: bool = True,
    ing_id_to_name: dict[int, str] | None = None,
) -> pd.DataFrame:
    """
    This function uses the TF-IDF weights from compute_and_save_desc and uses them
    to get the top n_desc sensory descriptors in common between two ingredients, ranked descending.
    It accepts a dictionary mapping 0-based ingredient positions (0..N-1) to ingredient names.
    This dict can be built with:
    ing_id_to_name = dict(enumerate(df_flavorDB["entity_alias_readable"]))
    """
    # Use .iloc so 0-based positional indices (0..537) always work
    row_ing1 = tfidf_desc_df.iloc[ingredients_index_1]
    row_ing2 = tfidf_desc_df.iloc[ingredients_index_2]

    # 1. Select candidate descriptors (strictly shared, or union if fewer than 3 shared)
    shared_mask = (row_ing1 > 0) & (row_ing2 > 0)
    if only_shared and shared_mask.sum() >= 3:
        # Protect against fewer than 3 shared descriptors, which break radar plots
        candidate_cols = tfidf_desc_df.columns[shared_mask]
    else:
        candidate_cols = tfidf_desc_df.columns[(row_ing1 > 0) | (row_ing2 > 0)]

    # 2. Rank by combined TF-IDF weight across both ingredients
    combined_scores = row_ing1[candidate_cols] + row_ing2[candidate_cols]
    top_desc = combined_scores.nlargest(n_desc).index

    # 3. Map 0-based ingredient positions -> ingredient names (column / legend labels)
    name_1 = (
        ing_id_to_name.get(ingredients_index_1, str(ingredients_index_1))
        if ing_id_to_name
        else "ingredient 1"
    )
    name_2 = (
        ing_id_to_name.get(ingredients_index_2, str(ingredients_index_2))
        if ing_id_to_name
        else "ingredient 2"
    )

    return pd.DataFrame(
        {
            name_1: row_ing1[top_desc].to_numpy(),
            name_2: row_ing2[top_desc].to_numpy(),
        },
        index=pd.Index(top_desc, name="descriptor"),
    )

"""
Example usage for radars plots:
tfidf_mol_df, tfidf_desc_df = load_tfidf_dfs()

mol_radar_df = get_tfidf_weights(
    tfidf_mol_df=tfidf_mol_df,
    ingredients_index_1=0,
    ingredients_index_2=42,
    ing_id_to_name=ing_id_to_name,
    mol_id_to_name=mol_id_to_name,
)

desc_radar_df = get_tfidf_desc_weights(
    tfidf_desc_df=tfidf_desc_df,
    ingredients_index_1=0,
    ingredients_index_2=42,
    ing_id_to_name=ing_id_to_name,
)

"""
