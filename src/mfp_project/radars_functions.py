import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"

DEFAULT_MOL_TFIDF_PATH = DATA_DIR / "tfidf_mol.parquet"
DEFAULT_DESC_TFIDF_PATH = DATA_DIR / "tfidf_desc.parquet"
DEFAULT_MOL_ID_TO_NAME_PATH = DATA_DIR / "mol_id_to_name.json"
DEFAULT_ING_NAME_TO_ID_PATH = DATA_DIR / "ing_name_to_id.json"


def load_ing_name_to_id(
    path: Path | str = DEFAULT_ING_NAME_TO_ID_PATH,
) -> dict[str, int]:
    """Load {ingredient_name: 0-based index} mapping from data/ing_name_to_id.json."""
    with open(path, encoding="utf-8") as f:
        return {str(k): int(v) for k, v in json.load(f).items()}


def load_mol_id_to_name(
    path: Path | str = DEFAULT_MOL_ID_TO_NAME_PATH,
) -> dict[int, str]:
    """Load {pubchem_id: molecule_name} mapping from data/mol_id_to_name.json."""
    with open(path, encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}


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


#Version 2 : change lookup by ingredient name rather than index
def get_tfidf_mol_weights(
    tfidf_mol_df: pd.DataFrame,
    ingredient_1: str,
    ingredient_2: str,
    ing_name_to_id: dict[str, int],
    n_mol: int = 6,
    only_shared: bool = True,
    mol_id_to_name: dict | None = None,
) -> pd.DataFrame:
    """
    Look up two ingredients by name using ing_name_to_id, extract their molecule
    TF-IDF weights from tfidf_mol_df, and return the top n_mol molecules ranked
    descending with the ingredient names as column labels.

    Build ing_name_to_id with:
        ing_name_to_id = {name: idx for idx, name in enumerate(df_flavorDB["entity_alias_readable"])}
    Build mol_id_to_name with:
        mol_id_to_name = dict(zip(molecules_df["pubchem_id"], molecules_df["common_name"]))
    """
    # 1. Resolve ingredient names -> 0-based positional indices
    try:
        idx_1 = ing_name_to_id[ingredient_1]
    except KeyError as exc:
        raise KeyError(f"Ingredient '{ingredient_1}' not found in ing_name_to_id.") from exc

    try:
        idx_2 = ing_name_to_id[ingredient_2]
    except KeyError as exc:
        raise KeyError(f"Ingredient '{ingredient_2}' not found in ing_name_to_id.") from exc

    row_ing1 = tfidf_mol_df.iloc[idx_1]
    row_ing2 = tfidf_mol_df.iloc[idx_2]

    # 2. Select candidate molecules (strictly shared, or union if fewer than 3 shared)
    shared_mask = (row_ing1 > 0) & (row_ing2 > 0)
    if only_shared and shared_mask.sum() >= 3:
        # Protect against fewer than 3 shared molecules, which break radar plots
        candidate_cols = tfidf_mol_df.columns[shared_mask]
    else:
        candidate_cols = tfidf_mol_df.columns[(row_ing1 > 0) | (row_ing2 > 0)]

    # 3. Rank by combined TF-IDF weight across both ingredients
    combined_scores = row_ing1[candidate_cols] + row_ing2[candidate_cols]
    top_mol_ids = combined_scores.nlargest(n_mol).index

    # 4. Map PubChem IDs -> molecule names (axis labels)
    mol_labels = (
        [mol_id_to_name.get(mol_id, str(mol_id)) for mol_id in top_mol_ids]
        if mol_id_to_name
        else top_mol_ids
    )

    # 5. Return DataFrame using the input ingredient names directly as columns
    return pd.DataFrame(
        {
            ingredient_1: row_ing1[top_mol_ids].to_numpy(),
            ingredient_2: row_ing2[top_mol_ids].to_numpy(),
        },
        index=pd.Index(mol_labels, name="pub_chem_id"),
    )

#Version 2 : change lookup by ingredient name rather than index
def get_tfidf_desc_weights(
    tfidf_desc_df: pd.DataFrame,
    ingredient_1: str,
    ingredient_2: str,
    ing_name_to_id: dict[str, int],
    n_desc: int = 6,
    only_shared: bool = True,
) -> pd.DataFrame:
    """
    Look up two ingredients by name using ing_name_to_id, extract their sensory
    descriptor TF-IDF weights from tfidf_desc_df, and return the top n_desc
    descriptors ranked descending with the ingredient names as column labels.

    Build ing_name_to_id with:
        ing_name_to_id = {name: idx for idx, name in enumerate(df_flavorDB["entity_alias_readable"])}
    """
    # 1. Resolve ingredient names -> 0-based positional indices
    try:
        idx_1 = ing_name_to_id[ingredient_1]
    except KeyError as exc:
        raise KeyError(f"Ingredient '{ingredient_1}' not found in ing_name_to_id.") from exc

    try:
        idx_2 = ing_name_to_id[ingredient_2]
    except KeyError as exc:
        raise KeyError(f"Ingredient '{ingredient_2}' not found in ing_name_to_id.") from exc

    row_ing1 = tfidf_desc_df.iloc[idx_1]
    row_ing2 = tfidf_desc_df.iloc[idx_2]

    # 2. Select candidate descriptors (strictly shared, or union if fewer than 3 shared)
    shared_mask = (row_ing1 > 0) & (row_ing2 > 0)
    if only_shared and shared_mask.sum() >= 3:
        # Protect against fewer than 3 shared descriptors, which break radar plots
        candidate_cols = tfidf_desc_df.columns[shared_mask]
    else:
        candidate_cols = tfidf_desc_df.columns[(row_ing1 > 0) | (row_ing2 > 0)]

    # 3. Rank by combined TF-IDF weight across both ingredients
    combined_scores = row_ing1[candidate_cols] + row_ing2[candidate_cols]
    top_desc = combined_scores.nlargest(n_desc).index

    # 4. Return DataFrame using the input ingredient names directly as columns
    return pd.DataFrame(
        {
            ingredient_1: row_ing1[top_desc].to_numpy(),
            ingredient_2: row_ing2[top_desc].to_numpy(),
        },
        index=pd.Index(top_desc, name="descriptor"),
    )

"""
Example usage for radars plots:
tfidf_mol_df, tfidf_desc_df = load_tfidf_dfs()

mol_radar_df = get_tfidf_mol_weights(
    tfidf_mol_df=tfidf_mol_df,
    ingredient_1="Strawberry",
    ingredient_2="Dark Chocolate",
    ing_name_to_id=ing_name_to_id,
    mol_id_to_name=mol_id_to_name,
    n_mol=6,
)

"""
