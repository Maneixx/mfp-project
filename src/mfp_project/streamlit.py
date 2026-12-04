import numpy as np
import pandas as pd

def get_category(mfp_ingredients_df: pd.DataFrame):
    categories_list = sorted(mfp_ingredients_df["category"].unique())
    return categories_list

def get_ingredients(mfp_ingredients_df: pd.DataFrame, category_selected: str):
    mask = mfp_ingredients_df["category"] == category_selected
    ingredients_list = sorted(mfp_ingredients_df[mask]["ingredient_name"].unique())
    return ingredients_list


def get_tfidf_weights(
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
