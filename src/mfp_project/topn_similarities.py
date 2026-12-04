"""
This py loads the database and precomputed description similarities via similarity_model
and returns a df: for each ingredient, it provides the list of n ingredients with the highest similarities.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from mfp_project.similarity_model import (
    DEFAULT_DF_PATH,
    DEFAULT_DESC_CACHE,
    load_data,
    sim_matrix_mol,
    combine_similarities,
)


def build_top_n_df(
    df_clean: pd.DataFrame,
    sim_matrix: np.ndarray,
    top_n: int = 10,
    label_col: str | None = None,
) -> pd.DataFrame:
    """Construit le DataFrame des top_n ingrédients les plus similaires à partir d'une matrice de similarité."""
    n_items = len(df_clean)
    if not 1 <= top_n < n_items:
        raise ValueError(f"top_n doit être compris entre 1 et {n_items - 1} (reçu : {top_n}).")

    if sim_matrix.shape != (n_items, n_items):
        raise ValueError(
            f"La taille de sim_matrix {sim_matrix.shape} ne correspond pas à df_clean ({n_items} lignes)."
        )

    # Détection automatique de la colonne contenant le nom des ingrédients
    candidates = [label_col] if label_col else ["entity_alias_readable", "ingredient", "name", "entity_alias","ingredient_name"]
    found_col = next((col for col in candidates if col in df_clean.columns), None)

    if found_col is not None:
        ingredients = df_clean[found_col].to_numpy()
    elif not isinstance(df_clean.index, pd.RangeIndex):
        ingredients = df_clean.index.to_numpy()
    else:
        raise KeyError(
            f"Colonne d'ingrédients introuvable. Colonnes disponibles dans flav.parquet : {list(df_clean.columns)}"
        )

    sim = sim_matrix.copy()
    np.fill_diagonal(sim, -1.0)

    top_n_idx = np.argsort(-sim, axis=1)[:, :top_n]

    df_top_n = pd.DataFrame(
        ingredients[top_n_idx],
        index=ingredients,
        columns=[f"top_{i + 1}" for i in range(top_n)],
    )
    df_top_n.index.name = "ingredient"
    return df_top_n


def get_top_n_from_model(
    df_path: str | Path = DEFAULT_DF_PATH,
    desc_cache_path: str | Path = DEFAULT_DESC_CACHE,
    top_n: int = 10,
    max_df: float | int = 1.0,
    alpha: float = 0.5,
    rescale_desc: bool = True,
) -> pd.DataFrame:
    """Pipeline complet : charge les données, calcule la matrice hybride et retourne le DataFrame top_n."""
    df_clean, S_desc, has_desc = load_data(Path(df_path), Path(desc_cache_path))
    S_mol, has_mol = sim_matrix_mol(df_clean, max_df=max_df)

    S_hybrid = combine_similarities(
        S_mol=S_mol,
        S_desc=S_desc,
        has_mol=has_mol,
        has_desc=has_desc,
        alpha=alpha,
        rescale_desc=rescale_desc,
    )

    return build_top_n_df(df_clean=df_clean, sim_matrix=S_hybrid, top_n=top_n)


if __name__ == "__main__":
    df_top_10 = get_top_n_from_model(top_n=10, alpha=0.5)
    print(df_top_10.head())
