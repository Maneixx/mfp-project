"""
This py loads a parquet database and returns a df : for each ingredient it provides the list of n ingredients with the highest molecular similarities
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_DF_PATH = Path(__file__).resolve().parent.parent / "data" / "df_mol_descr.parquet"


def load_df_clean(filepath: str | Path = DEFAULT_DF_PATH) -> pd.DataFrame:
    """Charge le DataFrame df_clean depuis le fichier Parquet."""
    return pd.read_parquet(filepath)


def build_top_n_df(
    df_clean: pd.DataFrame,
    top_n: int = 10,
    max_df: float | int = 1.0,
) -> pd.DataFrame:
    """Calcule le DataFrame des top_n ingrédients les plus similaires selon leurs molécules (pubchem_id)."""
    n_items = len(df_clean)
    if not 1 <= top_n < n_items:
        raise ValueError(f"top_n doit être compris entre 1 et {n_items - 1} (reçu : {top_n}).")

    # Convertit chaque cellule de pubchem_id en liste Python (Parquet renvoie parfois des np.ndarray)
    molecule_lists = [list(mols) for mols in df_clean["pubchem_id"]]

    tfidf = TfidfVectorizer(
        analyzer=lambda x: x,
        max_df=max_df,
        sublinear_tf=True,
        norm="l2",
    )
    M = tfidf.fit_transform(molecule_lists)

    sim_matrix = cosine_similarity(M)
    np.fill_diagonal(sim_matrix, -1)

    ingredients = df_clean["entity_alias_readable"].to_numpy()
    top_n_idx = np.argsort(-sim_matrix, axis=1)[:, :top_n]

    df_top_n = pd.DataFrame(
        ingredients[top_n_idx],
        index=ingredients,
        columns=[f"top_{i + 1}" for i in range(top_n)],
    )
    df_top_n.index.name = "ingredient"
    return df_top_n
