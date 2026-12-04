from pathlib import Path
import ast
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DEFAULT_DF_PATH = DATA_DIR / "flav.parquet"
DEFAULT_DESC_CACHE = DATA_DIR / "desc_similarity.npz"


def load_data(
    df_path: Path = DEFAULT_DF_PATH,
    desc_cache_path: Path = DEFAULT_DESC_CACHE,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Charge le DataFrame et la matrice S_desc pré-calculée."""
    df_clean = pd.read_parquet(df_path)
    cache = np.load(desc_cache_path)
    return df_clean, cache["S_desc"], cache["has_desc"]



def sim_matrix_mol(
    df_clean: pd.DataFrame,
    max_df: float | int = 1.0,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Recalcule uniquement la similarité moléculaire (dépend de max_df)."""
    molecule_lists = [
        ast.literal_eval(mols) if isinstance(mols, str) else (list(mols) if mols is not None else [])
        for mols in df_clean["pubchem_id"]
    ]

    tfidf = TfidfVectorizer(
        analyzer=lambda x: x,
        max_df=max_df,
        sublinear_tf=True,
        norm="l2",
    )
    M = tfidf.fit_transform(molecule_lists)
    has_mol = np.asarray(M.getnnz(axis=1) > 0, dtype=bool)

    tfidf_mol_df = pd.DataFrame(
        M.toarray(),
        columns=tfidf.get_feature_names_out(),
        index=df_clean.index,
    )

    S_mol = cosine_similarity(M).astype(np.float32)

    return S_mol, has_mol, tfidf_mol_df


def combine_similarities(
    S_mol: np.ndarray,
    S_desc: np.ndarray,
    has_mol: np.ndarray,
    has_desc: np.ndarray,
    alpha: float = 0.5,
    rescale_desc: bool = True,
) -> np.ndarray:
    """Combine S_mol et S_desc (dépend de alpha)."""
    S_desc_aligned = (S_desc + 1.0) / 2.0 if rescale_desc else S_desc.copy()

    valid_mol = np.outer(has_mol, has_mol)
    valid_desc = np.outer(has_desc, has_desc)

    w_mol = np.where(valid_mol, alpha, 0.0)
    w_desc = np.where(valid_desc, 1.0 - alpha, 0.0)
    w_total = w_mol + w_desc

    S_hybrid = np.divide(
        w_mol * S_mol + w_desc * S_desc_aligned,
        w_total,
        out=np.zeros_like(S_mol, dtype=np.float32),
        where=w_total > 0,
    )
    np.fill_diagonal(S_hybrid, -1.0)
    return S_hybrid


#Old versions of functions

#Version 1 - original

# def sim_matrix_mol(
#     df_clean: pd.DataFrame,
#     max_df: float | int = 1.0,
# ) -> tuple[np.ndarray, np.ndarray]:
#     """Recalcule uniquement la similarité moléculaire (dépend de max_df)."""
#     molecule_lists = [
#         list(mols) if mols is not None else []
#         for mols in df_clean["pubchem_id"]
#     ]
#     has_mol = np.array([len(m) > 0 for m in molecule_lists], dtype=bool)

#     tfidf = TfidfVectorizer(
#         analyzer=lambda x: x,
#         max_df=max_df,
#         sublinear_tf=True,
#         norm="l2",
#     )
#     M = tfidf.fit_transform(molecule_lists)
#     S_mol = cosine_similarity(M).astype(np.float32)

#     return S_mol, has_mol



#Version 2 - with parsing

# def sim_matrix_mol(
#     df_clean: pd.DataFrame,
#     max_df: float | int = 1.0,
# ) -> tuple[np.ndarray, np.ndarray]:
#     """Recalcule uniquement la similarité moléculaire (dépend de max_df)."""
#     molecule_lists = [
#         ast.literal_eval(mols) if isinstance(mols, str) else (list(mols) if mols is not None else [])
#         for mols in df_clean["pubchem_id"]
#     ]
#     has_mol = np.array([len(m) > 0 for m in molecule_lists], dtype=bool)

#     tfidf = TfidfVectorizer(
#         analyzer=lambda x: x,
#         max_df=max_df,
#         sublinear_tf=True,
#         norm="l2",
#     )
#     M = tfidf.fit_transform(molecule_lists)
#     S_mol = cosine_similarity(M).astype(np.float32)

#     return S_mol, has_mol
