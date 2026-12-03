"""
fonctions :
- Charge le DataFrame df_clean depuis le fichier Parquet.
- Calcule la matrice de similarité moléculaire et le masque des ingrédients renseignés.
- Calcule la matrice de similarité sémantique des descripteurs et le masque des lignes valides.
- Combine S_mol et S_desc avec pondération adaptative selon les données disponibles.
    alpha : poids accordé à la similarité moléculaire (1 - alpha pour les descripteurs).
    rescale_desc : ramène S_desc de [-1, 1] vers [0, 1] pour aligner son échelle sur S_mol
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DEFAULT_DF_PATH = Path(__file__).resolve().parent.parent / "data" / "df_mol_descr.parquet"


def load_df_clean(filepath: str | Path = DEFAULT_DF_PATH) -> pd.DataFrame:
    """Charge le DataFrame df_clean depuis le fichier Parquet."""
    return pd.read_parquet(filepath)


def sim_matrix_mol(
    df_clean: pd.DataFrame,
    max_df: float | int = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcule la matrice de similarité moléculaire et le masque des ingrédients renseignés."""
    molecule_lists = [
        list(mols) if mols is not None else []
        for mols in df_clean["pubchem_id"]
    ]
    has_mol = np.array([len(m) > 0 for m in molecule_lists], dtype=bool)

    tfidf = TfidfVectorizer(
        analyzer=lambda x: x,
        max_df=max_df,
        sublinear_tf=True,
        norm="l2",
    )
    M = tfidf.fit_transform(molecule_lists)
    S_mol = cosine_similarity(M).astype(np.float32)

    return S_mol, has_mol


def sim_matrix_desc(
    df_clean: pd.DataFrame,
    model_name: str = "Qwen/Qwen3-Embedding-0.6B",
    top_k_terms: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcule la matrice de similarité sémantique des descripteurs et le masque des lignes valides."""
    profiles = [
        list(desc) if desc is not None else []
        for desc in df_clean["flavor_profile"]
    ]

    tfidf = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True)
    W = tfidf.fit_transform(profiles)
    terms = np.array(tfidf.get_feature_names_out())

    top_strings = []
    has_desc_list = []
    for row in W:
        if row.nnz == 0:
            top_strings.append("")
            has_desc_list.append(False)
        else:
            top_idx = row.indices[np.argsort(row.data)[::-1][:top_k_terms]]
            top_strings.append(", ".join(terms[top_idx]))
            has_desc_list.append(True)

    has_desc = np.array(has_desc_list, dtype=bool)

    qwen = SentenceTransformer(model_name)
    instruction = "Instruct: Represent this food aroma profile for culinary pairing\nQuery: "
    prompts = [instruction + s for s in top_strings]
    D_raw = qwen.encode(prompts, normalize_embeddings=True)

    D = np.zeros_like(D_raw, dtype=np.float32)
    if np.any(has_desc):
        D_centered = D_raw[has_desc] - D_raw[has_desc].mean(axis=0, keepdims=True)
        D[has_desc] = normalize(D_centered, norm="l2")

    S_desc = D @ D.T
    return S_desc, has_desc


def combine_similarities(
    S_mol: np.ndarray,
    S_desc: np.ndarray,
    has_mol: np.ndarray,
    has_desc: np.ndarray,
    alpha: float = 0.5,
    rescale_desc: bool = True,
) -> np.ndarray:
    """
    Combine S_mol et S_desc avec pondération adaptative selon les données disponibles.

    alpha : poids accordé à la similarité moléculaire (1 - alpha pour les descripteurs).
    rescale_desc : ramène S_desc de [-1, 1] vers [0, 1] pour aligner son échelle sur S_mol.
    """
    if S_mol.shape != S_desc.shape:
        raise ValueError(f"Dimensions incompatibles : {S_mol.shape} vs {S_desc.shape}")

    S_desc_aligned = (S_desc + 1.0) / 2.0 if rescale_desc else S_desc.copy()

    # Masques 2D (N, N) : une paire (i, j) est comparable sur une modalité
    # uniquement si les DEUX ingrédients possèdent cette modalité
    valid_mol = np.outer(has_mol, has_mol)
    valid_desc = np.outer(has_desc, has_desc)

    # Poids dynamiques par paire (i, j)
    w_mol = np.where(valid_mol, alpha, 0.0)
    w_desc = np.where(valid_desc, 1.0 - alpha, 0.0)
    w_total = w_mol + w_desc

    # Moyenne pondérée sécurisée (0.0 si aucune des deux modalités n'est dispo)
    S_hybrid = np.divide(
        w_mol * S_mol + w_desc * S_desc_aligned,
        w_total,
        out=np.zeros_like(S_mol, dtype=np.float32),
        where=w_total > 0,
    )

    # Exclusion de l'ingrédient lui-même en toute fin de pipeline
    np.fill_diagonal(S_hybrid, -1.0)

    return S_hybrid
