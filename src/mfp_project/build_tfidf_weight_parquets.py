import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DF_PATH = BASE_DIR / "data" / "flav_whole_fr.parquet"
DEFAULT_DESC_CACHE = BASE_DIR / "data" / "desc_similarity_whole_fr.npz"
DEFAULT_MOL_TFIDF_PATH = BASE_DIR / "data" / "tfidf_mol_whole.parquet"
DEFAULT_DESC_TFIDF_PATH = BASE_DIR / "data" / "tfidf_desc_whole_fr.parquet"


def _parse_tokens(val) -> list:
    """Safely convert stringified lists, arrays, or None into a Python list."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    if isinstance(val, str):
        val = val.strip()
        return ast.literal_eval(val) if val and val != "[]" else []
    return list(val)


def compute_and_save_tfidf(
    df_path: Path = DEFAULT_DF_PATH,
    mol_out_path: Path = DEFAULT_MOL_TFIDF_PATH,
    desc_out_path: Path = DEFAULT_DESC_TFIDF_PATH,
    max_df: float | int = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute full TF-IDF weight DataFrames for molecules (pubchem_id) and sensory
    descriptors (flavor_profile), save both to Parquet, and return them.
    """
    df_clean = pd.read_parquet(df_path)

    # 1. Molecules TF-IDF (uses the same parameters as sim_matrix_mol)
    molecule_lists = [_parse_tokens(mols) for mols in df_clean["pubchem_id"]]
    tfidf_mol = TfidfVectorizer(
        analyzer=lambda x: x,
        max_df=max_df,
        sublinear_tf=True,
        norm="l2",
    )
    W_mol = tfidf_mol.fit_transform(molecule_lists).astype(np.float32)
    # Cast PubChem IDs to str because Parquet requires string column names
    mol_cols = tfidf_mol.get_feature_names_out().astype(str)
    tfidf_mol_df = pd.DataFrame(W_mol.toarray(), columns=mol_cols, index=df_clean.index)

    # 2. Descriptors TF-IDF (uses the same parameters as compute_and_save_desc)
    descriptor_lists = [_parse_tokens(desc) for desc in df_clean["flavor_profile"]]
    tfidf_desc = TfidfVectorizer(
        analyzer=lambda x: x,
        sublinear_tf=True,
    )
    W_desc = tfidf_desc.fit_transform(descriptor_lists).astype(np.float32)
    desc_cols = tfidf_desc.get_feature_names_out().astype(str)
    tfidf_desc_df = pd.DataFrame(W_desc.toarray(), columns=desc_cols, index=df_clean.index)

    # 3. Save both DataFrames to Parquet
    mol_out_path = Path(mol_out_path)
    desc_out_path = Path(desc_out_path)
    mol_out_path.parent.mkdir(parents=True, exist_ok=True)
    desc_out_path.parent.mkdir(parents=True, exist_ok=True)

    # tfidf_mol_df.to_parquet(mol_out_path)
    tfidf_desc_df.to_parquet(desc_out_path)

    return tfidf_mol_df, tfidf_desc_df

if __name__ == "__main__":
    tfidf_mol_df, tfidf_desc_df = compute_and_save_tfidf(max_df=0.3)
    # print(f"Saved {DEFAULT_MOL_TFIDF_PATH} with shape {tfidf_mol_df.shape} (max_df=0.3)")
    print(f"Saved {DEFAULT_DESC_TFIDF_PATH} with shape {tfidf_desc_df.shape}")
