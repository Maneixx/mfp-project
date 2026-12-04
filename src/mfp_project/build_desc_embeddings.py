from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DF_PATH = BASE_DIR / "data" / "flav.parquet"
DEFAULT_DESC_CACHE = BASE_DIR / "data" / "desc_similarity.npz"


def compute_and_save_desc(
    df_path: Path = DEFAULT_DF_PATH,
    out_path: Path = DEFAULT_DESC_CACHE,
    model_name: str = "Qwen/Qwen3-Embedding-0.6B",
    top_k_terms: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    df_clean = pd.read_parquet(df_path)
    profiles = [
        list(desc) if desc is not None else []
        for desc in df_clean["flavor_profile"]
    ]

    tfidf = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True)
    W = tfidf.fit_transform(profiles)
    terms = np.array(tfidf.get_feature_names_out())

    top_strings, has_desc_list = [], []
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
    D_raw = qwen.encode([instruction + s for s in top_strings], normalize_embeddings=True)

    D = np.zeros_like(D_raw, dtype=np.float32)
    if np.any(has_desc):
        D_centered = D_raw[has_desc] - D_raw[has_desc].mean(axis=0, keepdims=True)
        D[has_desc] = normalize(D_centered, norm="l2")

    S_desc = D @ D.T
    np.savez_compressed(out_path, S_desc=S_desc, has_desc=has_desc)

    return S_desc, has_desc

if __name__ == "__main__":
    compute_and_save_desc()
