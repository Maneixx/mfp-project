import numpy as np
import pandas as pd
from pathlib import Path
from mfp_api.similarity_model import load_data

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DEFAULT_DF_PATH = DATA_DIR / "flav.parquet"
DEFAULT_DESC_CACHE = DATA_DIR / "desc_similarity.npz"

df_clean, S_desc, has_desc = load_data()
