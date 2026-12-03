"""
This py contains a function that can be run to optimize the model.
"""

import numpy as np
import pandas as pd

from mfp_project.scoring_metrics import evaluate_ndcg_at_k
from mfp_project.model_baseline import build_eval_random_baseline, build_eval_frequent_baseline
from mfp_project.utils import build_ing_x_ing_from_top_pairing, parse_pairings

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DF_PATH = BASE_DIR / "data" / "flav.parquet"
DEFAULT_DESC_CACHE = BASE_DIR / "data" / "desc_similarity.npz"

mfp_ingredients_df = pd.read_csv(
    '../raw_data/dummy_merged.csv',
    converters={
        "top_pairings_dummy": parse_pairings,
        "flavor_profile": parse_pairings,
        "pubchem_id" : parse_pairings
        }
)

#Build the ingredients x ingredients matrix from 'top_pairing' column im master dataframe
y_true = build_ing_x_ing_from_top_pairing(
    mfp_ingredients_df: pd.DataFrame,
    id_col: str = "entity_id",
    pairings_col: str = "top_pairings",
)

#Set train and test indices before training, evaluate on test with evaluate_ndcg_at_k
train_idx, test_idx = train_test_split(y_true.index, test_size=0.2, random_state=42)

def model_train(
    mfp_ingredients_df: pd.DataFrame,
    y_true: pd.DataFrame,
    eval_indices: pd.Index | list | np.ndarray | None = None, # test_indices
    k, # top k ingredients list used for scoring
    top_k_terms, # k descriptors fed to Qwen for embedding
    max_df, #max_df in molecule Tf-idf
    alpha,#Smol and Sdesc addition factor
) -> float:

    """
    This function train the models with differents parameters
    and output a model score
    """
