import json
from pathlib import Path

import numpy as np
import pandas as pd

from mfp_project.similarity_model import load_data

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_DF_PATH = DATA_DIR / "flav_whole_fr.parquet"
DEFAULT_DESC_CACHE = DATA_DIR / "desc_similarity_whole_fr.npz"
# RAW_JSON_PATH = BASE_DIR / "raw_data" / "flavourDB2.json"

# MOL_ID_TO_NAME_PATH = DATA_DIR / "mol_id_to_name.json"
ING_NAME_TO_ID_PATH = DATA_DIR / "ing_name_to_id_full_fr.json"


def buid_dict_name_to_ing_index(
    df_clean: pd.DataFrame, ing_col: str = "ingredient_name"
) -> dict[str, int]:
    return {name: idx for idx, name in enumerate(df_clean[ing_col])}


def build_mol_id_to_name(json_path: Path | str) -> dict[int, str]:
    """Return a {pubchem_id: common_name} mapping from FlavourDB2.json."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    # Handles both list-of-entities and dict-of-entities top-level JSON layouts
    entities = data.values() if isinstance(data, dict) else data

    mol_id_to_name: dict[int, str] = {}
    for entity in entities:
        for mol in entity.get("molecules") or []:
            pubchem_id = mol.get("pubchem_id")
            if pubchem_id is None:
                continue
            pid = int(pubchem_id)
            if pid not in mol_id_to_name:
                mol_id_to_name[pid] = (
                    mol.get("common_name") or mol.get("iupac_name") or str(pid)
                )

    return mol_id_to_name


if __name__ == "__main__":
    df_clean, S_desc, has_desc = load_data(
        df_path=DEFAULT_DF_PATH,
        desc_cache_path=DEFAULT_DESC_CACHE,
    )
    # mol_id_to_name = build_mol_id_to_name(RAW_JSON_PATH)
    ing_name_to_id = buid_dict_name_to_ing_index(df_clean)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # with open(MOL_ID_TO_NAME_PATH, "w", encoding="utf-8") as f:
    #     json.dump(mol_id_to_name, f, ensure_ascii=False, indent=2)

    with open(ING_NAME_TO_ID_PATH, "w", encoding="utf-8") as f:
        json.dump(ing_name_to_id, f, ensure_ascii=False, indent=2)

    # print(f"Saved {MOL_ID_TO_NAME_PATH} ({len(mol_id_to_name)} molecules)")
    print(f"Saved {ING_NAME_TO_ID_PATH} ({len(ing_name_to_id)} ingredients)")
