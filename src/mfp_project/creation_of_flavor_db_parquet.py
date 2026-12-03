"""Loads the project JSON and creates a Parquet file used for
creating the hybrid similarity matrix (Similarity_matrix_Hybrid.py).
"""

import ast
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DF_PATH = BASE_DIR / "raw_data" / "flavourDB2.json"
DEFAULT_OUTPUT_PATH = BASE_DIR / "data" / "df_mol_descr.parquet"


def load_json(json_path: Path = DEFAULT_DF_PATH) -> pd.DataFrame:
    df = pd.read_json(json_path)
    return df[["entity_id", "molecules", "entity_alias_readable"]]


def extract_molecule_data(molecules_cell) -> tuple[list[str], list[int]]:
    if molecules_cell is None or (isinstance(molecules_cell, float) and np.isnan(molecules_cell)):
        return [], []

    if isinstance(molecules_cell, str):
        try:
            molecules_list = ast.literal_eval(molecules_cell)
        except (ValueError, SyntaxError):
            return [], []
    else:
        molecules_list = molecules_cell

    if not isinstance(molecules_list, list):
        return [], []

    profiles = set()
    pubchem_ids = set()

    for mol in molecules_list:
        if isinstance(mol, dict):
            # Extraction des flavor_profile
            raw_flavors = mol.get("flavor_profile", "")
            if raw_flavors and isinstance(raw_flavors, str):
                profiles.update(
                    f.strip().lower() for f in raw_flavors.split("@") if f.strip()
                )

            # Extraction des pubchem_id
            pid = mol.get("pubchem_id")
            if pid is not None and pid != "" and not (isinstance(pid, float) and np.isnan(pid)):
                pubchem_ids.add(int(pid))

    return sorted(profiles), sorted(pubchem_ids)


def create_parquet(df_flav: pd.DataFrame, output_path: Path = DEFAULT_OUTPUT_PATH) -> None:
    df_clean = df_flav.drop(columns=["molecules"]).copy()

    # Applique l'extraction et éclate les résultats dans les 2 colonnes
    extracted = df_flav["molecules"].apply(extract_molecule_data)
    df_clean["flavor_profile"] = extracted.str[0]
    df_clean["pubchem_id"] = extracted.str[1]

    # Crée le dossier de destination s'il n'existe pas encore
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_parquet(output_path, index=False)


if __name__ == "__main__":
    df_raw = load_json()
    create_parquet(df_raw)
    print(f"Parquet saved successfully to {DEFAULT_OUTPUT_PATH}")
