"""
Rebuild the recipe-based ground truth from CulinaryDB, using ALL cuisines by default.

Same method as the exploratory notebook (flo-raph-pmi-matrix.ipynb):
    NPMI = log(p_ij / (p_i * p_j)) / -log(p_ij)
    shrunk NPMI = NPMI * count_ij / (count_ij + k), with k = 5
    top_pairings = the 30 best partners of each ingredient: [(partner entity_id, shrunk NPMI), ...]
The only change: no more filter on occidental cuisines (pass --cuisines to restore one).

Outputs:
- the ingredient parquet (data/flav_full.parquet by default), with columns
  `top_pairings` and `recipe_count` (number of recipes containing the ingredient) rebuilt;
- data/recipe_stats.npz, the full matrices needed by the metrics and the exotic score:
    shrunk_npmi (N, N), counts (N, N) recipes containing both ingredients,
    recipe_count (N,), n_recipes (int). Row i = row i of the parquet.

Usage:
    python -m mfp_project.build_pairings
    python -m mfp_project.build_pairings --parquet data/flav.parquet
    python -m mfp_project.build_pairings --cuisines France Italy Spain   # back to a subset
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "raw_data"
DATA_DIR = BASE_DIR / "data"

DEFAULT_PARQUET_PATH = DATA_DIR / "flav_full.parquet"
DEFAULT_STATS_PATH = DATA_DIR / "recipe_stats.npz"
RECIPE_DETAILS_CSV = RAW_DIR / "01_Recipe_Details.csv"
RECIPE_INGREDIENTS_CSV = RAW_DIR / "04_Recipe-Ingredients_Aliases.csv"

SHRINKAGE_K = 5   # penalises pairs seen in few recipes (same value as the notebook)
TOP_N = 30        # number of partners kept in top_pairings (same value as the notebook)


def load_recipe_links(
    entity_ids: pd.Series,
    cuisines: list[str] | None = None,
    details_path: Path = RECIPE_DETAILS_CSV,
    links_path: Path = RECIPE_INGREDIENTS_CSV,
) -> tuple[pd.DataFrame, int]:
    """One row per (recipe, ingredient), restricted to ingredients of the parquet.

    `ing_idx` is the row position of the ingredient in the parquet (0..N-1).
    Also returns the number of recipes in scope (all of them, as in the notebook,
    including recipes whose ingredients are not in the parquet).
    """
    details = pd.read_csv(details_path, usecols=["Recipe ID", "Cuisine"])
    links = pd.read_csv(links_path, usecols=["Recipe ID", "Entity ID"])
    if cuisines:
        details = details[details["Cuisine"].isin(cuisines)]
        links = links[links["Recipe ID"].isin(details["Recipe ID"])]
    n_recipes = int(links["Recipe ID"].nunique())

    entity_to_idx = pd.Series(np.arange(len(entity_ids)), index=entity_ids.to_numpy())
    links = links[links["Entity ID"].isin(entity_to_idx.index)].drop_duplicates()
    links["ing_idx"] = entity_to_idx.loc[links["Entity ID"].to_numpy()].to_numpy()
    return links, n_recipes


def cooccurrence(links: pd.DataFrame, n_ingredients: int) -> tuple[np.ndarray, np.ndarray]:
    """Recipe counts per pair and per ingredient, with a sparse recipe x ingredient matrix.

    Same numbers as the notebook's double loop, computed in one matrix product.
    """
    recipe_codes, _ = pd.factorize(links["Recipe ID"])
    R = sparse.csr_matrix(
        (np.ones(len(links), dtype=np.float32), (recipe_codes, links["ing_idx"].to_numpy())),
        shape=(int(recipe_codes.max()) + 1 if len(links) else 0, n_ingredients),
    )
    counts = (R.T @ R).toarray().astype(np.int32)
    recipe_count = counts.diagonal().copy()
    np.fill_diagonal(counts, 0)
    return counts, recipe_count


def shrunk_npmi_matrix(
    counts: np.ndarray, recipe_count: np.ndarray, n_recipes: int, k: int = SHRINKAGE_K
) -> np.ndarray:
    """Shrunk NPMI for every pair; -1 when the pair never appears together."""
    c = counts.astype(np.float64)
    n = max(n_recipes, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log2((c * n) / np.outer(recipe_count, recipe_count))
        npmi = pmi / -np.log2(c / n)
    npmi = npmi * c / (c + k)
    npmi[c == 0] = -1.0
    npmi[c == n] = 1.0
    np.fill_diagonal(npmi, 0.0)
    return npmi.astype(np.float32)


def top_pairings_column(
    npmi: np.ndarray, counts: np.ndarray, entity_ids: pd.Series, top_n: int = TOP_N
) -> list[list[tuple[int, float]]]:
    """For each ingredient, its top_n partners [(entity_id, shrunk NPMI)] by decreasing score.

    Partners are taken among the parquet's ingredients only, so all 30 are usable in y_true
    (the notebook also kept partners without chemistry data, e.g. egg or salt, which
    build_ing_x_ing_from_top_pairing then silently dropped).
    """
    ids = entity_ids.to_numpy()
    column = []
    for i in range(len(ids)):
        partners = np.where(counts[i] > 0)[0]
        partners = partners[partners != i]
        best = partners[np.argsort(-npmi[i, partners], kind="stable")][:top_n]
        column.append([(int(ids[j]), round(float(npmi[i, j]), 4)) for j in best])
    return column


def build_pairings(
    parquet_path: Path = DEFAULT_PARQUET_PATH,
    stats_path: Path = DEFAULT_STATS_PATH,
    cuisines: list[str] | None = None,
) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path).reset_index(drop=True)
    assert df["entity_id"].is_unique, "Duplicate entity_id values in the parquet."

    links, n_recipes = load_recipe_links(df["entity_id"], cuisines)
    counts, recipe_count = cooccurrence(links, len(df))
    npmi = shrunk_npmi_matrix(counts, recipe_count, n_recipes)

    # Stored as text, like the original parquet, so every existing loader keeps working
    df["top_pairings"] = [str(pairs) for pairs in top_pairings_column(npmi, counts, df["entity_id"])]
    df["recipe_count"] = recipe_count.astype(int)
    df.to_parquet(parquet_path, index=False)

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        stats_path,
        shrunk_npmi=npmi,
        counts=counts,
        recipe_count=recipe_count.astype(np.int32),
        n_recipes=np.int64(n_recipes),
        entity_id=df["entity_id"].to_numpy(),
    )

    scope = ", ".join(cuisines) if cuisines else "all cuisines"
    n_used = int((recipe_count > 0).sum())
    print(f"{n_recipes:,} recipes ({scope}); {n_used}/{len(df)} ingredients appear in at least one recipe.")
    print(f"Updated {parquet_path} (top_pairings, recipe_count) and saved {stats_path}.")
    return df


def load_recipe_stats(stats_path: Path | str = DEFAULT_STATS_PATH) -> dict:
    """Load recipe_stats.npz and add `expected`: co-occurrences expected by chance."""
    z = np.load(stats_path)
    stats = {key: z[key] for key in z.files}
    stats["n_recipes"] = int(stats["n_recipes"])
    rc = stats["recipe_count"].astype(np.float64)
    stats["expected"] = np.outer(rc, rc) / max(stats["n_recipes"], 1)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET_PATH)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS_PATH)
    parser.add_argument("--cuisines", nargs="*", default=None,
                        help="restrict to these CulinaryDB cuisines (default: all)")
    args = parser.parse_args()
    build_pairings(args.parquet, args.stats, args.cuisines)
