"""
Classic vs exotic: compare what chemistry predicts with what people actually cook.

For every pair of ingredients:
- compatibility (0-100): percentile of the hybrid similarity S_hybrid among all pairs.
  It comes from molecules / descriptors only and never looks at recipes.
- familiarity (0-100): percentile of the shrunk NPMI among pairs we can judge (see below).
- exotic score = compatibility - familiarity, from -100 (familiar, not predicted) to
  +100 (predicted by chemistry, never cooked).

The last condition keeps out substitutes like chicken + beef or lemon + lime: hundreds of
shared recipes, but fewer than chance because recipes use one OR the other.

"Never cooked together" only means something if we would EXPECT to see the pair:
expected = recipes(i) * recipes(j) / total recipes. If fewer than 2 shared recipes are expected
(two rare ingredients), we don't know if the pair is unusual: it is "untested", not exotic.

Quadrants:
    familiar (>= 3 recipes together, NPMI > 0) and compatibility >= 50 -> classic
    familiar and compatibility < 50                                    -> cultural habit
    not familiar, enough data, compatibility >= 90, and cooked together
      less than half as often as chance predicts                       -> exotic (worth trying)
    not familiar, enough data, compatibility < 50                      -> unlikely
    not familiar, enough data, in between                              -> neutral
    not enough data                                                    -> untested

Inputs: S_hybrid (model_train.build_S_hybrid with best_params.json) and
data/recipe_stats.npz (build_pairings.py).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
DEFAULT_STATS_PATH = DATA_DIR / "recipe_stats.npz"

MIN_PAIR_COUNT = 3        # recipes together to call a pair "familiar"
MIN_EXPECTED_COUNT = 2.0  # below this, "never seen together" says nothing
EXOTIC_MIN_COMPAT = 90.0  # compatibility percentile needed to call an unfamiliar pair exotic
EXOTIC_MAX_RATIO = 0.5    # exotic pairs appear in less than half the recipes chance predicts
CLASSIC_MIN_COMPAT = 50.0

QUADRANTS = {
    "classic": "Classique : souvent cuisinés ensemble, et la chimie le prédit",
    "cultural": "Habitude culturelle : souvent cuisinés ensemble, sans que la chimie le prédise",
    "exotic": "Exotique, à essayer : chimiquement compatibles mais rarement cuisinés ensemble",
    "unlikely": "Improbable : rarement cuisinés ensemble, et la chimie ne le suggère pas",
    "neutral": "Neutre : ni classique, ni association chimique forte",
    "untested": "Non testé : pas assez de recettes pour savoir si la paire est courante",
}


def load_recipe_stats(stats_path: Path | str = DEFAULT_STATS_PATH) -> dict:
    """recipe_stats.npz + `expected`: co-occurrences expected by chance."""
    z = np.load(stats_path)
    stats = {key: z[key] for key in z.files}
    stats["n_recipes"] = int(stats["n_recipes"])
    rc = stats["recipe_count"].astype(np.float64)
    stats["expected"] = np.outer(rc, rc) / max(stats["n_recipes"], 1)
    return stats


def compatibility_percentile(S_hybrid: np.ndarray) -> np.ndarray:
    """Percentile (0-100) of each pair's similarity among all unordered pairs."""
    S = np.asarray(S_hybrid, dtype=np.float64)
    n = S.shape[0]
    iu = np.triu_indices(n, 1)
    sym = (S + S.T) / 2.0
    pct = np.zeros((n, n), dtype=np.float32)
    pct[iu] = rankdata(sym[iu]) / len(iu[0]) * 100.0
    return pct + pct.T


def familiarity_percentile(npmi: np.ndarray, expected: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Percentile (0-100) of shrunk NPMI among judgeable pairs; NaN where we can't judge."""
    n = npmi.shape[0]
    known = (expected >= MIN_EXPECTED_COUNT) | (counts >= MIN_PAIR_COUNT)
    np.fill_diagonal(known, False)
    iu = np.triu_indices(n, 1)
    mask = known[iu]
    pct = np.full((n, n), np.nan, dtype=np.float32)
    values = rankdata(npmi[iu][mask]) / max(mask.sum(), 1) * 100.0
    pct[iu[0][mask], iu[1][mask]] = values
    pct[iu[1][mask], iu[0][mask]] = values
    return pct


def quadrant_matrix(compat: np.ndarray, familiar: np.ndarray, fam_pct: np.ndarray,
                    counts: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Quadrant name for every pair (object array)."""
    known = ~np.isnan(fam_pct)
    rare = counts < EXOTIC_MAX_RATIO * expected
    q = np.full(compat.shape, "neutral", dtype=object)
    q[~familiar & ~known] = "untested"
    q[~familiar & known & (compat < CLASSIC_MIN_COMPAT)] = "unlikely"
    q[~familiar & known & rare & (compat >= EXOTIC_MIN_COMPAT)] = "exotic"
    q[familiar & (compat >= CLASSIC_MIN_COMPAT)] = "classic"
    q[familiar & (compat < CLASSIC_MIN_COMPAT)] = "cultural"
    np.fill_diagonal(q, None)
    return q


def build_name_index(names: pd.Series, recipe_count: np.ndarray) -> dict[str, int]:
    """Lower-case name -> row. A name used twice keeps the row found in more recipes."""
    index: dict[str, int] = {}
    for i in np.argsort(-np.asarray(recipe_count), kind="stable"):
        key = str(names.iloc[i]).strip().lower()
        index.setdefault(key, int(i))
    return index


class ExoticScorer:
    """Everything needed to score pairs, computed once (a few seconds for 782 ingredients)."""

    def __init__(self, S_hybrid: np.ndarray, stats: dict, names: pd.Series, categories: pd.Series | None = None):
        self.names = names.reset_index(drop=True).astype(str)
        self.categories = None if categories is None else categories.reset_index(drop=True).astype(str)
        self.counts = stats["counts"]
        self.npmi = stats["shrunk_npmi"]
        self.expected = stats["expected"]
        self.compat = compatibility_percentile(S_hybrid)
        self.fam_pct = familiarity_percentile(self.npmi, self.expected, self.counts)
        self.familiar = (self.counts >= MIN_PAIR_COUNT) & (self.npmi > 0)
        self.quadrants = quadrant_matrix(self.compat, self.familiar, self.fam_pct, self.counts, self.expected)
        self.index = build_name_index(self.names, stats["recipe_count"])

    def idx(self, name: str) -> int:
        """Row of an ingredient (case-insensitive). Raises KeyError if unknown."""
        i = self.index.get(str(name).strip().lower())
        if i is None:
            raise KeyError(f"Ingrédient '{name}' introuvable.")
        return i

    def _pair(self, i: int, j: int) -> dict:
        fam = self.fam_pct[i, j]
        known = not np.isnan(fam)
        compat = float(self.compat[i, j])
        return {
            "compatibility": round(compat, 1),
            "familiarity": round(float(fam), 1) if known else None,
            "exotic_score": round(compat - float(fam), 1) if known else None,
            "quadrant": self.quadrants[i, j],
            "description": QUADRANTS[self.quadrants[i, j]],
            "recipes_together": int(self.counts[i, j]),
            "expected_together": round(float(self.expected[i, j]), 1),
        }

    def score_pair(self, ingredient_1: str, ingredient_2: str) -> dict:
        i, j = self.idx(ingredient_1), self.idx(ingredient_2)
        if i == j:
            raise ValueError("Choisissez deux ingrédients différents.")
        return {"ingredient_1": self.names[i], "ingredient_2": self.names[j], **self._pair(i, j)}

    def exotic_pairings(self, ingredient: str, k: int = 10) -> list[dict]:
        """The k most compatible partners among the exotic pairs of an ingredient."""
        i = self.idx(ingredient)
        candidates = np.where(self.quadrants[i] == "exotic")[0]
        best = candidates[np.argsort(-self.compat[i, candidates], kind="stable")][:k]
        out = []
        for j in best:
            row = {"ingredient": self.names[j], **self._pair(i, j)}
            if self.categories is not None:
                row["category"] = self.categories[j]
            out.append(row)
        return out

    def quadrant_counts(self) -> dict[str, int]:
        iu = np.triu_indices(len(self.names), 1)
        values, counts = np.unique(self.quadrants[iu].astype(str), return_counts=True)
        return dict(zip(values, counts.astype(int).tolist()))


# --- Previous functions, kept so existing notebooks keep working ---------------------------

def build_ing_x_ing_from_top_pairing(
    mfp_ingredients_df: pd.DataFrame,
    id_col: str = "entity_id",
    pairings_col: str = "top_pairings",
) -> pd.DataFrame:
    """Same as utils.build_ing_x_ing_from_top_pairing (kept for backward compatibility)."""
    from mfp_project.utils import build_ing_x_ing_from_top_pairing as build
    return build(mfp_ingredients_df, id_col=id_col, pairings_col=pairings_col)


def find_npmi_pair(
    ingredient1: str,
    ingredient2: str,
    y_true: pd.DataFrame,
    dict_ing_name_to_id: dict[str, int],
) -> float:
    """Return the NPMI score between two ingredients, or -1.0 if unpaired/missing.

    Superseded by ExoticScorer.score_pair, which separates "unknown", "never together"
    and "not enough data".
    """
    i, j = dict_ing_name_to_id.get(ingredient1), dict_ing_name_to_id.get(ingredient2)
    if i is None or j is None or not (0 <= i < y_true.shape[0] and 0 <= j < y_true.shape[1]):
        return -1.0
    score = y_true.iloc[i, j]
    return -1.0 if pd.isna(score) or score == 0.0 else float(score)


if __name__ == "__main__":
    import json
    from mfp_project.model_train import DEFAULT_DF_PATH, build_S_hybrid

    params_path = DATA_DIR / "best_params.json"
    params = json.loads(params_path.read_text()) if params_path.exists() else {}
    S = build_S_hybrid(**{k: params[k] for k in ("top_k_terms", "max_df", "alpha") if k in params})
    df = pd.read_parquet(DEFAULT_DF_PATH).reset_index(drop=True)
    scorer = ExoticScorer(S, load_recipe_stats(), df["ingredient_name"], df["category"])
    print("Pairs per quadrant:", scorer.quadrant_counts())
    for name in df.loc[df["recipe_count"].nlargest(5).index, "ingredient_name"]:
        print(name, "->", [p["ingredient"] for p in scorer.exotic_pairings(name, k=6)])
