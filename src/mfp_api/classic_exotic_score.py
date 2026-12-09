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

Inputs: S_hybrid (comp_score.get_S_hybrid with data/best_params.json) and
data/recipe_stats.npz, both produced in the mfp-project repo
(build_pairings.py and model_train.py).
"""
import ast
import json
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


# --- Previous functions, kept unchanged so existing code keeps working ---------------------

#This function generate y_true, the ingredients x ingredients DataFrame with NPMI scores from recipes

def build_ing_x_ing_from_top_pairing(
    mfp_ingredients_df: pd.DataFrame,
    id_col: str = "entity_id",
    pairings_col: str = "top_pairings",
) -> pd.DataFrame:
    n = len(mfp_ingredients_df)
    id_to_idx = {eid: idx for idx, eid in enumerate(mfp_ingredients_df[id_col])}
    y_true = np.zeros((n, n), dtype=np.float32)

    for i, pairs in enumerate(mfp_ingredients_df[pairings_col]):
        if pairs is None or (isinstance(pairs, float) and pd.isna(pairs)):
            continue

        # 1. Si Parquet/load_data a sérialisé la liste en texte (JSON ou repr Python)
        if isinstance(pairs, str):
            pairs = pairs.strip()
            if not pairs:
                continue
            try:
                pairs = json.loads(pairs)
            except json.JSONDecodeError:
                pairs = ast.literal_eval(pairs)

        # 2. Extraction selon que chaque élément est un tuple/liste ou un dict
        for item in pairs:
            if isinstance(item, dict):
                vals = list(item.values())
                partner_id, shrunk_npmi = vals[0], vals[1]
            else:
                partner_id, shrunk_npmi = item[0], item[1]

            j = id_to_idx.get(partner_id)
            if j is not None and i != j:
                y_true[i, j] = max(0.0, float(shrunk_npmi))

    return pd.DataFrame(y_true)

# def build_ing_x_ing_from_top_pairing(
#     mfp_ingredients_df: pd.DataFrame,
#     id_col: str = "entity_id",
#     pairings_col: str = "top_pairings",
# ) -> pd.DataFrame:

#     """
#     Build an ingredients x ingredients matrix from the column 'top_pairings' of the
#     mfp_ingredients_df with NPMI scores for each ingredients pairs.
#     This df is called the anwer key matrix or y_true in subsequent functions.
#     """
#     n = len(mfp_ingredients_df)
#     # 1. Map each entity_id (1..600) to its 0-based matrix index (0..599)
#     id_to_idx = {eid: idx for idx, eid in enumerate(mfp_ingredients_df[id_col])}

#     # 2. Initialize an empty (N, N) grid of zeros
#     y_true = np.zeros((n, n), dtype=np.float32)

#     # 3. Fill cell (i, j) with the shrunk NPMI score from top_pairings
#     for i, pairs in enumerate(mfp_ingredients_df[pairings_col]):
#         if pairs is None:
#             continue
#         for partner_id, shrunk_npmi in pairs:
#             j = id_to_idx.get(partner_id)
#             if j is not None and i != j:
#                 y_true[i, j] = max(0.0, float(shrunk_npmi))

#     return pd.DataFrame(y_true)

#This function uses y_true, ingredients name and dictionnary
# to get classic (->0 or exotic ->1) score
#v2 : return -1 (not found) is score is 0.0
def find_npmi_pair(  # superseded by ExoticScorer.score_pair
    ingredient1: str,
    ingredient2: str,
    y_true: pd.DataFrame,
    dict_ing_name_to_id: dict[str, int],
) -> float:
    """Return the NPMI score between two ingredients, or -1.0 if unpaired/missing."""
    ing_id1 = dict_ing_name_to_id.get(ingredient1)
    ing_id2 = dict_ing_name_to_id.get(ingredient2)

    # 1. Check that both ingredients exist in the lookup dictionary
    if ing_id1 is None or ing_id2 is None:
        return -1.0

    # 2. Check that indices are valid 0-based positions within y_true bounds
    n_rows, n_cols = y_true.shape
    if not (0 <= ing_id1 < n_rows and 0 <= ing_id2 < n_cols):
        return -1.0

    # 3. Extract score and map NaN or 0.0 (unpaired entries in a zero-initialized matrix) to -1.0
    npmi_score = y_true.iloc[ing_id1, ing_id2]
    if pd.isna(npmi_score) or npmi_score == 0.0:
        return -1.0

    return float(npmi_score)
