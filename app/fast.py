"""
FastAPI application for serving the molecular food pairing project.
"""
import json
from functools import lru_cache
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException
import numpy as np

from mfp_api.topn_similarities import get_top_n_from_model
from mfp_api.similarity_model import (
    DEFAULT_DF_PATH,
    DEFAULT_DESC_CACHE,
    load_data,
)
from mfp_api.radars_functions import (
    DEFAULT_DESC_TFIDF_PATH,
    DEFAULT_ING_NAME_TO_ID_PATH,
    DEFAULT_MOL_ID_TO_NAME_PATH,
    DEFAULT_MOL_TFIDF_PATH,
    get_tfidf_desc_weights,
    get_tfidf_mol_weights,
    load_ing_name_to_id,
    load_mol_id_to_name,
    load_tfidf_dfs,
)
from mfp_api.classic_exotic_score import (
    DATA_DIR,
    ExoticScorer,
    build_ing_x_ing_from_top_pairing,
    load_recipe_stats,
)

from mfp_api.comp_score import (
    compute_pairing_metrics,
    get_S_hybrid,
)

app = FastAPI()

# Meilleurs hyperparamètres trouvés par model_train.py (repo mfp-project) sur les paires d'entraînement
BEST_PARAMS_PATH = DATA_DIR / "best_params.json"
BEST_PARAMS = (
    json.loads(BEST_PARAMS_PATH.read_text())
    if BEST_PARAMS_PATH.exists()
    else {"alpha": 0.5, "max_df": 0.5}
)


# --- Ressources mises en cache ---

@lru_cache(maxsize=1)
def get_clean_df() -> pd.DataFrame:
    df_clean, _, _ = load_data(Path(DEFAULT_DF_PATH), Path(DEFAULT_DESC_CACHE))
    return df_clean


@lru_cache(maxsize=1)
def get_radar_resources():
    ing_name_to_id = load_ing_name_to_id(DEFAULT_ING_NAME_TO_ID_PATH)
    mol_id_to_name = load_mol_id_to_name(DEFAULT_MOL_ID_TO_NAME_PATH)
    tfidf_mol_df, tfidf_desc_df = load_tfidf_dfs(
        DEFAULT_MOL_TFIDF_PATH, DEFAULT_DESC_TFIDF_PATH
    )
    return ing_name_to_id, mol_id_to_name, tfidf_mol_df, tfidf_desc_df

@lru_cache(maxsize=1)
def get_npmi_matrix() -> pd.DataFrame:
    # Utilise get_clean_df() si "top_pairings" est conservé par load_data,
    # sinon pd.read_parquet(DEFAULT_DF_PATH) directement :
    df = get_clean_df()
    if "top_pairings" not in df.columns:
        df = pd.read_parquet(DEFAULT_DF_PATH)
    return build_ing_x_ing_from_top_pairing(df)

@lru_cache(maxsize=4)
def get_cached_hybrid_matrix(alpha: float = BEST_PARAMS["alpha"]) -> np.ndarray:
    S_hybrid = get_S_hybrid(alpha=alpha, max_df=BEST_PARAMS["max_df"])
    return np.asarray(S_hybrid)


@lru_cache(maxsize=1)
def get_exotic_scorer() -> ExoticScorer:
    # Compatibilité = similarité hybride avec les meilleurs paramètres ; familiarité = recettes
    df = get_clean_df().reset_index(drop=True)
    return ExoticScorer(
        S_hybrid=get_cached_hybrid_matrix(BEST_PARAMS["alpha"]),
        stats=load_recipe_stats(),
        names=df["ingredient_name"],
        categories=df["category"],
    )

@lru_cache(maxsize=1)
def get_lower_ing_map() -> dict[str, int]:
    ing_name_to_id, _, _, _ = get_radar_resources()
    return {k.strip().lower(): v for k, v in ing_name_to_id.items()}

# --- Endpoints ---

@app.get("/")
def root():
    """Root endpoint, confirm that api is running well."""
    return {"greeting": "You are at the root of the molecular food pairing API.\n\nWelcome!"}


@app.get("/categories")
def get_categories():
    df_clean = get_clean_df()
    categories = sorted(df_clean["category"].dropna().unique().tolist())
    return {"categories": categories}

@app.get("/ingredients")
def get_ingredients():
    df_clean = get_clean_df()
    ingredients = sorted(df_clean["ingredient_name"].dropna().unique().tolist())
    return {"ingredients": ingredients}


@app.get("/pick_category")
def pick_category(category: str):
    df_clean = get_clean_df()
    ingredients = (
        df_clean.loc[df_clean["category"] == category, "ingredient_name"]
        .dropna()
        .unique()
        .tolist()
    )
    return {"ingredients": ingredients}


@app.get("/top_pairing")
def top_pairing(ingredient: str, alpha: float = 0.5):
    df = get_top_n_from_model(alpha=alpha)
    if ingredient not in df.index:
        raise HTTPException(status_code=404, detail=f"Ingredient '{ingredient}' not found.")

    row = df.loc[ingredient]
    if isinstance(row, pd.Series):
        return {"top5": row.dropna().tolist()}
    return {"top5": row.to_dict(orient="records")}


@app.get("/radars")
def get_radars(
    ingredient_1: str,
    ingredient_2: str,
    n_mol: int = 6,
    n_desc: int = 6,
    only_shared: bool = True,
):
    ing_name_to_id, mol_id_to_name, tfidf_mol_df, tfidf_desc_df = get_radar_resources()

    try:
        mol_radar_df = get_tfidf_mol_weights(
            tfidf_mol_df=tfidf_mol_df,
            ingredient_1=ingredient_1,
            ingredient_2=ingredient_2,
            ing_name_to_id=ing_name_to_id,
            n_mol=n_mol,
            only_shared=only_shared,
            mol_id_to_name=mol_id_to_name,
        )
        desc_radar_df = get_tfidf_desc_weights(
            tfidf_desc_df=tfidf_desc_df,
            ingredient_1=ingredient_1,
            ingredient_2=ingredient_2,
            ing_name_to_id=ing_name_to_id,
            n_desc=n_desc,
            only_shared=only_shared,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {
        "mol_radar": mol_radar_df.reset_index().to_dict(orient="records"),
        "desc_radar": desc_radar_df.reset_index().to_dict(orient="records"),
    }


# Score classique / exotique : compatibilité chimique vs familiarité dans les recettes
@app.get("/exotic")
def exotic_score(ingredient_1: str, ingredient_2: str):
    """compatibility (0-100), familiarity (0-100), exotic_score = compatibility - familiarity,
    et un quadrant : classic, cultural, exotic, unlikely, neutral ou untested."""
    try:
        return get_exotic_scorer().score_pair(ingredient_1, ingredient_2)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Suggestions exotiques : partenaires compatibles mais rarement cuisinés avec l'ingrédient
@app.get("/exotic_pairings")
def exotic_pairings(ingredient: str, k: int = 10):
    try:
        pairings = get_exotic_scorer().exotic_pairings(ingredient, k=min(max(k, 1), 50))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
    return {"ingredient": ingredient, "exotic_pairings": pairings}


# score de proximité chimique
@app.get("/chem_compatibility_score")
def compatibility_score(
    ingredient_1: str,
    ingredient_2: str,
    alpha: float = BEST_PARAMS["alpha"],
):
    S_hybrid = get_cached_hybrid_matrix(alpha=alpha)
    dict_ing_lower = get_lower_ing_map()

    metrics = compute_pairing_metrics(
        ingredient1=ingredient_1,
        ingredient2=ingredient_2,
        S_hybrid=S_hybrid,
        dict_ing_name_to_id=dict_ing_lower,
    )

    if metrics["tier"] == "Unknown Ingredient":
        raise HTTPException(
            status_code=404,
            detail=f"Ingredient '{ingredient_1}' or '{ingredient_2}' not found.",
        )

    return {
        "ingredient_1": ingredient_1,
        "ingredient_2": ingredient_2,
        **metrics,  # Ajoute directement raw_score, percentile et tier
    }
