"""
FastAPI application for serving the molecular food pairing project.
"""
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException
from functools import lru_cache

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

app = FastAPI()

# Root endpoint
@app.get("/")
def root():
    """Root endpoint, confirm that api is running well ."""
    return {"greeting": "Your are at the root of the molecular food pairing API. \n\n Welcome !"}

@app.get("/categories")
def get_categories(df_path: str | Path = DEFAULT_DF_PATH,
                   desc_cache_path: str | Path = DEFAULT_DESC_CACHE):
    df_clean, _, _ = load_data(Path(df_path), Path(desc_cache_path))
    categories = sorted(df_clean["category"].dropna().unique().tolist())
    return {"categories": categories}

# en entrée : une category, en sortie : une liste d'ingrédients
@app.get("/pick_category")
def pick_category(category: str,
                  df_path: str | Path = DEFAULT_DF_PATH,
                  desc_cache_path: str | Path = DEFAULT_DESC_CACHE):
    df_clean, _, _ = load_data(Path(df_path), Path(desc_cache_path))
    ingredients = (
        df_clean.loc[df_clean["category"] == category, "ingredient_name"]
        .dropna()
        .unique()
        .tolist()
    )
    return {"ingredients": ingredients}

# en entrée : un ingredient, en sortie : le top5
@app.get("/top_pairing")
def top_pairing(ingredient : str,
                alpha: float = 0.5):
    df = get_top_n_from_model(alpha=alpha)
    return {"top5": df.loc[ingredient]}



# Mise en cache en mémoire pour ne pas relire les fichiers Parquet/JSON à chaque requête
@lru_cache(maxsize=1)
def get_radar_resources():
    ing_name_to_id = load_ing_name_to_id(DEFAULT_ING_NAME_TO_ID_PATH)
    mol_id_to_name = load_mol_id_to_name(DEFAULT_MOL_ID_TO_NAME_PATH)
    tfidf_mol_df, tfidf_desc_df = load_tfidf_dfs(
        DEFAULT_MOL_TFIDF_PATH, DEFAULT_DESC_TFIDF_PATH
    )
    return ing_name_to_id, mol_id_to_name, tfidf_mol_df, tfidf_desc_df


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
        # Renvoie une erreur 404 explicite si un ingrédient n'existe pas
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    # .reset_index() conserve les noms de molécules/descripteurs dans le JSON
    return {
        "mol_radar": mol_radar_df.reset_index().to_dict(orient="records"),
        "desc_radar": desc_radar_df.reset_index().to_dict(orient="records"),
    }
