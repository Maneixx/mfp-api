"""
FastAPI application for serving the molecular food pairing project.
"""
import os
import json
import pandas as pd
from pathlib import Path
from fastapi import FastAPI
from mfp_api.topn_similarities import get_top_n_from_model
from mfp_api.similarity_model import (
    DEFAULT_DF_PATH,
    DEFAULT_DESC_CACHE,
    load_data,
)

# FastAPI instance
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
