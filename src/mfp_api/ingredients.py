import pandas as pd

mfp_ingredients_df = pd.read_csv("../data/mfp_ingredients.csv")

def get_category(mfp_ingredients_df: pd.DataFrame):
    categories_list = sorted(mfp_ingredients_df["category"].unique())
    return categories_list

def get_ingredients(mfp_ingredients_df: pd.DataFrame, category_selected: str):
    mask = mfp_ingredients_df["category"] == category_selected
    ingredients_list = sorted(mfp_ingredients_df[mask]["ingredient_name"].unique())
    return ingredients_list
