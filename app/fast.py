"""
FastAPI application for serving the molecular food pairing project.
"""
import os
import joblib
import pandas as pd
from fastapi import FastAPI
from mfp_project.topn_similarities import get_top_n_from_model

# FastAPI instance
app = FastAPI()

# Root endpoint
@app.get("/")
def root():
    """Root endpoint, confirm that api is running well ."""
    return {"greeting": "Your are at the root of the molecular food pairing API. \n\n Welcome !"}


# Predict endpoint
@app.get("/top_pairing")
def top_pairing(ingredient : str,
                alpha: float = 0.5):
    df = get_top_n_from_model(alpha=alpha)
    return {"top10": df.loc[ingredient]}
