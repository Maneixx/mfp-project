"""
FastAPI application for serving the molecular food pairing project.
"""
import os
import joblib
import pandas as pd
from fastapi import FastAPI

# FastAPI instance
app = FastAPI()

# Root endpoint
@app.get("/")
def root():
    """Root endpoint, confirm that api is running well ."""
    return {"greeting": "Your are at the root of the molecular food pairing API. \n\n Welcome !"}


# Predict endpoint
@app.get("/predict")
def prediction():
    pass
    # penguin_df = pd.DataFrame()
    # model = joblib.load('path')
    # return  {"prediction": prediction}
