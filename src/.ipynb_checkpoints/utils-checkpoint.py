# src/utils.py
"""
This file contains utility/helper functions for:
- creating folders
- saving Python objects
- loading Python objects
- saving results tables

These helper functions keep the rest of the project cleaner.
"""


import os
import joblib
import pandas as pd


def create_directory(path: str):
    os.makedirs(path, exist_ok=True)


def save_object(obj, file_path: str):
    joblib.dump(obj, file_path)
    print(f"Saved to: {file_path}")


def load_object(file_path: str):
    return joblib.load(file_path)


def save_results(results_df: pd.DataFrame, file_path: str):
    results_df.to_csv(file_path, index=False)
    print(f"Results saved to: {file_path}")