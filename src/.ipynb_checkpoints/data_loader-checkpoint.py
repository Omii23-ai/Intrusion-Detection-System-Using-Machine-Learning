# src/data_loader.py

"""
This file handles reading the NSL-KDD dataset into pandas DataFrames
and printing a quick summary of the dataset.

Why this file exists:
- Loading data is a separate responsibility from training models.
- Keeping it separate makes the project cleaner and easier to understand.
"""

import pandas as pd
from config import COLUMN_NAMES

"""
    Load the NSL-KDD training and testing files.

    Parameters
    ----------
    train_path : str
        Path to the training file.
    test_path : str
        Path to the testing file.

    Returns
    -------
    train_df : pandas.DataFrame
        Training dataset.
    test_df : pandas.DataFrame
        Testing dataset.

    Notes
    -----
    - The NSL-KDD files do not contain column headers.
    - We manually assign the headers using COLUMN_NAMES from config.py.
"""

def load_data(train_path: str, test_path: str):
    train_df = pd.read_csv(train_path, names=COLUMN_NAMES)
    test_df = pd.read_csv(test_path, names=COLUMN_NAMES)
    return train_df, test_df

"""
    Print basic information about a dataset.

    This is useful for:
    - checking dataset shape
    - previewing rows
    - confirming data types
    - checking for missing values
    - checking duplicate rows
"""
def basic_data_check(df: pd.DataFrame, name: str = "Dataset"):
    print(f"\n{'='*60}")
    print(f"{name}")
    print(f"{'='*60}")
    print(f"Shape: {df.shape}")
    print("\nHead:")
    print(df.head())
    print("\nInfo:")
    print(df.info())
    print("\nMissing Values:")
    print(df.isnull().sum())
    print(f"\nDuplicate Rows: {df.duplicated().sum()}")