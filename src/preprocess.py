# src/preprocess.py

"""
This file contains the preprocessing pipeline.

Main responsibilities:
- remove duplicates
- create binary labels
- drop unused columns
- split into features and target
- one-hot encode categorical columns
- scale numerical features

The idea is to transform the raw dataset into a form that machine learning
models can use correctly.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler
from config import CATEGORICAL_COLUMNS, TARGET_COLUMN


def remove_duplicates(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Remove duplicate rows from both training and testing data.

    Why:
    - Duplicate rows can bias the model.
    - Removing them makes the dataset cleaner.
    """
    train_df = train_df.drop_duplicates().copy()
    test_df = test_df.drop_duplicates().copy()
    return train_df, test_df


def create_binary_labels(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Converting original NSL-KDD labels into binary labels.

    Mapping:
    - 'normal' -> 0
    - any attack label -> 1

    Why:
    - The original dataset contains many attack types.
    - This project simplifies the task into binary classification:
      normal vs attack.
    """
    train_df = train_df.copy()
    test_df = test_df.copy()

    train_df[TARGET_COLUMN] = train_df["label"].apply(lambda x: 0 if x == "normal" else 1)
    test_df[TARGET_COLUMN] = test_df["label"].apply(lambda x: 0 if x == "normal" else 1)

    return train_df, test_df


def drop_unused_columns(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Drop columns that are no longer needed for modeling.

    We remove:
    - 'label' because we already created binary_label
    - 'difficulty_level' because it is not used for prediction
    """
    train_df = train_df.drop(["label", "difficulty_level"], axis=1)
    test_df = test_df.drop(["label", "difficulty_level"], axis=1)
    return train_df, test_df


def split_features_target(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Separate input features (X) from the target labels (y).

    Returns
    -------
    X_train, y_train, X_test, y_test
    """
    X_train = train_df.drop(TARGET_COLUMN, axis=1)
    y_train = train_df[TARGET_COLUMN]

    X_test = test_df.drop(TARGET_COLUMN, axis=1)
    y_test = test_df[TARGET_COLUMN]

    return X_train, y_train, X_test, y_test


def encode_categorical_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Convert categorical variables into numeric columns using one-hot encoding.

    Why:
    - Machine learning models cannot directly process string categories.
    - One-hot encoding creates binary columns like protocol_type_tcp, service_http, etc.

    Important step:
    - After encoding, train and test may end up with different columns.
    - align() forces them to have the same structure.
    """
    X_train = pd.get_dummies(X_train, columns=CATEGORICAL_COLUMNS)
    X_test = pd.get_dummies(X_test, columns=CATEGORICAL_COLUMNS)

    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)
    return X_train, X_test


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Standardize feature values.

    Why:
    - Some models, especially Logistic Regression, work better when features are scaled.
    - StandardScaler transforms data to mean ~0 and std ~1.

    Important:
    - fit_transform() is only applied on training data.
    - transform() is applied on test data using the same scaling learned from training data.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def preprocess_pipeline(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Run the full preprocessing workflow from raw data to model-ready data.

    Returns
    -------
    X_train : encoded but unscaled training features
    y_train : training labels
    X_test : encoded but unscaled testing features
    y_test : testing labels
    X_train_scaled : scaled training features
    X_test_scaled : scaled testing features
    scaler : fitted StandardScaler object
    """
    train_df, test_df = remove_duplicates(train_df, test_df)
    train_df, test_df = create_binary_labels(train_df, test_df)
    train_df, test_df = drop_unused_columns(train_df, test_df)

    X_train, y_train, X_test, y_test = split_features_target(train_df, test_df)
    X_train, X_test = encode_categorical_features(X_train, X_test)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    return X_train, y_train, X_test, y_test, X_train_scaled, X_test_scaled, scaler