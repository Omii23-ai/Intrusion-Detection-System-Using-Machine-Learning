# src/predict.py

"""
This file supports future inference (prediction on new data).

Why this matters:
- After training a model, you often want to reuse it later.
- This file loads the saved model and preprocessing artifacts.
- It also prepares new data so it matches the format expected by the model.
"""
import pandas as pd
from utils import load_object


def load_saved_artifacts(
    model_path="models/best_model.pkl",
    scaler_path="models/scaler.pkl",
    selected_features_path="models/selected_features.pkl",
    metadata_path="models/metadata.pkl"
):
    """
    Load the saved model and all supporting artifacts.

    Returns
    -------
    model
        Best trained model.
    scaler
        Saved scaler used during preprocessing.
    selected_features
        List of features kept after feature selection.
    metadata
        Extra information about the saved pipeline.
    """
    model = load_object(model_path)
    scaler = load_object(scaler_path)
    selected_features = load_object(selected_features_path)
    metadata = load_object(metadata_path)
    return model, scaler, selected_features, metadata


def prepare_new_data(X_new: pd.DataFrame, selected_features, scaler=None, needs_scaling=False):
    """
    Prepare new input data for prediction.

    Steps:
    1. Make sure all required selected features exist.
    2. Add missing ones as zeros.
    3. Reorder columns to match training order.
    4. Scale if the model requires scaling.

    Why column order matters:
    - Models expect features in exactly the same order used during training.
    """
    X_new = X_new.copy()

    # ensure all selected features exist
    for col in selected_features:
        if col not in X_new.columns:
            X_new[col] = 0

    X_new = X_new[selected_features]

    if needs_scaling and scaler is not None:
        X_new = scaler.transform(X_new)

    return X_new


def predict_new_data(X_new, model, scaler=None, selected_features=None, needs_scaling=False):
    """
    Generate predictions and probabilities for new data.

    Returns
    -------
    predictions : array
        Final class predictions (0 = normal, 1 = attack)
    probabilities : array
        Probability that each record belongs to class 1 (attack)
    """
    X_prepared = prepare_new_data(
        X_new,
        selected_features=selected_features,
        scaler=scaler,
        needs_scaling=needs_scaling
    )

    predictions = model.predict(X_prepared)
    probabilities = model.predict_proba(X_prepared)[:, 1]
    return predictions, probabilities