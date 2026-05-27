# src/evaluate.py


"""
This file evaluates the trained models and creates useful plots.

Metrics included:
- accuracy
- precision
- recall
- F1-score
- ROC-AUC
- PR-AUC

Plots included:
- confusion matrices
- ROC curves
- precision-recall curves
- feature importance
- permutation importance
- learning curve
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import learning_curve
from sklearn.inspection import permutation_importance
    
def evaluate_model(name, model, X_test, y_test):
    """
    Evaluating one trained model on the test set.

    Returns
    -------
    metrics : dict
        Dictionary of evaluation scores.
    y_pred : array
        Predicted class labels.
    y_prob : array
        Predicted probabilities for the positive class.

    Notes
    -----
    - predict() gives final class labels.
    - predict_proba() gives probabilities, needed for ROC and PR curves.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "PR-AUC": average_precision_score(y_test, y_prob),
    }

    print(f"\n{'='*70}")
    print(name)
    print(f"{'='*70}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return metrics, y_pred, y_prob


    """
    Evaluating all tuned models and collect results.

    Parameters
    ----------
    tuned_models : dict
        Dictionary of GridSearchCV objects.
    X_test_dict : dict
        Maps each model name to the correct test features.
        Example:
        - Logistic Regression -> scaled features
        - Decision Tree -> unscaled selected features
    y_test : pandas.Series
        True labels for the test set.

    Returns
    -------
    results_df : pandas.DataFrame
        Table of evaluation metrics.
    predictions : dict
        Predicted labels for each model.
    probabilities : dict
        Predicted probabilities for each model.
    """

def evaluate_all_models(tuned_models, X_test_dict, y_test):
    results = []
    predictions = {}
    probabilities = {}

    for name, grid_search in tuned_models.items():
        best_model = grid_search.best_estimator_
        X_test = X_test_dict[name]

        metrics, y_pred, y_prob = evaluate_model(name, best_model, X_test, y_test)

        results.append(metrics)
        predictions[name] = y_pred
        probabilities[name] = y_prob

    results_df = pd.DataFrame(results).sort_values(by="F1-Score", ascending=False)
    return results_df, predictions, probabilities

    """
    Ploting a confusion matrix for each model.

    Confusion matrix helps answer:
    - How many normal records were classified correctly?
    - How many attacks were missed?
    - How many false alarms were raised?
    """
    
def plot_confusion_matrices(y_test, predictions):
    for name, y_pred in predictions.items():
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
        plt.title(f"Confusion Matrix - {name}")
        plt.show()


    """
    Ploting ROC curves for all models.

    ROC curve shows the tradeoff between:
    - True Positive Rate
    - False Positive Rate
    """
def plot_roc_curves(y_test, probabilities):
    plt.figure(figsize=(8, 6))
    for name, y_prob in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=name)

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.show()


def plot_precision_recall_curves(y_test, probabilities):
    plt.figure(figsize=(8, 6))
    for name, y_prob in probabilities.items():
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        plt.plot(recall, precision, label=name)

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend()
    plt.show()


def plot_feature_importance(model, feature_names, top_n=15):
    if not hasattr(model, "feature_importances_"):
        print("This model does not support built-in feature importance.")
        return

    importances = pd.Series(model.feature_importances_, index=feature_names)
    top_features = importances.sort_values(ascending=False).head(top_n)

    plt.figure(figsize=(10, 6))
    top_features.plot(kind="barh")
    plt.title(f"Top {top_n} Feature Importances")
    plt.gca().invert_yaxis()
    plt.show()


def plot_permutation_importance(model, X_test, y_test, feature_names, top_n=15):
    result = permutation_importance(
        model, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1
    )
    importances = pd.Series(result.importances_mean, index=feature_names)
    top_features = importances.sort_values(ascending=False).head(top_n)

    plt.figure(figsize=(10, 6))
    top_features.plot(kind="barh")
    plt.title(f"Top {top_n} Permutation Importances")
    plt.gca().invert_yaxis()
    plt.show()


def plot_learning_curve_for_model(model, X, y, title="Learning Curve"):
    train_sizes, train_scores, val_scores = learning_curve(
        model,
        X,
        y,
        cv=5,
        scoring="f1",
        n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 5)
    )

    train_mean = train_scores.mean(axis=1)
    val_mean = val_scores.mean(axis=1)

    plt.figure(figsize=(8, 6))
    plt.plot(train_sizes, train_mean, marker="o", label="Training F1")
    plt.plot(train_sizes, val_mean, marker="o", label="Validation F1")
    plt.title(title)
    plt.xlabel("Training Set Size")
    plt.ylabel("F1 Score")
    plt.legend()
    plt.show()