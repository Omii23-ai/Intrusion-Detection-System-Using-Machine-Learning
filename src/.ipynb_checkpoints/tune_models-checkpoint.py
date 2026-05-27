# src/tune_models.py

"""
This file handles:
- model definitions
- cross-validation
- hyperparameter tuning using GridSearchCV

Why this matters:
- Different models have different settings (hyperparameters).
- Tuning helps us find the best settings instead of guessing.
"""
import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from config import RANDOM_STATE, CV_FOLDS, SCORING


def get_model_grids():
    """
    Define the models and the hyperparameter grids to search.

    Returns
    -------
    model_grids : dict
        Dictionary containing:
        - a model object
        - a parameter grid for GridSearchCV

    Why:
    - This keeps all tuning options in one place.
    """
    model_grids = {
        "Logistic Regression": {
            "model": LogisticRegression(
                random_state=RANDOM_STATE,
                max_iter=3000,
                class_weight="balanced"
            ),
            "params": {
                "C": [0.1, 1, 10],
                "solver": ["liblinear", "lbfgs"]
            }
        },
        "Decision Tree": {
            "model": DecisionTreeClassifier(
                random_state=RANDOM_STATE,
                class_weight="balanced"
            ),
            "params": {
                "max_depth": [5, 10, 15, None],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2, 4]
            }
        },
        "Random Forest": {
            "model": RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=-1,
                class_weight="balanced"
            ),
            "params": {
                "n_estimators": [100, 200],
                "max_depth": [10, 20, None],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2]
            }
        }
    }
    return model_grids


def cross_validate_model(model, X, y, scoring=SCORING, cv=CV_FOLDS):
    """
    Perform cross-validation for a single model.

    Cross-validation splits the training data into folds.
    The model trains on some folds and validates on the others.

    This helps estimate how well the model may generalize.
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    return scores


def tune_single_model(name, model, params, X, y, scoring=SCORING, cv=CV_FOLDS):
    """
    Tune one model using GridSearchCV.

    Parameters
    ----------
    name : str
        Friendly model name for printing.
    model : estimator
        The machine learning model.
    params : dict
        Hyperparameter search space.
    X, y
        Training data.
    scoring : str
        Metric used to choose the best parameters.
    cv : int
        Number of folds for cross-validation.

    Returns
    -------
    grid_search : GridSearchCV object
        Contains the best estimator and the full tuning results.
    """
    print(f"\nTuning {name}...")
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=params,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X, y)

    print(f"Best parameters for {name}: {grid_search.best_params_}")
    print(f"Best CV {scoring} for {name}: {grid_search.best_score_:.4f}")

    return grid_search


def tune_all_models(X_train, y_train, X_train_scaled):
    """
    Tune all models and return both the tuned models and summary CV results.

    Important detail:
    - Logistic Regression uses scaled features.
    - Tree-based models use the unscaled features.

    Returns
    -------
    tuned_models : dict
        GridSearchCV object for each model.
    cv_results_df : pandas.DataFrame
        Summary of average CV scores for each model.
    """
    model_grids = get_model_grids()

    tuned_models = {}
    cv_results = []

    for name, config in model_grids.items():
        X_data = X_train_scaled if name == "Logistic Regression" else X_train

        cv_scores = cross_validate_model(config["model"], X_data, y_train)

        cv_results.append({
            "Model": name,
            "CV Mean F1": cv_scores.mean(),
            "CV Std F1": cv_scores.std()
        })

        tuned_model = tune_single_model(
            name=name,
            model=config["model"],
            params=config["params"],
            X=X_data,
            y=y_train
        )
        tuned_models[name] = tuned_model

    cv_results_df = pd.DataFrame(cv_results).sort_values(by="CV Mean F1", ascending=False)
    return tuned_models, cv_results_df