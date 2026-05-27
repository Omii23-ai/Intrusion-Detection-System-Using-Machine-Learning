# src/feature_selection.py

"""
This file handles feature selection.

Why feature selection is useful:
- It reduces noise by keeping only the most informative features.
- It can improve model performance.
- It makes the final model easier to interpret.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from config import RANDOM_STATE, SELECT_TOP_K_FEATURES



def select_important_features(X_train, y_train, X_test, top_k=SELECT_TOP_K_FEATURES):
    """
    Select the top_k most important features using a Random Forest model.

    Parameters
    ----------
    X_train : pandas.DataFrame
        Training features.
    y_train : pandas.Series
        Training labels.
    X_test : pandas.DataFrame
        Testing features.
    top_k : int
        Number of features to keep.

    Returns
    -------
    X_train_selected : pandas.DataFrame
        Training data with only the selected features.
    X_test_selected : pandas.DataFrame
        Testing data with only the selected features.
    selected_features : list
        Names of the chosen features.
    feature_ranking : pandas.Series
        All features ranked by importance.

    Notes
    -----
    - Random Forest provides feature_importances_ after training.
    - We sort those scores and keep only the most important features.
    """   
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced"
    )

    #Training the Random Forest only for measuring feature importance.
    rf.fit(X_train, y_train)

    #Converting the feature importance array into a labeled pandas Series.
    importances = pd.Series(rf.feature_importances_, index=X_train.columns)

    #Keeping the names of the top_k most important features.
    selected_features = importances.sort_values(ascending=False).head(top_k).index.tolist()

    #Reducing both training and testing data to those selected features.
    X_train_selected = X_train[selected_features].copy()
    X_test_selected = X_test[selected_features].copy()

    return X_train_selected, X_test_selected, selected_features, importances.sort_values(ascending=False)