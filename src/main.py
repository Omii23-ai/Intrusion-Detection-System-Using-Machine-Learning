# src/main.py

"""
This is the main script that runs the entire intrusion detection project.

It performs the full workflow:
1. load data
2. inspect data
3. preprocess data
4. select features
5. apply SMOTE (optional)
6. tune models
7. evaluate models
8. save results and artifacts
9. generate plots

If you want to run the full project without using the notebook,
this is the file you execute.
"""
import os
from imblearn.over_sampling import SMOTE

from data_loader import load_data, basic_data_check
from preprocess import preprocess_pipeline
from feature_selection import select_important_features
from tune_models import tune_all_models
from evaluate import (
    evaluate_all_models,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_precision_recall_curves,
    plot_feature_importance,
    plot_permutation_importance,
    plot_learning_curve_for_model,
)
from utils import create_directory, save_object, save_results
from config import MODEL_DIR, USE_SMOTE, RANDOM_STATE


def main():
    train_path = "data/KDDTrain+.txt"
    test_path = "data/KDDTest+.txt"

    create_directory(MODEL_DIR)

    # Load
    train_df, test_df = load_data(train_path, test_path)

    # Inspect
    basic_data_check(train_df, "Training Data")
    basic_data_check(test_df, "Testing Data")

    # Preprocess
    X_train, y_train, X_test, y_test, X_train_scaled, X_test_scaled, scaler = preprocess_pipeline(train_df, test_df)

    # Feature selection
    X_train_selected, X_test_selected, selected_features, feature_ranking = select_important_features(
        X_train, y_train, X_test
    )

    # Re-scale selected features for Logistic Regression
    from sklearn.preprocessing import StandardScaler
    selected_scaler = StandardScaler()
    X_train_selected_scaled = selected_scaler.fit_transform(X_train_selected)
    X_test_selected_scaled = selected_scaler.transform(X_test_selected)

    # Optional SMOTE
    if USE_SMOTE:
        print("\nApplying SMOTE to training data...")
        smote = SMOTE(random_state=RANDOM_STATE)

        X_train_selected_resampled, y_train_resampled = smote.fit_resample(X_train_selected, y_train)
        X_train_selected_scaled_resampled, y_train_scaled_resampled = smote.fit_resample(
            X_train_selected_scaled, y_train
        )
    else:
        X_train_selected_resampled, y_train_resampled = X_train_selected, y_train
        X_train_selected_scaled_resampled, y_train_scaled_resampled = X_train_selected_scaled, y_train

    # Tune
    tuned_models, cv_results_df = tune_all_models(
        X_train_selected_resampled,
        y_train_resampled,
        X_train_selected_scaled_resampled
    )

    print("\nCross-Validation Results:")
    print(cv_results_df)

    # Test data map
    X_test_dict = {
        "Logistic Regression": X_test_selected_scaled,
        "Decision Tree": X_test_selected,
        "Random Forest": X_test_selected,
    }

    # Evaluate
    results_df, predictions, probabilities = evaluate_all_models(
        tuned_models, X_test_dict, y_test
    )

    print("\nFinal Test Results:")
    print(results_df)

    # Save results
    save_results(results_df, os.path.join(MODEL_DIR, "results.csv"))

    # Best model
    best_model_name = results_df.iloc[0]["Model"]
    best_model = tuned_models[best_model_name].best_estimator_

    print(f"\nBest model selected: {best_model_name}")

    # Save artifacts
    metadata = {
        "best_model_name": best_model_name,
        "needs_scaling": best_model_name == "Logistic Regression",
        "selected_feature_count": len(selected_features)
    }

    save_object(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
    save_object(selected_scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    save_object(selected_features, os.path.join(MODEL_DIR, "selected_features.pkl"))
    save_object(metadata, os.path.join(MODEL_DIR, "metadata.pkl"))

    # Plots
    plot_confusion_matrices(y_test, predictions)
    plot_roc_curves(y_test, probabilities)
    plot_precision_recall_curves(y_test, probabilities)

    # Importance
    if best_model_name in ["Decision Tree", "Random Forest"]:
        plot_feature_importance(best_model, X_train_selected.columns, top_n=15)
        plot_permutation_importance(best_model, X_test_selected, y_test, X_train_selected.columns, top_n=15)
        plot_learning_curve_for_model(
            best_model, X_train_selected_resampled, y_train_resampled, title=f"Learning Curve - {best_model_name}"
        )
    else:
        plot_permutation_importance(best_model, X_test_selected_scaled, y_test, X_train_selected.columns, top_n=15)
        plot_learning_curve_for_model(
            best_model,
            X_train_selected_scaled_resampled,
            y_train_scaled_resampled,
            title=f"Learning Curve - {best_model_name}"
        )


if __name__ == "__main__":
    main()