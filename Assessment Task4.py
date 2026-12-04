from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.datasets import load_diabetes, make_classification
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

# Imbalanced binary classification data.
X, y = make_classification(
    n_samples=2000,
    n_features=20,
    n_informative=5,
    n_redundant=2,
    weights=[0.95, 0.05],
    flip_y=0,
    random_state=42,
)
X_train_validation, X_test, y_train_validation, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_validation, y_train, y_validation = train_test_split(
    X_train_validation,
    y_train_validation,
    test_size=0.25,
    random_state=42,
    stratify=y_train_validation,
)
print("Classification split sizes (train / validation / test):")
print(f"{len(y_train)} / {len(y_validation)} / {len(y_test)}")
print("Validation class counts:", dict(zip(*np.unique(y_validation, return_counts=True))))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Grid search for Random Forest over three parameters.
rf_pipeline = Pipeline(
    [
        (
            "classifier",
            RandomForestClassifier(
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=1,
            ),
        )
    ]
)
rf_search = GridSearchCV(
    rf_pipeline,
    {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 10, 20],
        "classifier__min_samples_leaf": [1, 2],
    },
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    refit=True,
)
rf_search.fit(X_train, y_train)
print("\nRandom Forest GridSearchCV best parameters:", rf_search.best_params_)
print(f"Random Forest GridSearchCV best ROC-AUC: {rf_search.best_score_:.4f}")
pd.DataFrame(rf_search.cv_results_).sort_values("rank_test_score").to_csv(
    OUTPUTS / "assessment_task4_random_forest_grid_results.csv", index=False
)

# Randomized XGBoost search with 15 sampled settings.
positive_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_pipeline = Pipeline(
    [
        (
            "classifier",
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=positive_weight,
                random_state=42,
                n_jobs=1,
                tree_method="hist",
            ),
        )
    ]
)
xgb_search = RandomizedSearchCV(
    xgb_pipeline,
    {
        "classifier__n_estimators": randint(80, 301),
        "classifier__max_depth": randint(2, 7),
        "classifier__learning_rate": uniform(0.03, 0.17),
        "classifier__subsample": uniform(0.70, 0.30),
        "classifier__colsample_bytree": uniform(0.70, 0.30),
        "classifier__min_child_weight": randint(1, 6),
    },
    n_iter=15,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    random_state=42,
    refit=True,
)
xgb_search.fit(X_train, y_train)
print("\nXGBoost RandomizedSearchCV best parameters:", xgb_search.best_params_)
print(f"XGBoost RandomizedSearchCV best ROC-AUC: {xgb_search.best_score_:.4f}")
pd.DataFrame(xgb_search.cv_results_).sort_values("rank_test_score").to_csv(
    OUTPUTS / "assessment_task4_xgboost_randomized_results.csv", index=False
)

# Fit all four classifiers on training data and score them on validation data.
models = {
    "Logistic Regression": Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced", max_iter=2000, random_state=42
                ),
            ),
        ]
    ),
    "Decision Tree": Pipeline(
        [
            (
                "classifier",
                DecisionTreeClassifier(
                    class_weight="balanced", max_depth=5, random_state=42
                ),
            )
        ]
    ),
    "Random Forest": rf_search.best_estimator_,
    "XGBoost": xgb_search.best_estimator_,
}

validation_rows = []
validation_probabilities = {}
for name, model in models.items():
    if name in ("Random Forest", "XGBoost"):
        # Search estimators were already fitted on X_train by refit=True.
        pass
    else:
        model.fit(X_train, y_train)

    predictions = model.predict(X_validation)
    probabilities = model.predict_proba(X_validation)[:, 1]
    validation_probabilities[name] = probabilities
    validation_rows.append(
        {
            "Model": name,
            "Accuracy": accuracy_score(y_validation, predictions),
            "Precision": precision_score(y_validation, predictions, zero_division=0),
            "Recall": recall_score(y_validation, predictions, zero_division=0),
            "F1": f1_score(y_validation, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_validation, probabilities),
        }
    )
    print(f"\n{name} validation confusion matrix (true rows, predicted columns)")
    print(confusion_matrix(y_validation, predictions, labels=[0, 1]))

validation_table = pd.DataFrame(validation_rows).sort_values(
    "ROC-AUC", ascending=False
)
validation_table.to_csv(OUTPUTS / "assessment_task4_validation_metrics.csv", index=False)
print("\nValidation metrics for every classifier")
print(
    validation_table.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1": "{:.4f}".format,
            "ROC-AUC": "{:.4f}".format,
        },
    )
)

print("\nWhy accuracy can mislead with imbalanced classes")
print("Accuracy counts all predictions together, so the majority class can dominate the score.")
print("A model may score highly while missing most minority-class examples.")
print("Precision, recall, F1, and the confusion matrix expose minority-class errors.")
print("Always check class counts and use metrics suited to the costs of each error.")

# Plot ROC curves for Logistic Regression, tuned Random Forest, and tuned XGBoost.
roc_models = ["Logistic Regression", "Random Forest", "XGBoost"]
fig, ax = plt.subplots(figsize=(8, 6))
for name in roc_models:
    probabilities = validation_probabilities[name]
    fpr, tpr, _ = roc_curve(y_validation, probabilities)
    score = roc_auc_score(y_validation, probabilities)
    ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={score:.3f})")
ax.plot([0, 1], [0, 1], "k--", label="Random")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate (Recall)")
ax.set_title("Validation ROC Curves")
ax.legend(loc="lower right")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUTPUTS / "assessment_task4_roc_curves.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Select the top validation ROC-AUC model and a validation threshold targeting at least 95% recall.
best_name = validation_table.iloc[0]["Model"]
best_model = models[best_name]
best_validation_prob = validation_probabilities[best_name]
precision_values, recall_values, thresholds = precision_recall_curve(
    y_validation, best_validation_prob
)
eligible = np.flatnonzero(recall_values[:-1] >= 0.95)
if eligible.size == 0:
    raise RuntimeError("No validation threshold reached 75% recall.")
threshold_index = eligible[np.argmax(precision_values[:-1][eligible])]
selected_threshold = float(thresholds[threshold_index])
print(f"\nBest model by validation ROC-AUC: {best_name}")
print(f"Validation ROC-AUC: {validation_table.iloc[0]['ROC-AUC']:.4f}")
print(f"Selected threshold (validation recall >= 95%): {selected_threshold:.4f}")
print(f"Validation precision at selected threshold: {precision_values[threshold_index]:.4f}")
print(f"Validation recall at selected threshold: {recall_values[threshold_index]:.4f}")

# Evaluate only the selected classifier once on the held-out test set.
test_probabilities = best_model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= selected_threshold).astype(int)
print("\nFinal test evaluation for selected model")
print(f"Model: {best_name}")
print(f"Threshold: {selected_threshold:.4f}")
print(f"Accuracy: {accuracy_score(y_test, test_predictions):.4f}")
print(f"Precision: {precision_score(y_test, test_predictions, zero_division=0):.4f}")
print(f"Recall: {recall_score(y_test, test_predictions, zero_division=0):.4f}")
print(f"F1: {f1_score(y_test, test_predictions, zero_division=0):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, test_probabilities):.4f}")
print("Confusion matrix (true rows, predicted columns):")
print(confusion_matrix(y_test, test_predictions, labels=[0, 1]))

# Regression model and mean baseline on a separate built-in numeric dataset.
diabetes = load_diabetes()
X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    diabetes.data, diabetes.target, test_size=0.20, random_state=42
)
regression_models = {
    "Linear Regression": LinearRegression(),
    "Mean Baseline": DummyRegressor(strategy="mean"),
}
regression_rows = []
for name, model in regression_models.items():
    model.fit(X_reg_train, y_reg_train)
    prediction = model.predict(X_reg_test)
    regression_rows.append(
        {
            "Model": name,
            "MAE": mean_absolute_error(y_reg_test, prediction),
            "RMSE": np.sqrt(mean_squared_error(y_reg_test, prediction)),
            "R-squared": r2_score(y_reg_test, prediction),
        }
    )
regression_table = pd.DataFrame(regression_rows)
regression_table.to_csv(OUTPUTS / "assessment_task4_regression_metrics.csv", index=False)
print("\nRegression metrics vs mean baseline")
print(
    regression_table.to_string(
        index=False,
        formatters={
            "MAE": "{:.4f}".format,
            "RMSE": "{:.4f}".format,
            "R-squared": "{:.4f}".format,
        },
    )
)

print("\nSaved validation, search, and regression tables plus ROC chart to:", OUTPUTS)

