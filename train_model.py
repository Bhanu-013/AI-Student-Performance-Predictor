"""
train_model.py
--------------
Trains and evaluates regression models on the student performance dataset
and saves the best-performing Scikit-learn Pipeline as `model.pkl`.

Key ML best practices followed:
1. Only genuine input features are used (no target or derived labels in X).
2. Train/test split is performed BEFORE any feature scaling.
3. StandardScaler is wrapped inside a Scikit-learn Pipeline so scaling
   statistics are learned strictly from training data (no data leakage).
"""

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student_data.csv"
MODEL_PATH = BASE_DIR / "model.pkl"

FEATURE_COLUMNS = [
    "attendance_percentage",
    "internal_marks",
    "assignment_marks",
    "previous_gpa",
    "study_hours_per_day",
]
TARGET_COLUMN = "final_marks"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def categorize_performance(score: float) -> str:
    """Categorize predicted or actual final marks (0-100) into performance tiers."""
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 50:
        return "Average"
    return "Needs Improvement"


def load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the student dataset CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Please make sure student_data.csv exists."
        )

    df = pd.read_csv(csv_path)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    # Drop rows with missing feature or target values if any exist
    cleaned_df = df.dropna(subset=required_columns).copy()
    if cleaned_df.empty:
        raise ValueError("Dataset contains no valid rows after removing missing values.")

    return cleaned_df


def build_candidate_models() -> dict[str, Pipeline]:
    """Create candidate regression pipelines with scaling inside each pipeline."""
    return {
        "Linear Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", LinearRegression()),
            ]
        ),
        "Ridge Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=1.0)),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=150,
                        max_depth=10,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def train_and_evaluate(df: pd.DataFrame):
    """
    Split data into train/test sets, train candidate regression models,
    evaluate on the held-out test set, and return the best pipeline.
    """
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Split BEFORE any preprocessing or model fitting to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    candidates = build_candidate_models()
    evaluation_rows = []
    trained_pipelines = {}

    for model_name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

        evaluation_rows.append(
            {
                "Model": model_name,
                "R2_Score": round(r2, 4),
                "MAE": round(mae, 2),
                "RMSE": round(rmse, 2),
            }
        )
        trained_pipelines[model_name] = pipeline

    results_df = pd.DataFrame(evaluation_rows).sort_values(
        by=["R2_Score", "RMSE"], ascending=[False, True]
    ).reset_index(drop=True)

    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = trained_pipelines[best_model_name]

    return {
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "results_df": results_df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def save_model(model: Pipeline, model_path: Path = MODEL_PATH) -> None:
    """Save the trained Scikit-learn Pipeline to disk as a pickle file."""
    with open(model_path, "wb") as file:
        pickle.dump(model, file)


def main() -> None:
    print("=== AI Student Performance Predictor: Model Training ===")
    df = load_dataset(DATA_PATH)
    print(f"Loaded dataset: {len(df)} student records")

    output = train_and_evaluate(df)
    print(
        f"Train/Test Split: {len(output['X_train'])} train samples, "
        f"{len(output['X_test'])} test samples"
    )
    print("\nModel Evaluation on Held-Out Test Set:")
    print(output["results_df"].to_string(index=False))

    best_name = output["best_model_name"]
    best_pipeline = output["best_pipeline"]
    save_model(best_pipeline, MODEL_PATH)
    print(f"\nSaved best model ({best_name}) to '{MODEL_PATH.name}'.")


if __name__ == "__main__":
    main()
