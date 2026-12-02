
import os
import sys
import joblib
import pandas as pd

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)

# Add project root to Python path
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, BASE_DIR)

from config import DATASET_PATH, MODEL_PATH, FEATURES, TARGET, EOL_THRESHOLD


def main():

    print("Loading battery dataset...")

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            "Processed dataset not found. Run data_preprocessing.py first."
        )

    df = pd.read_csv(DATASET_PATH)

    # Use only healthy battery records
    df = df[df["SOH"] >= EOL_THRESHOLD].copy()

    X = df[FEATURES]
    y = df[TARGET]
    groups = df["battery_id"]

    logo = LeaveOneGroupOut()

    # Machine learning models
    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            random_state=42
        )
    }

    results = []
    battery_results = []

    # ---------------------------------------
    # BASELINE EVALUATION
    # ---------------------------------------

    baseline_actual = []
    baseline_predicted = []

    print("\nEvaluating: Baseline")

    for train_index, test_index in logo.split(X, y, groups):

        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        baseline_value = y_train.mean()

        predictions = [baseline_value] * len(y_test)

        baseline_actual.extend(y_test.tolist())
        baseline_predicted.extend(predictions)

        battery_results.append({
            "Model": "Baseline",
            "Battery": groups.iloc[test_index].iloc[0],
            "MAE": mean_absolute_error(y_test, predictions)
        })

    baseline_mae = mean_absolute_error(
        baseline_actual, baseline_predicted
    )

    baseline_rmse = mean_squared_error(
        baseline_actual, baseline_predicted
    ) ** 0.5

    baseline_r2 = r2_score(
        baseline_actual, baseline_predicted
    )

    results.append({
        "Model": "Baseline",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "R2": baseline_r2
    })

    # ---------------------------------------
    # MODEL EVALUATION
    # ---------------------------------------

    for model_name, model in models.items():

        print("\nEvaluating:", model_name)

        actual_values = []
        predicted_values = []

        for train_index, test_index in logo.split(X, y, groups):

            X_train = X.iloc[train_index]
            X_test = X.iloc[test_index]

            y_train = y.iloc[train_index]
            y_test = y.iloc[test_index]

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            actual_values.extend(y_test.tolist())
            predicted_values.extend(predictions.tolist())

            battery_mae = mean_absolute_error(
                y_test, predictions
            )

            battery_results.append({
                "Model": model_name,
                "Battery": groups.iloc[test_index].iloc[0],
                "MAE": battery_mae
            })

        mae = mean_absolute_error(
            actual_values, predicted_values
        )

        rmse = mean_squared_error(
            actual_values, predicted_values
        ) ** 0.5

        r2 = r2_score(
            actual_values, predicted_values
        )

        results.append({
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

    # ---------------------------------------
    # DISPLAY RESULTS
    # ---------------------------------------

    results_df = pd.DataFrame(results)

    battery_results_df = pd.DataFrame(battery_results)

    print("\n" + "=" * 60)
    print("BATTERY-WISE MODEL EVALUATION")
    print("=" * 60)

    print(
        battery_results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.sort_values("MAE").to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # ---------------------------------------
    # SELECT BEST MODEL
    # ---------------------------------------

    model_results = results_df[
        results_df["Model"] != "Baseline"
    ]

    best_model_name = model_results.sort_values(
        "MAE"
    ).iloc[0]["Model"]

    print("\nBest model by MAE:", best_model_name)

    # Train selected model using all eligible records
    final_model = models[best_model_name]

    final_model.fit(X, y)

    # Save model and metadata
    model_bundle = {
        "model": final_model,
        "features": FEATURES,
        "model_name": best_model_name,
        "eol_threshold": EOL_THRESHOLD
    }

    joblib.dump(model_bundle, MODEL_PATH)

    print("\nModel saved successfully!")
    print("Model path:", MODEL_PATH)


if __name__ == "__main__":
    main()
