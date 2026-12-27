
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


INPUT_FILE = Path(
    "data/processed/eia_forecasting/eia_forecasting_dataset.parquet"
)

OUTPUT_DIR = Path("reports/eia_machine_learning/random_forest")

FEATURES = [
    "price_value",
    "price_lag_1",
    "price_lag_2",
    "price_lag_3",
    "price_lag_5",
    "price_lag_10",
    "price_lag_20",
    "price_mean_5",
    "price_mean_10",
    "price_mean_20",
    "price_mean_30",
    "price_std_5",
    "price_std_10",
    "price_std_20",
    "price_std_30",
    "year",
    "month",
    "quarter",
    "day_of_week",
]

MODEL_CONFIGS = [
    {"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 5},
    {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 5},
    {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 5},
]


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
    }


def main():
    print("Loading forecasting dataset...")
    df = pd.read_parquet(INPUT_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    prediction_records = []
    selected_configs = []

    for benchmark in sorted(df["benchmark"].unique()):
        print(f"\n{'=' * 55}")
        print(f"TRAINING RANDOM FOREST: {benchmark}")
        print("=" * 55)

        benchmark_df = df[
            df["benchmark"] == benchmark
        ].copy()

        train = benchmark_df[
            benchmark_df["dataset_split"] == "train"
        ].copy()

        validation = benchmark_df[
            benchmark_df["dataset_split"] == "validation"
        ].copy()

        test = benchmark_df[
            benchmark_df["dataset_split"] == "test"
        ].copy()

        X_train = train[FEATURES]
        y_train = train["target_price"]

        X_validation = validation[FEATURES]
        y_validation = validation["target_price"]

        X_test = test[FEATURES]
        y_test = test["target_price"]

        best_model = None
        best_config = None
        best_validation_mae = float("inf")

        # Model selection uses validation data only.
        for config in MODEL_CONFIGS:
            model = RandomForestRegressor(
                **config,
                random_state=42,
                n_jobs=-1,
            )

            print(f"\nTesting configuration: {config}")

            model.fit(X_train, y_train)

            validation_predictions = model.predict(X_validation)

            metrics = calculate_metrics(
                y_validation,
                validation_predictions,
            )

            print(
                f"Validation MAE: {metrics['MAE']:.4f} | "
                f"RMSE: {metrics['RMSE']:.4f}"
            )

            results.append({
                "benchmark": benchmark,
                "model": "random_forest",
                "configuration": str(config),
                "split": "validation",
                **metrics,
            })

            if metrics["MAE"] < best_validation_mae:
                best_validation_mae = metrics["MAE"]
                best_model = model
                best_config = config

        # Evaluate the selected model on test data once.
        test_predictions = best_model.predict(X_test)

        test_metrics = calculate_metrics(
            y_test,
            test_predictions,
        )

        results.append({
            "benchmark": benchmark,
            "model": "random_forest",
            "configuration": str(best_config),
            "split": "test",
            **test_metrics,
        })

        # Naive benchmark for direct comparison.
        naive_predictions = test["price_value"].to_numpy()

        naive_metrics = calculate_metrics(
            y_test,
            naive_predictions,
        )

        results.append({
            "benchmark": benchmark,
            "model": "naive_baseline",
            "configuration": "last_observed_price",
            "split": "test",
            **naive_metrics,
        })

        prediction_records.append(pd.DataFrame({
            "benchmark": benchmark,
            "target_date": test["target_date"].to_numpy(),
            "actual_price": y_test.to_numpy(),
            "random_forest_prediction": test_predictions,
            "naive_prediction": naive_predictions,
        }))

        selected_configs.append({
            "benchmark": benchmark,
            "best_configuration": str(best_config),
            "validation_mae": best_validation_mae,
        })

        print("\nSELECTED MODEL")
        print(f"Configuration: {best_config}")
        print(f"Test MAE: {test_metrics['MAE']:.4f}")
        print(f"Test RMSE: {test_metrics['RMSE']:.4f}")

        print("\nNAIVE BASELINE")
        print(f"Test MAE: {naive_metrics['MAE']:.4f}")
        print(f"Test RMSE: {naive_metrics['RMSE']:.4f}")

        # Feature importance for interpretation.
        importance = pd.DataFrame({
            "feature": FEATURES,
            "importance": best_model.feature_importances_,
        }).sort_values(
            "importance",
            ascending=False,
        )

        importance.to_csv(
            OUTPUT_DIR / f"{benchmark.lower()}_feature_importance.csv",
            index=False,
        )

    results_df = pd.DataFrame(results)
    predictions_df = pd.concat(
        prediction_records,
        ignore_index=True,
    )

    results_df.to_csv(
        OUTPUT_DIR / "random_forest_metrics.csv",
        index=False,
    )

    predictions_df.to_parquet(
        OUTPUT_DIR / "random_forest_predictions.parquet",
        index=False,
    )

    pd.DataFrame(selected_configs).to_csv(
        OUTPUT_DIR / "selected_model_configurations.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("RANDOM FOREST EXPERIMENT COMPLETED")
    print("=" * 60)

    print("\nFINAL RESULTS")
    print(results_df.to_string(index=False))

    print(f"\nOutputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
