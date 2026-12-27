
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


INPUT_FILE = Path(
    "data/processed/eia_forecasting/eia_forecasting_dataset.parquet"
)

OUTPUT_DIR = Path(
    "reports/eia_machine_learning/gradient_boosting"
)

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
    {
        "max_iter": 200,
        "learning_rate": 0.05,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
    },
    {
        "max_iter": 300,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
    },
    {
        "max_iter": 200,
        "learning_rate": 0.10,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 30,
        "l2_regularization": 2.0,
    },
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
    prediction_frames = []
    selected_configs = []

    for benchmark in sorted(df["benchmark"].unique()):
        print(f"\n{'=' * 55}")
        print(f"TRAINING GRADIENT BOOSTING: {benchmark}")
        print("=" * 55)

        data = df[df["benchmark"] == benchmark].copy()

        train = data[data["dataset_split"] == "train"]
        validation = data[data["dataset_split"] == "validation"]
        test = data[data["dataset_split"] == "test"]

        X_train = train[FEATURES]
        y_train = train["target_price"]

        X_validation = validation[FEATURES]
        y_validation = validation["target_price"]

        X_test = test[FEATURES]
        y_test = test["target_price"]

        best_model = None
        best_config = None
        best_validation_mae = float("inf")

        for config in MODEL_CONFIGS:
            print(f"\nConfiguration: {config}")

            model = HistGradientBoostingRegressor(
                **config,
                random_state=42,
                early_stopping=False,
            )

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
                "model": "hist_gradient_boosting",
                "configuration": str(config),
                "split": "validation",
                **metrics,
            })

            if metrics["MAE"] < best_validation_mae:
                best_validation_mae = metrics["MAE"]
                best_model = model
                best_config = config

        # Final evaluation using the selected configuration.
        test_predictions = best_model.predict(X_test)

        test_metrics = calculate_metrics(
            y_test,
            test_predictions,
        )

        results.append({
            "benchmark": benchmark,
            "model": "hist_gradient_boosting",
            "configuration": str(best_config),
            "split": "test",
            **test_metrics,
        })

        # Naive benchmark on both validation and test.
        for split_name, split_data in [
            ("validation", validation),
            ("test", test),
        ]:
            naive_predictions = split_data["price_value"].to_numpy()

            naive_metrics = calculate_metrics(
                split_data["target_price"],
                naive_predictions,
            )

            results.append({
                "benchmark": benchmark,
                "model": "naive_baseline",
                "configuration": "last_observed_price",
                "split": split_name,
                **naive_metrics,
            })

        prediction_frames.append(pd.DataFrame({
            "benchmark": benchmark,
            "target_date": test["target_date"].to_numpy(),
            "actual_price": y_test.to_numpy(),
            "gradient_boosting_prediction": test_predictions,
            "naive_prediction": test["price_value"].to_numpy(),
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

    results_df = pd.DataFrame(results)
    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    results_df.to_csv(
        OUTPUT_DIR / "gradient_boosting_metrics.csv",
        index=False,
    )

    predictions_df.to_parquet(
        OUTPUT_DIR / "gradient_boosting_predictions.parquet",
        index=False,
    )

    pd.DataFrame(selected_configs).to_csv(
        OUTPUT_DIR / "selected_model_configurations.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("GRADIENT BOOSTING EXPERIMENT COMPLETED")
    print("=" * 60)

    print("\nVALIDATION AND TEST RESULTS")
    print(
        results_df.to_string(index=False)
    )

    print(f"\nOutputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
