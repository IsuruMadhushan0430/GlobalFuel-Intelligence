
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


INPUT_FILE = Path(
    "data/processed/eia_forecasting/eia_forecasting_dataset.parquet"
)

OUTPUT_DIR = Path("reports/eia_statistical_baselines")


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return {
        "observations": len(actual),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
    }


def main():
    print("Loading forecasting dataset...")
    df = pd.read_parquet(INPUT_FILE)

    results = []
    prediction_frames = []

    for benchmark in sorted(df["benchmark"].unique()):
        data = df[df["benchmark"] == benchmark].copy()

        train = data[data["dataset_split"] == "train"]
        validation = data[data["dataset_split"] == "validation"]
        test = data[data["dataset_split"] == "test"]

        # Estimate drift exclusively from training observations.
        train_prices = train.sort_values("observation_date")[
            "price_value"
        ].astype(float)

        average_drift = train_prices.diff().mean()

        print(f"\n{'=' * 55}")
        print(f"STATISTICAL BASELINES: {benchmark}")
        print("=" * 55)
        print(f"Training average price change: {average_drift:.6f}")

        for split_name, split_data in [
            ("validation", validation),
            ("test", test),
        ]:
            predictions = {
                "naive": split_data["price_value"],
                "seasonal_naive_5": split_data["price_lag_4"],
                "seasonal_naive_20": split_data["price_lag_19"],
                "drift": split_data["price_value"] + average_drift,
            }

            for model_name, predicted in predictions.items():
                metrics = calculate_metrics(
                    split_data["target_price"],
                    predicted,
                )

                results.append({
                    "benchmark": benchmark,
                    "split": split_name,
                    "model": model_name,
                    **metrics,
                })

                if split_name == "test":
                    prediction_frames.append(pd.DataFrame({
                        "benchmark": benchmark,
                        "target_date": split_data["target_date"].to_numpy(),
                        "actual_price": split_data["target_price"].to_numpy(),
                        "model": model_name,
                        "prediction": np.asarray(predicted),
                    }))

                print(
                    f"{model_name:22s} | {split_name:10s} | "
                    f"MAE: {metrics['MAE']:.4f} | "
                    f"RMSE: {metrics['RMSE']:.4f}"
                )

    results_df = pd.DataFrame(results)
    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        OUTPUT_DIR / "statistical_baseline_metrics.csv",
        index=False,
    )

    predictions_df.to_parquet(
        OUTPUT_DIR / "statistical_baseline_predictions.parquet",
        index=False,
    )

    print("\n" + "=" * 60)
    print("STATISTICAL BASELINE EVALUATION COMPLETED")
    print("=" * 60)

    print("\nTEST PERFORMANCE")
    print(
        results_df[results_df["split"] == "test"]
        .sort_values(["benchmark", "MAE"])
        .to_string(index=False)
    )

    print(f"\nOutputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
