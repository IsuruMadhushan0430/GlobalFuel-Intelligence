
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_FILE = Path(
    "data/processed/eia_forecasting/eia_forecasting_dataset.parquet"
)

OUTPUT_DIR = Path("reports/eia_baselines")

BASELINES = {
    "naive": None,
    "moving_average_5": "price_mean_5",
    "moving_average_10": "price_mean_10",
    "moving_average_20": "price_mean_20",
}


def calculate_metrics(group):
    actual = group["target_price"].to_numpy(dtype=float)
    predicted = group["prediction"].to_numpy(dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    # Compare predicted and actual direction from the current price.
    current = group["price_value"].to_numpy(dtype=float)

    actual_direction = np.sign(actual - current)
    predicted_direction = np.sign(predicted - current)

    directional_accuracy = np.mean(
        actual_direction == predicted_direction
    ) * 100

    return {
        "observations": len(group),
        "MAE": mae,
        "RMSE": rmse,
        "directional_accuracy_pct": directional_accuracy,
    }


def main():
    print("Loading forecasting dataset...")

    df = pd.read_parquet(INPUT_FILE)

    print(f"Loaded {len(df):,} samples.")

    results = []
    prediction_frames = []

    for benchmark in sorted(df["benchmark"].unique()):
        benchmark_df = df[
            df["benchmark"] == benchmark
        ].copy()

        print(f"\nEvaluating {benchmark}...")

        for model_name, feature_column in BASELINES.items():

            for split in ["validation", "test"]:

                subset = benchmark_df[
                    benchmark_df["dataset_split"] == split
                ].copy()

                if model_name == "naive":
                    subset["prediction"] = subset["price_value"]
                else:
                    subset["prediction"] = subset[feature_column]

                subset["baseline_model"] = model_name

                metrics = calculate_metrics(subset)

                results.append({
                    "benchmark": benchmark,
                    "split": split,
                    "model": model_name,
                    **metrics,
                })

                prediction_frames.append(
                    subset[
                        [
                            "benchmark",
                            "observation_date",
                            "target_date",
                            "dataset_split",
                            "baseline_model",
                            "price_value",
                            "target_price",
                            "prediction",
                        ]
                    ]
                )

                print(
                    f"{model_name:20s} | "
                    f"{split:10s} | "
                    f"MAE: {metrics['MAE']:.4f} | "
                    f"RMSE: {metrics['RMSE']:.4f} | "
                    f"Direction: "
                    f"{metrics['directional_accuracy_pct']:.2f}%"
                )

    metrics_df = pd.DataFrame(results)
    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df.to_csv(
        OUTPUT_DIR / "baseline_metrics.csv",
        index=False,
    )

    predictions_df.to_parquet(
        OUTPUT_DIR / "baseline_predictions.parquet",
        index=False,
    )

    print("\n" + "=" * 60)
    print("EIA BASELINE EVALUATION COMPLETED")
    print("=" * 60)

    print("\nTEST PERFORMANCE")
    print(
        metrics_df[
            metrics_df["split"] == "test"
        ].sort_values(
            ["benchmark", "MAE"]
        ).to_string(index=False)
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
