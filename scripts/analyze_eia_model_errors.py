
from pathlib import Path

import numpy as np
import pandas as pd


BASELINE_FILE = Path(
    "reports/eia_baselines/baseline_predictions.parquet"
)

RF_FILE = Path(
    "reports/eia_machine_learning/random_forest/random_forest_predictions.parquet"
)

GB_FILE = Path(
    "reports/eia_machine_learning/gradient_boosting/gradient_boosting_predictions.parquet"
)

OUTPUT_DIR = Path("reports/eia_model_error_analysis")


def load_predictions():
    baseline = pd.read_parquet(BASELINE_FILE)

    baseline = baseline[
        (baseline["dataset_split"] == "test")
        & (baseline["baseline_model"] == "naive")
    ].copy()

    baseline = baseline.rename(columns={
        "target_price": "actual_price",
        "prediction": "naive_prediction",
    })

    baseline = baseline[
        ["benchmark", "target_date", "actual_price", "naive_prediction"]
    ]

    rf = pd.read_parquet(RF_FILE)

    rf = rf.rename(columns={
        "random_forest_prediction": "random_forest_prediction",
    })

    rf = rf[
        ["benchmark", "target_date", "actual_price",
         "random_forest_prediction"]
    ]

    gb = pd.read_parquet(GB_FILE)

    gb = gb[
        ["benchmark", "target_date", "actual_price",
         "gradient_boosting_prediction"]
    ]

    # Merge predictions by benchmark and forecast target date.
    result = baseline.merge(
        rf[["benchmark", "target_date", "random_forest_prediction"]],
        on=["benchmark", "target_date"],
        how="inner",
        validate="one_to_one",
    )

    result = result.merge(
        gb[["benchmark", "target_date",
            "gradient_boosting_prediction"]],
        on=["benchmark", "target_date"],
        how="inner",
        validate="one_to_one",
    )

    result["target_date"] = pd.to_datetime(result["target_date"])
    result["year"] = result["target_date"].dt.year

    return result


def calculate_metrics(group, prediction_column):
    actual = group["actual_price"].to_numpy(dtype=float)
    predicted = group[prediction_column].to_numpy(dtype=float)

    errors = actual - predicted

    return {
        "observations": len(group),
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "mean_error": np.mean(errors),
    }


def main():
    print("Loading model predictions...")

    df = load_predictions()

    print(f"Matched test observations: {len(df):,}")

    models = {
        "naive": "naive_prediction",
        "random_forest": "random_forest_prediction",
        "gradient_boosting": "gradient_boosting_prediction",
    }

    annual_results = []
    overall_results = []

    for benchmark in sorted(df["benchmark"].unique()):
        benchmark_df = df[df["benchmark"] == benchmark].copy()

        print(f"\nAnalyzing {benchmark}...")

        # Overall test performance.
        for model_name, prediction_column in models.items():
            metrics = calculate_metrics(
                benchmark_df,
                prediction_column,
            )

            overall_results.append({
                "benchmark": benchmark,
                "model": model_name,
                **metrics,
            })

        # Performance by calendar year.
        for year, year_df in benchmark_df.groupby("year"):
            for model_name, prediction_column in models.items():
                metrics = calculate_metrics(
                    year_df,
                    prediction_column,
                )

                annual_results.append({
                    "benchmark": benchmark,
                    "year": year,
                    "model": model_name,
                    **metrics,
                })

    annual_df = pd.DataFrame(annual_results)
    overall_df = pd.DataFrame(overall_results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    annual_df.to_csv(
        OUTPUT_DIR / "annual_model_performance.csv",
        index=False,
    )

    overall_df.to_csv(
        OUTPUT_DIR / "overall_model_performance.csv",
        index=False,
    )

    # Calculate ML improvement or deterioration against naive MAE.
    comparison = annual_df.pivot(
        index=["benchmark", "year"],
        columns="model",
        values="MAE",
    ).reset_index()

    for model in ["random_forest", "gradient_boosting"]:
        comparison[f"{model}_mae_change_pct"] = (
            (comparison[model] - comparison["naive"])
            / comparison["naive"]
        ) * 100

    comparison.to_csv(
        OUTPUT_DIR / "annual_ml_vs_naive.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("EIA MODEL ERROR ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nOVERALL TEST PERFORMANCE")
    print(overall_df.round(4).to_string(index=False))

    print("\nANNUAL ML PERFORMANCE RELATIVE TO NAIVE")
    print(comparison.round(2).to_string(index=False))

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
