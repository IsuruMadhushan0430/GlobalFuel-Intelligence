
from pathlib import Path

import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore", category=FutureWarning)

INPUT_FILE = Path("data/processed/eia_daily_crude_spot_prices.parquet")
OUTPUT_DIR = Path("reports/eia_machine_learning/var")

CANDIDATE_LAGS = [1, 2, 3, 5, 10]
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

BENCHMARKS = ["Brent", "WTI"]


def find_column(df, candidates, description):
    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Could not identify {description} column. "
        f"Available columns: {list(df.columns)}"
    )


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
    }


def fit_var(differences, lag):
    model = VAR(differences)
    return model.fit(lag, trend="c")


def rolling_var_forecast(fitted_model, initial_history, actual_differences, lag):
    history = list(np.asarray(initial_history, dtype=float))
    forecasts = []

    for actual_difference in np.asarray(actual_differences, dtype=float):
        recent_history = np.asarray(history[-lag:], dtype=float)

        forecast = fitted_model.forecast(
            y=recent_history,
            steps=1
        )[0]

        forecasts.append(forecast)

        # Add the actual observed change after making the forecast.
        history.append(actual_difference)

    return np.asarray(forecasts)


def main():
    print("Loading EIA crude price dataset...")

    df = pd.read_parquet(INPUT_FILE)

    date_col = find_column(
        df,
        ["observation_date", "period", "date"],
        "date"
    )

    benchmark_col = find_column(
        df,
        ["benchmark", "series_name", "product_name"],
        "benchmark"
    )

    price_col = find_column(
        df,
        ["price", "price_value", "value", "price_usd_per_barrel"],
        "price"
    )

    df[date_col] = pd.to_datetime(df[date_col])

    df[benchmark_col] = df[benchmark_col].astype(str)

    df = df[
        df[benchmark_col].isin(BENCHMARKS)
    ].copy()

    df = df[
        [date_col, benchmark_col, price_col]
    ].rename(
        columns={
            date_col: "date",
            benchmark_col: "benchmark",
            price_col: "price",
        }
    )

    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["date", "price"])

    if df.duplicated(["date", "benchmark"]).any():
        raise ValueError("Duplicate benchmark/date records detected.")

    prices = (
        df.pivot(
            index="date",
            columns="benchmark",
            values="price"
        )
        .dropna(subset=BENCHMARKS)
        .sort_index()
    )

    if len(prices) < 100:
        raise ValueError("Insufficient shared observations for VAR.")

    print(f"Shared observations: {len(prices):,}")
    print(f"Date range: {prices.index.min().date()} to "
          f"{prices.index.max().date()}")

    # Work with first differences, not percentage or log returns.
    differences = prices.diff().dropna()

    n = len(prices)
    train_end = int(n * TRAIN_RATIO)
    validation_end = int(n * (TRAIN_RATIO + VALIDATION_RATIO))

    train_prices = prices.iloc[:train_end]
    validation_prices = prices.iloc[train_end:validation_end]
    test_prices = prices.iloc[validation_end:]

    # Include the boundary difference needed to forecast the first
    # validation and test observations.
    train_diff = differences.iloc[:train_end - 1]
    validation_diff = differences.iloc[
        train_end - 1:validation_end - 1
    ]
    test_diff = differences.iloc[validation_end - 1:]

    print("\nDATA SPLIT")
    print(f"Training:   {len(train_prices):,} price observations")
    print(f"Validation: {len(validation_prices):,} price observations")
    print(f"Testing:    {len(test_prices):,} price observations")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    validation_results = []
    selected_lags = {}

    # ---------------------------------------------------------
    # VALIDATION: select lag order independently for each target
    # using the joint VAR system's combined validation MAE.
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("VAR LAG SELECTION")
    print("=" * 60)

    fitted_candidates = {}

    for lag in CANDIDATE_LAGS:
        print(f"\nFitting VAR({lag})...")

        try:
            fitted = fit_var(train_diff, lag)

            predicted_changes = rolling_var_forecast(
                fitted,
                train_diff.values[-lag:],
                validation_diff.values,
                lag
            )

            predicted_prices = (
                train_prices.iloc[-1].values
                + np.vstack([
                    np.zeros(2),
                    np.cumsum(predicted_changes, axis=0)
                ])[1:]
            )

            actual_prices = validation_prices[BENCHMARKS].values

            # Forecasts are one-step rolling: after each forecast,
            # the actual price change is observed and used next.
            previous_prices = prices.iloc[train_end - 1:validation_end - 1][
                BENCHMARKS
            ].values

            predicted_prices = previous_prices + predicted_changes

            all_errors = []

            for j, benchmark in enumerate(BENCHMARKS):
                metrics = calculate_metrics(
                    actual_prices[:, j],
                    predicted_prices[:, j]
                )

                validation_results.append({
                    "lag": lag,
                    "benchmark": benchmark,
                    "split": "validation",
                    "observations": len(actual_prices),
                    **metrics,
                })

                all_errors.append(metrics["MAE"])

            combined_mae = float(np.mean(all_errors))

            fitted_candidates[lag] = fitted

            print(f"Combined validation MAE: {combined_mae:.4f}")

        except Exception as exc:
            print(f"VAR({lag}) failed: {exc}")

    if not fitted_candidates:
        raise RuntimeError("All VAR configurations failed.")

    validation_summary = (
        pd.DataFrame(validation_results)
        .groupby("lag")["MAE"]
        .mean()
        .sort_values()
    )

    selected_lag = int(validation_summary.index[0])

    print(f"\nSelected VAR order: VAR({selected_lag})")

    # ---------------------------------------------------------
    # TEST: refit on training + validation differences.
    # ---------------------------------------------------------
    combined_train_validation = pd.concat(
        [train_diff, validation_diff]
    )

    final_model = fit_var(
        combined_train_validation,
        selected_lag
    )

    test_predictions_changes = rolling_var_forecast(
        final_model,
        combined_train_validation.values[-selected_lag:],
        test_diff.values,
        selected_lag
    )

    previous_test_prices = prices.iloc[validation_end - 1:-1][
        BENCHMARKS
    ].values

    predicted_test_prices = (
        previous_test_prices + test_predictions_changes
    )

    actual_test_prices = test_prices[BENCHMARKS].values

    prediction_records = []
    test_metrics = []

    for j, benchmark in enumerate(BENCHMARKS):
        actual = actual_test_prices[:, j]
        predicted = predicted_test_prices[:, j]
        naive = previous_test_prices[:, j]

        var_metrics = calculate_metrics(actual, predicted)
        naive_metrics = calculate_metrics(actual, naive)

        test_metrics.extend([
            {
                "benchmark": benchmark,
                "model": f"VAR({selected_lag})",
                "split": "test",
                "observations": len(actual),
                **var_metrics,
            },
            {
                "benchmark": benchmark,
                "model": "naive_baseline",
                "split": "test",
                "observations": len(actual),
                **naive_metrics,
            },
        ])

        for i, date in enumerate(test_prices.index):
            prediction_records.append({
                "date": date,
                "benchmark": benchmark,
                "actual_price": actual[i],
                "var_prediction": predicted[i],
                "naive_prediction": naive[i],
                "selected_lag": selected_lag,
            })

        print(f"\n{benchmark} TEST PERFORMANCE")
        print(
            f"VAR({selected_lag}) MAE: {var_metrics['MAE']:.4f} | "
            f"RMSE: {var_metrics['RMSE']:.4f}"
        )
        print(
            f"Naive MAE: {naive_metrics['MAE']:.4f} | "
            f"RMSE: {naive_metrics['RMSE']:.4f}"
        )

    # ---------------------------------------------------------
    # SAVE RESULTS
    # ---------------------------------------------------------
    pd.DataFrame(validation_results).to_csv(
        OUTPUT_DIR / "var_validation_metrics.csv",
        index=False
    )

    pd.DataFrame(test_metrics).to_csv(
        OUTPUT_DIR / "var_test_metrics.csv",
        index=False
    )

    pd.DataFrame(prediction_records).to_parquet(
        OUTPUT_DIR / "var_predictions.parquet",
        index=False
    )

    pd.DataFrame([{
        "selected_lag": selected_lag,
        "candidate_lags": str(CANDIDATE_LAGS),
        "shared_observations": len(prices),
        "training_observations": len(train_prices),
        "validation_observations": len(validation_prices),
        "test_observations": len(test_prices),
        "variables": "Brent, WTI",
        "transformation": "first_difference",
    }]).to_csv(
        OUTPUT_DIR / "selected_var_configuration.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("VAR EXPERIMENT COMPLETED")
    print("=" * 60)

    print("\nTEST RESULTS")
    print(pd.DataFrame(test_metrics).to_string(index=False))

    print(f"\nOutputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
