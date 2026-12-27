
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore", category=FutureWarning)

INPUT_FILE = Path("data/processed/eia_daily_crude_spot_prices.parquet")
OUTPUT_DIR = Path("reports/eia_machine_learning/var/lag_analysis")

BENCHMARKS = ["Brent", "WTI"]
CANDIDATE_LAGS = [1, 2, 3, 5, 10]

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
SIGNIFICANCE_LEVEL = 0.05


def find_column(df, candidates, description):
    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Could not identify {description}. "
        f"Available columns: {list(df.columns)}"
    )


def rolling_forecast(model, initial_history, actual_changes, lag):
    history = list(np.asarray(initial_history, dtype=float))
    predictions = []

    for actual in np.asarray(actual_changes, dtype=float):
        forecast = model.forecast(
            np.asarray(history[-lag:], dtype=float),
            steps=1
        )[0]

        predictions.append(forecast)
        history.append(actual)

    return np.asarray(predictions)


def main():
    print("Loading EIA crude prices...")

    df = pd.read_parquet(INPUT_FILE)

    date_col = find_column(
        df, ["observation_date", "period", "date"], "date"
    )
    benchmark_col = find_column(
        df, ["benchmark", "series_name", "product_name"],
        "benchmark"
    )
    price_col = find_column(
        df, ["price", "price_value", "value", "price_usd_per_barrel"],
        "price"
    )

    df = df[
        df[benchmark_col].astype(str).isin(BENCHMARKS)
    ].copy()

    df[date_col] = pd.to_datetime(df[date_col])
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    df = df.dropna(subset=[date_col, price_col])

    if df.duplicated([date_col, benchmark_col]).any():
        raise ValueError("Duplicate benchmark/date records detected.")

    prices = (
        df.pivot(
            index=date_col,
            columns=benchmark_col,
            values=price_col
        )
        .dropna(subset=BENCHMARKS)
        .sort_index()
    )

    differences = prices.diff().dropna()

    n = len(prices)
    train_end = int(n * TRAIN_RATIO)
    validation_end = int(n * (TRAIN_RATIO + VALIDATION_RATIO))

    train_prices = prices.iloc[:train_end]
    validation_prices = prices.iloc[train_end:validation_end]

    train_diff = differences.iloc[:train_end - 1]
    validation_diff = differences.iloc[
        train_end - 1:validation_end - 1
    ]

    previous_validation_prices = prices.iloc[
        train_end - 1:validation_end - 1
    ][BENCHMARKS].values

    actual_validation_prices = validation_prices[BENCHMARKS].values

    print(f"Shared observations: {n:,}")
    print(f"Training differences: {len(train_diff):,}")
    print(f"Validation observations: {len(validation_prices):,}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    # ---------------------------------------------------------
    # MODEL COMPARISON
    # ---------------------------------------------------------
    print("\n" + "=" * 65)
    print("VAR LAG ORDER ANALYSIS")
    print("=" * 65)

    for lag in CANDIDATE_LAGS:
        print(f"\nEvaluating VAR({lag})...")

        try:
            fitted = VAR(train_diff).fit(lag, trend="c")

            # Information criteria
            aic = float(fitted.aic)
            bic = float(fitted.bic)

            # Stability
            stable = bool(fitted.is_stable())

            # Residual whiteness
            # Test at least 15 lags and always more than model order.
            whiteness_lags = max(15, lag + 5)

            whiteness = fitted.test_whiteness(
                nlags=whiteness_lags,
                signif=SIGNIFICANCE_LEVEL,
                adjusted=True
            )

            whiteness_p = float(whiteness.pvalue)
            residuals_pass = whiteness_p >= SIGNIFICANCE_LEVEL

            # Granger causality
            wti_to_brent = fitted.test_causality(
                caused="Brent",
                causing=["WTI"],
                kind="f"
            )

            brent_to_wti = fitted.test_causality(
                caused="WTI",
                causing=["Brent"],
                kind="f"
            )

            wti_to_brent_p = float(wti_to_brent.pvalue)
            brent_to_wti_p = float(brent_to_wti.pvalue)

            # Rolling one-step validation predictions.
            predicted_changes = rolling_forecast(
                fitted,
                train_diff.values[-lag:],
                validation_diff.values,
                lag
            )

            predicted_prices = (
                previous_validation_prices + predicted_changes
            )

            benchmark_metrics = {}

            for j, benchmark in enumerate(BENCHMARKS):
                actual = actual_validation_prices[:, j]
                predicted = predicted_prices[:, j]

                mae = float(mean_absolute_error(actual, predicted))
                rmse = float(
                    np.sqrt(mean_squared_error(actual, predicted))
                )

                naive_mae = float(
                    mean_absolute_error(
                        actual,
                        previous_validation_prices[:, j]
                    )
                )

                benchmark_metrics[benchmark] = {
                    "mae": mae,
                    "rmse": rmse,
                    "naive_mae": naive_mae,
                }

            combined_mae = np.mean([
                benchmark_metrics[b]["mae"] for b in BENCHMARKS
            ])

            combined_naive_mae = np.mean([
                benchmark_metrics[b]["naive_mae"] for b in BENCHMARKS
            ])

            results.append({
                "lag": lag,
                "aic": aic,
                "bic": bic,
                "stable": stable,
                "whiteness_test_lags": whiteness_lags,
                "residual_whiteness_p_value": whiteness_p,
                "residuals_pass_whiteness": residuals_pass,
                "wti_to_brent_granger_p": wti_to_brent_p,
                "wti_to_brent_significant": (
                    wti_to_brent_p < SIGNIFICANCE_LEVEL
                ),
                "brent_to_wti_granger_p": brent_to_wti_p,
                "brent_to_wti_significant": (
                    brent_to_wti_p < SIGNIFICANCE_LEVEL
                ),
                "brent_validation_mae": benchmark_metrics["Brent"]["mae"],
                "brent_validation_rmse": benchmark_metrics["Brent"]["rmse"],
                "brent_naive_mae": benchmark_metrics["Brent"]["naive_mae"],
                "wti_validation_mae": benchmark_metrics["WTI"]["mae"],
                "wti_validation_rmse": benchmark_metrics["WTI"]["rmse"],
                "wti_naive_mae": benchmark_metrics["WTI"]["naive_mae"],
                "combined_validation_mae": combined_mae,
                "combined_naive_mae": combined_naive_mae,
            })

            print(f"AIC: {aic:.4f} | BIC: {bic:.4f}")
            print(f"Stable: {stable}")
            print(
                f"Residual whiteness p-value: {whiteness_p:.6f}"
            )
            print(
                f"WTI -> Brent Granger p-value: {wti_to_brent_p:.6f}"
            )
            print(
                f"Brent -> WTI Granger p-value: {brent_to_wti_p:.6f}"
            )
            print(f"Brent validation MAE: {benchmark_metrics['Brent']['mae']:.4f}")
            print(f"WTI validation MAE: {benchmark_metrics['WTI']['mae']:.4f}")
            print(f"Combined validation MAE: {combined_mae:.4f}")

        except Exception as exc:
            print(f"VAR({lag}) failed: {exc}")

    if not results:
        raise RuntimeError("No VAR configurations completed successfully.")

    result_df = pd.DataFrame(results)

    result_df["validation_rank"] = (
        result_df["combined_validation_mae"].rank(method="min")
    )

    result_df["aic_rank"] = result_df["aic"].rank(method="min")
    result_df["bic_rank"] = result_df["bic"].rank(method="min")

    result_df = result_df.sort_values("lag")

    result_df.to_csv(
        OUTPUT_DIR / "var_lag_order_comparison.csv",
        index=False
    )

    # ---------------------------------------------------------
    # SUMMARY
    # ---------------------------------------------------------
    best_validation = result_df.loc[
        result_df["combined_validation_mae"].idxmin()
    ]

    best_aic = result_df.loc[result_df["aic"].idxmin()]
    best_bic = result_df.loc[result_df["bic"].idxmin()]

    print("\n" + "=" * 65)
    print("VAR LAG ORDER COMPARISON")
    print("=" * 65)

    display_columns = [
        "lag",
        "aic",
        "bic",
        "stable",
        "residual_whiteness_p_value",
        "brent_validation_mae",
        "wti_validation_mae",
        "combined_validation_mae",
        "validation_rank",
    ]

    print(
        result_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nBEST CONFIGURATIONS")
    print(f"Validation MAE: VAR({int(best_validation['lag'])})")
    print(f"AIC: VAR({int(best_aic['lag'])})")
    print(f"BIC: VAR({int(best_bic['lag'])})")

    print("\nIMPORTANT")
    print(
        "AIC/BIC and residual whiteness are training diagnostics. "
        "Validation MAE measures forecasting performance. "
        "A model should not be selected using one criterion alone."
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
