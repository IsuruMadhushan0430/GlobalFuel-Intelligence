
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

INPUT_FILE = Path(
    "reports/eia_individual_external_feature_experiment/"
    "test_predictions.parquet"
)

OUTPUT_DIR = Path(
    "reports/eia_individual_external_feature_experiment/significance"
)

BOOTSTRAP_REPETITIONS = 2000
BLOCK_LENGTH = 10
RANDOM_SEED = 42
HAC_MAX_LAG = 10

EXPERIMENTS = [
    "price_only",
    "price_plus_dgs10",
    "price_plus_dollar",
    "price_plus_vix",
]


# ---------------------------------------------------------
# Statistical utilities
# ---------------------------------------------------------

def diebold_mariano_test(loss_difference, max_lag=HAC_MAX_LAG):
    """
    One-step Diebold-Mariano test using absolute-error loss
    differences and a Bartlett/Newey-West long-run variance.

    Positive mean difference: ML has higher loss than naive.
    Negative mean difference: ML has lower loss than naive.
    """

    values = np.asarray(loss_difference, dtype=float)
    values = values[np.isfinite(values)]

    n = len(values)

    if n < 3:
        return np.nan, np.nan, np.nan

    mean_difference = values.mean()
    centered = values - mean_difference

    lag = min(max_lag, n - 1)

    # Autocovariance estimates, with denominator n.
    long_run_variance = np.dot(centered, centered) / n

    for k in range(1, lag + 1):
        weight = 1.0 - k / (lag + 1)
        autocovariance = (
            np.dot(centered[k:], centered[:-k]) / n
        )
        long_run_variance += 2.0 * weight * autocovariance

    if long_run_variance <= 0:
        return np.nan, np.nan, long_run_variance

    standard_error = np.sqrt(long_run_variance / n)
    statistic = mean_difference / standard_error
    p_value = 2.0 * norm.sf(abs(statistic))

    return statistic, p_value, long_run_variance


def moving_block_bootstrap_ci(
    values,
    repetitions=BOOTSTRAP_REPETITIONS,
    block_length=BLOCK_LENGTH,
    seed=RANDOM_SEED,
):
    """Moving-block bootstrap confidence interval for mean loss difference."""

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    n = len(values)

    if n < 3:
        return np.nan, np.nan

    block_length = min(block_length, n)
    rng = np.random.default_rng(seed)

    possible_starts = np.arange(n - block_length + 1)
    number_of_blocks = int(np.ceil(n / block_length))

    bootstrap_means = np.empty(repetitions)

    for i in range(repetitions):
        sampled_blocks = []

        for _ in range(number_of_blocks):
            start = rng.choice(possible_starts)
            sampled_blocks.extend(
                values[start:start + block_length]
            )

        sample = np.asarray(sampled_blocks[:n])
        bootstrap_means[i] = sample.mean()

    lower, upper = np.quantile(
        bootstrap_means, [0.025, 0.975]
    )

    return lower, upper


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg false-discovery-rate adjustment."""

    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan)

    valid_indices = np.where(np.isfinite(p_values))[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = p_values[valid_indices]
    order = np.argsort(valid_p)
    sorted_p = valid_p[order]

    m = len(sorted_p)
    adjusted_sorted = sorted_p * m / np.arange(1, m + 1)

    # Enforce monotonicity from the largest p-value backwards.
    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(adjusted_sorted, 0, 1)

    original_order = np.empty(m)
    original_order[order] = adjusted_sorted

    adjusted[valid_indices] = original_order

    return adjusted


# ---------------------------------------------------------
# Load and validate predictions
# ---------------------------------------------------------

def load_predictions():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {INPUT_FILE}"
        )

    df = pd.read_parquet(INPUT_FILE)

    required_columns = {
        "benchmark",
        "experiment",
        "observation_date",
        "target_date",
        "current_price",
        "actual_price",
        "predicted_price",
        "model",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df["observation_date"] = pd.to_datetime(
        df["observation_date"]
    )

    df["target_date"] = pd.to_datetime(
        df["target_date"]
    )

    numeric_columns = [
        "current_price",
        "actual_price",
        "predicted_price",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = df.dropna(
        subset=[
            "benchmark",
            "experiment",
            "observation_date",
            "actual_price",
            "predicted_price",
        ]
    ).copy()

    df["absolute_error"] = (
        df["actual_price"] - df["predicted_price"]
    ).abs()

    if df.duplicated(
        ["benchmark", "experiment", "observation_date"]
    ).any():
        raise ValueError(
            "Duplicate benchmark/experiment/observation_date rows found."
        )

    return df


# ---------------------------------------------------------
# Paired statistical comparison
# ---------------------------------------------------------

def analyze_significance(df):
    naive = df[
        df["experiment"] == "naive_baseline"
    ][
        [
            "benchmark",
            "observation_date",
            "actual_price",
            "absolute_error",
        ]
    ].rename(
        columns={
            "absolute_error": "naive_absolute_error",
            "actual_price": "naive_actual_price",
        }
    )

    if naive.empty:
        raise ValueError("Naive baseline predictions are missing.")

    results = []

    for benchmark in sorted(df["benchmark"].unique()):
        for experiment in EXPERIMENTS:

            model_rows = df[
                (df["benchmark"] == benchmark)
                & (df["experiment"] == experiment)
            ][
                [
                    "benchmark",
                    "observation_date",
                    "actual_price",
                    "absolute_error",
                ]
            ].rename(
                columns={
                    "absolute_error": "model_absolute_error",
                    "actual_price": "model_actual_price",
                }
            )

            paired = model_rows.merge(
                naive[
                    naive["benchmark"] == benchmark
                ],
                on=["benchmark", "observation_date"],
                how="inner",
                validate="one_to_one",
            )

            if paired.empty:
                continue

            if not np.allclose(
                paired["model_actual_price"],
                paired["naive_actual_price"],
                equal_nan=True,
            ):
                raise ValueError(
                    f"Actual prices do not match for "
                    f"{benchmark} / {experiment}."
                )

            difference = (
                paired["model_absolute_error"]
                - paired["naive_absolute_error"]
            ).to_numpy()

            statistic, p_value, lrv = diebold_mariano_test(
                difference
            )

            ci_low, ci_high = moving_block_bootstrap_ci(
                difference,
                seed=RANDOM_SEED + len(results),
            )

            results.append(
                {
                    "benchmark": benchmark,
                    "experiment": experiment,
                    "observations": len(paired),
                    "mean_error_difference": difference.mean(),
                    "median_error_difference": np.median(difference),
                    "dm_statistic": statistic,
                    "dm_p_value": p_value,
                    "bootstrap_ci_lower": ci_low,
                    "bootstrap_ci_upper": ci_high,
                    "model_win_pct": (
                        difference < 0
                    ).mean() * 100,
                    "model_tie_pct": (
                        difference == 0
                    ).mean() * 100,
                    "long_run_variance": lrv,
                }
            )

    result_df = pd.DataFrame(results)

    result_df["dm_p_value_bh"] = benjamini_hochberg(
        result_df["dm_p_value"].to_numpy()
    )

    result_df["bootstrap_ci_excludes_zero"] = (
        (result_df["bootstrap_ci_lower"] > 0)
        | (result_df["bootstrap_ci_upper"] < 0)
    )

    result_df["interpretation"] = np.select(
        [
            result_df["bootstrap_ci_lower"] > 0,
            result_df["bootstrap_ci_upper"] < 0,
        ],
        [
            "ML significantly worse by bootstrap CI",
            "ML significantly better by bootstrap CI",
        ],
        default="No clear difference by bootstrap CI",
    )

    return result_df


# ---------------------------------------------------------
# Annual performance
# ---------------------------------------------------------

def analyze_annual_performance(df):
    data = df.copy()
    data["year"] = data["target_date"].dt.year

    annual = (
        data.groupby(
            ["benchmark", "experiment", "year"],
            as_index=False,
        )
        .agg(
            observations=("absolute_error", "size"),
            mae=("absolute_error", "mean"),
            rmse=(
                "absolute_error",
                lambda x: np.sqrt(np.mean(np.square(x))),
            ),
        )
    )

    naive = annual[
        annual["experiment"] == "naive_baseline"
    ][
        ["benchmark", "year", "mae", "rmse"]
    ].rename(
        columns={
            "mae": "naive_mae",
            "rmse": "naive_rmse",
        }
    )

    annual = annual.merge(
        naive,
        on=["benchmark", "year"],
        how="left",
    )

    annual["mae_improvement_vs_naive_pct"] = (
        (annual["naive_mae"] - annual["mae"])
        / annual["naive_mae"]
        * 100
    )

    return annual


# ---------------------------------------------------------
# Volatility regime analysis
# ---------------------------------------------------------

def analyze_volatility_regimes(df):
    """
    Regimes are calculated from trailing returns of current_price.
    current_price is available at the forecast origin, before target_date.
    """

    origins = (
        df[
            [
                "benchmark",
                "observation_date",
                "current_price",
            ]
        ]
        .drop_duplicates(
            ["benchmark", "observation_date"]
        )
        .sort_values(
            ["benchmark", "observation_date"]
        )
        .copy()
    )

    # Price changes work with both positive and negative WTI prices.
    origins["historical_price_change"] = (
        origins.groupby("benchmark")["current_price"].diff()
    )

    origins["trailing_volatility"] = (
        origins.groupby("benchmark")["historical_price_change"]
        .transform(
            lambda x: x.rolling(
                window=30,
                min_periods=15,
            ).std()
        )
    )

    merged = df.merge(
        origins[
            [
                "benchmark",
                "observation_date",
                "trailing_volatility",
            ]
        ],
        on=["benchmark", "observation_date"],
        how="left",
        validate="many_to_one",
    )

    merged = merged.dropna(
        subset=["trailing_volatility"]
    ).copy()

    regime_frames = []

    for benchmark, group in merged.groupby("benchmark"):
        reference = (
            group[
                [
                    "observation_date",
                    "trailing_volatility",
                ]
            ]
            .drop_duplicates("observation_date")
        )

        low_threshold = reference[
            "trailing_volatility"
        ].quantile(1 / 3)

        high_threshold = reference[
            "trailing_volatility"
        ].quantile(2 / 3)

        group["volatility_regime"] = np.select(
            [
                group["trailing_volatility"] <= low_threshold,
                group["trailing_volatility"] <= high_threshold,
            ],
            [
                "low",
                "medium",
            ],
            default="high",
        )

        regime_frames.append(group)

    if not regime_frames:
        return pd.DataFrame()

    regime_data = pd.concat(
        regime_frames,
        ignore_index=True,
    )

    summary = (
        regime_data.groupby(
            ["benchmark", "volatility_regime", "experiment"],
            as_index=False,
        )
        .agg(
            observations=("absolute_error", "size"),
            mae=("absolute_error", "mean"),
            rmse=(
                "absolute_error",
                lambda x: np.sqrt(np.mean(np.square(x))),
            ),
        )
    )

    naive = summary[
        summary["experiment"] == "naive_baseline"
    ][
        [
            "benchmark",
            "volatility_regime",
            "mae",
            "rmse",
        ]
    ].rename(
        columns={
            "mae": "naive_mae",
            "rmse": "naive_rmse",
        }
    )

    summary = summary.merge(
        naive,
        on=["benchmark", "volatility_regime"],
        how="left",
    )

    summary["mae_improvement_vs_naive_pct"] = (
        (summary["naive_mae"] - summary["mae"])
        / summary["naive_mae"]
        * 100
    )

    return summary


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading individual FRED experiment predictions...")

    df = load_predictions()

    print(f"Prediction rows: {len(df):,}")
    print(
        "Evaluation period:",
        df["observation_date"].min().date(),
        "to",
        df["observation_date"].max().date(),
    )

    print("\nRunning Diebold-Mariano tests and block bootstrap...")

    significance = analyze_significance(df)

    print("\nAnalyzing annual performance...")

    annual = analyze_annual_performance(df)

    print("\nAnalyzing historical volatility regimes...")

    regimes = analyze_volatility_regimes(df)

    significance.to_csv(
        OUTPUT_DIR / "statistical_significance.csv",
        index=False,
    )

    annual.to_csv(
        OUTPUT_DIR / "annual_performance.csv",
        index=False,
    )

    regimes.to_csv(
        OUTPUT_DIR / "volatility_regime_performance.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("STATISTICAL SIGNIFICANCE ANALYSIS COMPLETED")
    print("=" * 75)

    print("\nPAIRED FORECAST ERROR TESTS")
    print(
        significance[
            [
                "benchmark",
                "experiment",
                "observations",
                "mean_error_difference",
                "dm_statistic",
                "dm_p_value",
                "dm_p_value_bh",
                "bootstrap_ci_lower",
                "bootstrap_ci_upper",
                "model_win_pct",
                "interpretation",
            ]
        ].to_string(index=False)
    )

    print("\nANNUAL PERFORMANCE")
    print(
        annual[
            [
                "benchmark",
                "experiment",
                "year",
                "observations",
                "mae",
                "naive_mae",
                "mae_improvement_vs_naive_pct",
            ]
        ].to_string(index=False)
    )

    print("\nVOLATILITY REGIME PERFORMANCE")
    print(
        regimes[
            [
                "benchmark",
                "volatility_regime",
                "experiment",
                "observations",
                "mae",
                "naive_mae",
                "mae_improvement_vs_naive_pct",
            ]
        ].to_string(index=False)
    )

    print("\nReports saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
