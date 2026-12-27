
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

warnings.filterwarnings("ignore", category=FutureWarning)

INPUT_FILE = Path("data/processed/eia_daily_crude_spot_prices.parquet")
OUTPUT_DIR = Path("reports/eia_machine_learning/var/diagnostics")

BENCHMARKS = ["Brent", "WTI"]
SELECTED_LAG = 1
TRAIN_RATIO = 0.70
WHITENESS_LAGS = 10


def find_column(df, candidates, description):
    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Could not identify {description}. "
        f"Available columns: {list(df.columns)}"
    )


def main():
    print("Loading EIA crude price dataset...")

    df = pd.read_parquet(INPUT_FILE)

    date_col = find_column(
        df, ["observation_date", "period", "date"], "date column"
    )
    benchmark_col = find_column(
        df, ["benchmark", "series_name", "product_name"],
        "benchmark column"
    )
    price_col = find_column(
        df, ["price", "price_value", "value", "price_usd_per_barrel"],
        "price column"
    )

    df = df[
        df[benchmark_col].astype(str).isin(BENCHMARKS)
    ].copy()

    df[date_col] = pd.to_datetime(df[date_col])
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")

    df = df.dropna(subset=[date_col, price_col])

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

    # Use training observations only.
    train_end = int(len(prices) * TRAIN_RATIO)
    train_differences = differences.iloc[:train_end - 1]

    print(f"Shared price observations: {len(prices):,}")
    print(f"Training differences: {len(train_differences):,}")
    print(f"Training end date: {prices.index[train_end - 1].date()}")

    print("\nFitting VAR(1) on training data...")

    model = VAR(train_differences)
    fitted = model.fit(SELECTED_LAG, trend="c")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    diagnostics = []

    # ---------------------------------------------------------
    # 1. VAR STABILITY
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("1. VAR STABILITY")
    print("=" * 60)

    is_stable = bool(fitted.is_stable())

    print(f"VAR stable: {is_stable}")
    print("A stable VAR requires all characteristic roots "
          "to satisfy the model's stability condition.")

    diagnostics.append({
        "diagnostic": "VAR stability",
        "statistic": None,
        "p_value": None,
        "result": str(is_stable),
        "interpretation": (
            "Stable" if is_stable
            else "Unstable: investigate model specification"
        ),
    })

    # ---------------------------------------------------------
    # 2. GRANGER CAUSALITY
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("2. GRANGER CAUSALITY")
    print("=" * 60)

    causality_results = []

    directions = [
        ("WTI", "Brent"),
        ("Brent", "WTI"),
    ]

    for causing, caused in directions:
        result = fitted.test_causality(
            caused=caused,
            causing=[causing],
            kind="f"
        )

        p_value = float(result.pvalue)
        statistic = float(result.test_statistic)

        significant = p_value < 0.05

        print(f"\nDoes {causing} Granger-cause {caused}?")
        print(f"F-statistic: {statistic:.6f}")
        print(f"P-value: {p_value:.6f}")
        print(
            "Result:",
            "Statistically significant"
            if significant
            else "Not statistically significant"
        )

        causality_results.append({
            "causing": causing,
            "caused": caused,
            "f_statistic": statistic,
            "p_value": p_value,
            "significant_at_5_percent": significant,
        })

        diagnostics.append({
            "diagnostic": f"Granger: {causing} -> {caused}",
            "statistic": statistic,
            "p_value": p_value,
            "result": str(significant),
            "interpretation": (
                "Evidence of predictive information"
                if significant
                else "Insufficient evidence of predictive information"
            ),
        })

    # ---------------------------------------------------------
    # 3. RESIDUAL AUTOCORRELATION
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("3. RESIDUAL AUTOCORRELATION")
    print("=" * 60)

    whiteness = fitted.test_whiteness(
        nlags=WHITENESS_LAGS,
        signif=0.05,
        adjusted=True
    )

    whiteness_statistic = float(whiteness.test_statistic)
    whiteness_p_value = float(whiteness.pvalue)

    no_autocorrelation = whiteness_p_value >= 0.05

    print(f"Portmanteau statistic: {whiteness_statistic:.6f}")
    print(f"P-value: {whiteness_p_value:.6f}")
    print(
        "Result:",
        "No significant residual autocorrelation detected"
        if no_autocorrelation
        else "Significant residual autocorrelation detected"
    )

    diagnostics.append({
        "diagnostic": "Residual whiteness",
        "statistic": whiteness_statistic,
        "p_value": whiteness_p_value,
        "result": str(no_autocorrelation),
        "interpretation": (
            "Residuals pass the whiteness test"
            if no_autocorrelation
            else "Residuals contain unexplained serial dependence"
        ),
    })

    # ---------------------------------------------------------
    # 4. RESIDUAL CORRELATION
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("4. RESIDUAL CORRELATION")
    print("=" * 60)

    residuals = fitted.resid
    residual_correlation = residuals.corr()

    residual_corr_value = float(
        residual_correlation.loc["Brent", "WTI"]
    )

    print("Residual correlation matrix:")
    print(residual_correlation.round(4).to_string())

    print(
        f"\nBrent-WTI residual correlation: "
        f"{residual_corr_value:.4f}"
    )

    diagnostics.append({
        "diagnostic": "Brent-WTI residual correlation",
        "statistic": residual_corr_value,
        "p_value": None,
        "result": "Descriptive",
        "interpretation": (
            "Measures contemporaneous co-movement in unexplained changes; "
            "not a causality test."
        ),
    })

    # ---------------------------------------------------------
    # SAVE RESULTS
    # ---------------------------------------------------------
    pd.DataFrame(diagnostics).to_csv(
        OUTPUT_DIR / "var_diagnostics_summary.csv",
        index=False
    )

    pd.DataFrame(causality_results).to_csv(
        OUTPUT_DIR / "granger_causality_results.csv",
        index=False
    )

    residuals.to_csv(
        OUTPUT_DIR / "var_training_residuals.csv"
    )

    residual_correlation.to_csv(
        OUTPUT_DIR / "var_residual_correlation.csv"
    )

    summary = {
        "model": f"VAR({SELECTED_LAG})",
        "training_observations": len(train_differences),
        "training_end_date": str(
            prices.index[train_end - 1].date()
        ),
        "stable": is_stable,
        "granger_causality": causality_results,
        "residual_whiteness": {
            "statistic": whiteness_statistic,
            "p_value": whiteness_p_value,
            "passes_at_5_percent": no_autocorrelation,
        },
        "residual_correlation": residual_corr_value,
    }

    with open(
        OUTPUT_DIR / "var_diagnostics_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("VAR DIAGNOSTICS COMPLETED")
    print("=" * 60)
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
