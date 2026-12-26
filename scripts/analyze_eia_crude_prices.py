
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed"
    / "eia_daily_crude_spot_prices.parquet"
)

OUTPUT_DIR = ROOT / "reports" / "eia_eda"
CHART_DIR = OUTPUT_DIR / "charts"
TABLE_DIR = OUTPUT_DIR / "tables"

BENCHMARKS = ["Brent", "WTI"]


# ==================================================
# LOAD DATA
# ==================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_parquet(INPUT_FILE)

    df["observation_date"] = pd.to_datetime(
        df["observation_date"]
    )

    df["price_value"] = pd.to_numeric(
        df["price_value"],
        errors="coerce",
    )

    df = df.sort_values(
        ["benchmark", "observation_date"]
    ).reset_index(drop=True)

    return df


# ==================================================
# CALCULATE RETURNS AND VOLATILITY
# ==================================================

def calculate_returns(df):

    frames = []

    for benchmark in BENCHMARKS:

        group = (
            df[df["benchmark"] == benchmark]
            .sort_values("observation_date")
            .copy()
        )

        group["previous_price"] = (
            group["price_value"].shift(1)
        )

        # Percentage returns are meaningful only when
        # both current and previous prices are positive.
        valid_return = (
            group["price_value"].notna()
            & group["previous_price"].notna()
            & (group["price_value"] > 0)
            & (group["previous_price"] > 0)
        )

        group["return_pct"] = float("nan")

        group.loc[valid_return, "return_pct"] = (
            (
                group.loc[valid_return, "price_value"]
                / group.loc[valid_return, "previous_price"]
            ) - 1
        ) * 100

        # Rolling standard deviation of returns.
        # Windows represent observations, not calendar days.
        group["volatility_30"] = (
            group["return_pct"]
            .rolling(window=30, min_periods=20)
            .std()
        )

        group["volatility_90"] = (
            group["return_pct"]
            .rolling(window=90, min_periods=60)
            .std()
        )

        frames.append(group)

    return pd.concat(
        frames,
        ignore_index=True,
    )


# ==================================================
# DESCRIPTIVE STATISTICS
# ==================================================

def create_statistics(df):

    rows = []

    for benchmark in BENCHMARKS:

        group = df[df["benchmark"] == benchmark]

        prices = group["price_value"].dropna()
        returns = group["return_pct"].dropna()

        rows.append({
            "benchmark": benchmark,
            "observations": len(group),
            "first_date": group["observation_date"].min(),
            "last_date": group["observation_date"].max(),
            "mean_price": prices.mean(),
            "median_price": prices.median(),
            "std_price": prices.std(),
            "minimum_price": prices.min(),
            "maximum_price": prices.max(),
            "price_1st_percentile": prices.quantile(0.01),
            "price_99th_percentile": prices.quantile(0.99),
            "negative_price_count": int((prices < 0).sum()),
            "zero_price_count": int((prices == 0).sum()),
            "valid_return_observations": len(returns),
            "mean_return_pct": returns.mean(),
            "median_return_pct": returns.median(),
            "std_return_pct": returns.std(),
            "maximum_return_pct": returns.max(),
            "minimum_return_pct": returns.min(),
        })

    return pd.DataFrame(rows)


# ==================================================
# BRENT-WTI COMPARISON
# ==================================================

def create_comparison(df):

    comparison = (
        df.pivot(
            index="observation_date",
            columns="benchmark",
            values="price_value",
        )
        .reset_index()
    )

    comparison = comparison.dropna(
        subset=["Brent", "WTI"]
    ).copy()

    comparison["brent_wti_spread"] = (
        comparison["Brent"] - comparison["WTI"]
    )

    # Price-level correlation.
    price_correlation = comparison[
        ["Brent", "WTI"]
    ].corr().iloc[0, 1]

    # Return correlation using only dates where both
    # benchmark returns are valid.
    returns = (
        df.pivot(
            index="observation_date",
            columns="benchmark",
            values="return_pct",
        )
        .reset_index()
    )

    paired_returns = returns.dropna(
        subset=["Brent", "WTI"]
    )

    return_correlation = paired_returns[
        ["Brent", "WTI"]
    ].corr().iloc[0, 1]

    comparison_summary = {
        "shared_observation_dates": len(comparison),
        "price_level_correlation": price_correlation,
        "paired_return_observations": len(paired_returns),
        "daily_return_correlation": return_correlation,
        "mean_brent_wti_spread": (
            comparison["brent_wti_spread"].mean()
        ),
        "median_brent_wti_spread": (
            comparison["brent_wti_spread"].median()
        ),
        "minimum_spread": (
            comparison["brent_wti_spread"].min()
        ),
        "maximum_spread": (
            comparison["brent_wti_spread"].max()
        ),
    }

    return comparison, comparison_summary


# ==================================================
# EXTREME MOVEMENTS
# ==================================================

def create_extreme_movements(df):

    frames = []

    for benchmark in BENCHMARKS:

        group = df[
            df["benchmark"] == benchmark
        ].copy()

        valid = group.dropna(
            subset=["return_pct"]
        )

        largest_up = valid.nlargest(
            10,
            "return_pct",
        ).copy()

        largest_up["movement_type"] = "largest_increase"

        largest_down = valid.nsmallest(
            10,
            "return_pct",
        ).copy()

        largest_down["movement_type"] = "largest_decrease"

        frames.extend([largest_up, largest_down])

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    columns = [
        "observation_date",
        "benchmark",
        "price_value",
        "previous_price",
        "return_pct",
        "movement_type",
    ]

    return result[columns].sort_values(
        ["benchmark", "movement_type", "return_pct"],
        ascending=[True, True, False],
    )


# ==================================================
# CHARTS
# ==================================================

def create_charts(df, comparison):

    plt.rcParams.update({
        "figure.figsize": (14, 6),
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # 1. Historical prices
    fig, ax = plt.subplots()

    for benchmark in BENCHMARKS:

        group = df[df["benchmark"] == benchmark]

        ax.plot(
            group["observation_date"],
            group["price_value"],
            label=benchmark,
            linewidth=0.8,
        )

    ax.set_title("Brent and WTI Historical Spot Prices")
    ax.set_xlabel("Observation Date")
    ax.set_ylabel("USD per Barrel")
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        CHART_DIR / "01_historical_prices.png",
        dpi=160,
    )
    plt.close(fig)

    # 2. Individual benchmark prices
    for benchmark in BENCHMARKS:

        group = df[df["benchmark"] == benchmark]

        fig, ax = plt.subplots()

        ax.plot(
            group["observation_date"],
            group["price_value"],
            linewidth=0.8,
        )

        ax.set_title(f"{benchmark} Historical Spot Price")
        ax.set_xlabel("Observation Date")
        ax.set_ylabel("USD per Barrel")

        fig.tight_layout()
        fig.savefig(
            CHART_DIR / f"02_{benchmark.lower()}_price.png",
            dpi=160,
        )
        plt.close(fig)

    # 3. Daily observation-to-observation returns
    fig, ax = plt.subplots()

    for benchmark in BENCHMARKS:

        group = df[df["benchmark"] == benchmark]

        ax.plot(
            group["observation_date"],
            group["return_pct"],
            label=benchmark,
            linewidth=0.6,
            alpha=0.75,
        )

    ax.set_title("Crude Oil Price Returns")
    ax.set_xlabel("Observation Date")
    ax.set_ylabel("Return (%)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        CHART_DIR / "03_daily_returns.png",
        dpi=160,
    )
    plt.close(fig)

    # 4. Rolling volatility
    for benchmark in BENCHMARKS:

        group = df[df["benchmark"] == benchmark]

        fig, ax = plt.subplots()

        ax.plot(
            group["observation_date"],
            group["volatility_30"],
            label="30-observation volatility",
        )

        ax.plot(
            group["observation_date"],
            group["volatility_90"],
            label="90-observation volatility",
        )

        ax.set_title(f"{benchmark} Rolling Volatility")
        ax.set_xlabel("Observation Date")
        ax.set_ylabel("Return Standard Deviation (%)")
        ax.legend()

        fig.tight_layout()
        fig.savefig(
            CHART_DIR / f"04_{benchmark.lower()}_volatility.png",
            dpi=160,
        )
        plt.close(fig)

    # 5. Brent-WTI spread
    fig, ax = plt.subplots()

    ax.plot(
        comparison["observation_date"],
        comparison["brent_wti_spread"],
        linewidth=0.8,
    )

    ax.axhline(0, linewidth=0.8)

    ax.set_title("Brent-WTI Price Spread")
    ax.set_xlabel("Observation Date")
    ax.set_ylabel("Brent minus WTI (USD/barrel)")

    fig.tight_layout()
    fig.savefig(
        CHART_DIR / "05_brent_wti_spread.png",
        dpi=160,
    )
    plt.close(fig)


# ==================================================
# MAIN
# ==================================================

def main():

    CHART_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading EIA dataset...")

    df = load_data()

    print(f"Loaded {len(df):,} observations.")

    print("\nCalculating returns and volatility...")

    df = calculate_returns(df)

    print("\nCalculating descriptive statistics...")

    statistics = create_statistics(df)

    print("\nComparing Brent and WTI...")

    comparison, comparison_summary = create_comparison(df)

    print("\nIdentifying extreme price movements...")

    extreme_movements = create_extreme_movements(df)

    print("\nGenerating charts...")

    create_charts(df, comparison)

    # Save analysis datasets.
    df.to_parquet(
        TABLE_DIR / "eia_returns_and_volatility.parquet",
        index=False,
    )

    statistics.to_csv(
        TABLE_DIR / "eia_descriptive_statistics.csv",
        index=False,
    )

    comparison.to_csv(
        TABLE_DIR / "brent_wti_comparison.csv",
        index=False,
    )

    extreme_movements.to_csv(
        TABLE_DIR / "eia_extreme_price_movements.csv",
        index=False,
    )

    # Save JSON summary.
    report = {
        "source_dataset": str(INPUT_FILE),
        "total_observations": len(df),
        "benchmarks": BENCHMARKS,
        "return_method": (
            "Simple percentage change between consecutive "
            "observations; only positive current and previous "
            "prices are eligible."
        ),
        "volatility_method": (
            "Rolling standard deviation of valid observation "
            "returns, using 30- and 90-observation windows."
        ),
        "comparison": comparison_summary,
        "descriptive_statistics": (
            statistics.to_dict(orient="records")
        ),
    }

    with open(
        OUTPUT_DIR / "eia_eda_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            default=str,
        )

    # Terminal summary.
    print("\n" + "=" * 60)
    print("EIA EXPLORATORY DATA ANALYSIS COMPLETED")
    print("=" * 60)

    print("\nDESCRIPTIVE STATISTICS")
    print(statistics.round(4).to_string(index=False))

    print("\nBRENT-WTI COMPARISON")
    for key, value in comparison_summary.items():
        print(f"{key}: {value}")

    print("\nEXTREME PRICE MOVEMENTS")
    print(
        extreme_movements.head(10).round(4).to_string(index=False)
    )

    print("\nOUTPUT DIRECTORY")
    print(OUTPUT_DIR)

    print("\nCharts:")
    print(CHART_DIR)

    print("\nTables:")
    print(TABLE_DIR)


if __name__ == "__main__":
    main()
