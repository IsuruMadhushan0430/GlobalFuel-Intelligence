
from pathlib import Path
import pandas as pd
import numpy as np

FRED_FILE = Path(
    "data/processed/fred/fred_daily_market_indicators.parquet"
)
EIA_FILE = Path(
    "data/processed/eia_daily_crude_spot_prices.parquet"
)

OUTPUT_DIR = Path("reports/fred_validation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_column(df, candidates, description):
    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Could not identify {description}. "
        f"Available columns: {list(df.columns)}"
    )


def load_fred():
    df = pd.read_parquet(FRED_FILE)

    date_col = find_column(
        df,
        ["observation_date", "date", "DATE"],
        "FRED date column"
    )
    value_col = find_column(
        df,
        ["value", "observation_value", "VALUE"],
        "FRED value column"
    )
    series_col = find_column(
        df,
        ["series_id", "SERIES_ID"],
        "FRED series ID column"
    )

    df = df.copy()
    df["observation_date"] = pd.to_datetime(
        df[date_col], errors="coerce"
    ).dt.normalize()

    df["value"] = pd.to_numeric(
        df[value_col], errors="coerce"
    )

    df["series_id"] = df[series_col].astype(str)

    return df


def load_eia():
    df = pd.read_parquet(EIA_FILE)

    date_col = find_column(
        df,
        ["observation_date", "date", "period"],
        "EIA date column"
    )
    price_col = find_column(
        df,
        ["price_value", "price", "value"],
        "EIA price column"
    )

    benchmark_col = find_column(
        df,
        ["benchmark", "product_code", "series_id"],
        "EIA benchmark column"
    )

    df = df.copy()
    df["observation_date"] = pd.to_datetime(
        df[date_col], errors="coerce"
    ).dt.normalize()

    df["price"] = pd.to_numeric(
        df[price_col], errors="coerce"
    )

    df["benchmark"] = df[benchmark_col].astype(str)

    # Normalize common EIA product codes.
    df["benchmark"] = df["benchmark"].replace({
        "RBRTE": "Brent",
        "RWTC": "WTI"
    })

    return df


def validate_fred(df):
    print("\nFRED DATA VALIDATION")
    print("=" * 65)

    results = []

    for series_id, group in df.groupby("series_id"):
        valid_dates = group["observation_date"].dropna()
        valid_values = group["value"].dropna()

        duplicate_dates = int(
            group["observation_date"].duplicated().sum()
        )

        invalid_dates = int(
            group["observation_date"].isna().sum()
        )

        missing_values = int(group["value"].isna().sum())

        invalid_nonpositive = int(
            (valid_values <= 0).sum()
        )

        results.append({
            "series_id": series_id,
            "rows": len(group),
            "valid_values": len(valid_values),
            "missing_values": missing_values,
            "invalid_dates": invalid_dates,
            "duplicate_dates": duplicate_dates,
            "nonpositive_values": invalid_nonpositive,
            "first_date": (
                valid_dates.min() if len(valid_dates) else pd.NaT
            ),
            "last_date": (
                valid_dates.max() if len(valid_dates) else pd.NaT
            ),
            "minimum": (
                valid_values.min() if len(valid_values) else np.nan
            ),
            "maximum": (
                valid_values.max() if len(valid_values) else np.nan
            )
        })

    report = pd.DataFrame(results)
    print(report.to_string(index=False))

    report.to_csv(
        OUTPUT_DIR / "fred_validation_summary.csv",
        index=False
    )

    return report


def analyze_eia_overlap(fred, eia):
    print("\nEIA–FRED DATE COVERAGE")
    print("=" * 65)

    fred_valid = fred.dropna(
        subset=["observation_date", "value"]
    )

    eia_valid = eia.dropna(
        subset=["observation_date", "price"]
    )

    results = []

    for benchmark, eia_group in eia_valid.groupby("benchmark"):
        eia_dates = set(eia_group["observation_date"].unique())

        for series_id, fred_group in fred_valid.groupby("series_id"):
            fred_dates = set(
                fred_group["observation_date"].unique()
            )

            overlap = eia_dates.intersection(fred_dates)

            if not fred_dates:
                continue

            fred_start = min(fred_dates)
            fred_end = max(fred_dates)

            eia_dates_in_fred_period = {
                date for date in eia_dates
                if fred_start <= date <= fred_end
            }

            overlap_count = len(overlap)

            results.append({
                "benchmark": benchmark,
                "series_id": series_id,
                "eia_unique_dates": len(eia_dates),
                "fred_valid_dates": len(fred_dates),
                "overlapping_dates": overlap_count,
                "overlap_pct_of_full_eia": (
                    overlap_count / len(eia_dates) * 100
                    if eia_dates else 0
                ),
                "overlap_pct_within_fred_period": (
                    overlap_count / len(eia_dates_in_fred_period) * 100
                    if eia_dates_in_fred_period else 0
                ),
                "fred_first_date": fred_start,
                "fred_last_date": fred_end,
                "first_overlap": (
                    min(overlap) if overlap else pd.NaT
                ),
                "last_overlap": (
                    max(overlap) if overlap else pd.NaT
                )
            })

    report = pd.DataFrame(results)

    if not report.empty:
        report = report.sort_values(
            ["benchmark", "series_id"]
        )

        print(report.to_string(index=False))

    report.to_csv(
        OUTPUT_DIR / "eia_fred_coverage.csv",
        index=False
    )

    return report


def main():
    print("Loading FRED and EIA datasets...")

    fred = load_fred()
    eia = load_eia()

    print(f"\nFRED rows: {len(fred):,}")
    print(f"EIA rows: {len(eia):,}")

    print("\nFRED columns:", list(fred.columns))
    print("EIA columns:", list(eia.columns))

    fred_report = validate_fred(fred)
    overlap_report = analyze_eia_overlap(fred, eia)

    print("\n" + "=" * 65)
    print("FRED VALIDATION COMPLETED")
    print("=" * 65)

    print(f"FRED series checked: {len(fred_report)}")
    print(f"Coverage comparisons: {len(overlap_report)}")
    print(f"Reports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
