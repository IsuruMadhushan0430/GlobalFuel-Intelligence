
from pathlib import Path
import json
import pandas as pd

EIA_FILE = Path(
    "data/processed/eia_forecasting/"
    "eia_forecasting_dataset.parquet"
)

FRED_FILE = Path(
    "data/processed/fred/"
    "fred_daily_market_indicators.parquet"
)

OUTPUT_DIR = Path("data/processed/eia_fred")
REPORT_DIR = Path("reports/eia_fred")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

AVAILABILITY_LAG_DAYS = 1

EXPECTED_SERIES = [
    "DGS10",
    "DTWEXBGS",
    "VIXCLS"
]


def prepare_fred_series(fred, series_id):
    series = fred.loc[
        fred["series_id"] == series_id,
        ["observation_date", "value"]
    ].copy()

    series["observation_date"] = pd.to_datetime(
        series["observation_date"]
    )

    series["value"] = pd.to_numeric(
        series["value"], errors="coerce"
    )

    # Only valid published observations can be carried forward.
    series = series.dropna(
        subset=["observation_date", "value"]
    )

    series = series.sort_values("observation_date")

    if series["observation_date"].duplicated().any():
        raise ValueError(
            f"Duplicate FRED dates found for {series_id}"
        )

    series["available_date"] = (
        series["observation_date"]
        + pd.Timedelta(days=AVAILABILITY_LAG_DAYS)
    )

    series = series.rename(columns={
        "observation_date": f"fred_{series_id}_source_date",
        "value": f"fred_{series_id}"
    })

    return series


def main():
    print("Loading EIA forecasting and FRED datasets...")

    eia = pd.read_parquet(EIA_FILE)
    fred = pd.read_parquet(FRED_FILE)

    required_eia = {
        "observation_date",
        "benchmark",
        "target_date",
        "target_price"
    }

    required_fred = {
        "observation_date",
        "series_id",
        "value"
    }

    missing_eia = required_eia - set(eia.columns)
    missing_fred = required_fred - set(fred.columns)

    if missing_eia:
        raise ValueError(
            f"Missing EIA columns: {sorted(missing_eia)}"
        )

    if missing_fred:
        raise ValueError(
            f"Missing FRED columns: {sorted(missing_fred)}"
        )

    eia = eia.copy()
    eia["observation_date"] = pd.to_datetime(
        eia["observation_date"]
    )

    fred = fred.copy()
    fred["observation_date"] = pd.to_datetime(
        fred["observation_date"]
    )

    unknown = set(fred["series_id"].unique()) - set(EXPECTED_SERIES)

    if unknown:
        raise ValueError(
            f"Unexpected FRED series: {sorted(unknown)}"
        )

    missing_series = set(EXPECTED_SERIES) - set(
        fred["series_id"].unique()
    )

    if missing_series:
        raise ValueError(
            f"Missing expected FRED series: {sorted(missing_series)}"
        )

    output_groups = []
    coverage_results = []

    print(f"EIA forecasting rows: {len(eia):,}")
    print(f"FRED records: {len(fred):,}")
    print(
        f"Availability lag: "
        f"{AVAILABILITY_LAG_DAYS} calendar day(s)"
    )

    for benchmark, group in eia.groupby("benchmark"):
        print(f"\nProcessing {benchmark}...")

        result = group.copy()
        result = result.sort_values(
            "observation_date"
        ).reset_index(drop=True)

        for series_id in EXPECTED_SERIES:
            fred_series = prepare_fred_series(
                fred, series_id
            )

            value_col = f"fred_{series_id}"
            source_date_col = (
                f"fred_{series_id}_source_date"
            )

            result = pd.merge_asof(
                result.sort_values("observation_date"),
                fred_series.sort_values("available_date"),
                left_on="observation_date",
                right_on="available_date",
                direction="backward",
                allow_exact_matches=True
            )

            result[f"fred_{series_id}_age_days"] = (
                result["observation_date"]
                - result[source_date_col]
            ).dt.days

            result = result.drop(
                columns=["available_date"]
            )

            matched = int(result[value_col].notna().sum())

            coverage_pct = (
                matched / len(result) * 100
                if len(result) else 0
            )

            ages = result[
                f"fred_{series_id}_age_days"
            ].dropna()

            coverage_results.append({
                "benchmark": benchmark,
                "series_id": series_id,
                "eia_rows": len(result),
                "matched_rows": matched,
                "unmatched_rows": len(result) - matched,
                "coverage_pct": coverage_pct,
                "average_age_days": (
                    ages.mean() if len(ages) else None
                ),
                "maximum_age_days": (
                    ages.max() if len(ages) else None
                ),
                "first_matched_date": (
                    result.loc[
                        result[value_col].notna(),
                        "observation_date"
                    ].min()
                    if matched else None
                ),
                "last_matched_date": (
                    result.loc[
                        result[value_col].notna(),
                        "observation_date"
                    ].max()
                    if matched else None
                )
            })

            print(
                f"{series_id}: "
                f"{matched:,}/{len(result):,} matched "
                f"({coverage_pct:.2f}%)"
            )

        result["fred_availability_lag_days"] = (
            AVAILABILITY_LAG_DAYS
        )

        result["fred_vintage_policy"] = (
            "latest_downloaded_vintage_not_point_in_time"
        )

        output_groups.append(result)

    combined = pd.concat(
        output_groups,
        ignore_index=True
    )

    combined = combined.sort_values(
        ["benchmark", "observation_date"]
    ).reset_index(drop=True)

    coverage = pd.DataFrame(coverage_results)

    parquet_path = (
        OUTPUT_DIR / "eia_fred_forecasting_dataset.parquet"
    )

    csv_path = (
        OUTPUT_DIR / "eia_fred_forecasting_dataset.csv"
    )

    coverage_path = (
        REPORT_DIR / "fred_feature_coverage.csv"
    )

    policy_path = (
        REPORT_DIR / "fred_availability_policy.json"
    )

    combined.to_parquet(
        parquet_path,
        index=False
    )

    combined.to_csv(
        csv_path,
        index=False
    )

    coverage.to_csv(
        coverage_path,
        index=False
    )

    policy = {
        "availability_lag_days": AVAILABILITY_LAG_DAYS,
        "availability_lag_type": "calendar_days",
        "merge_method": "backward_asof",
        "missing_observation_policy": (
            "Carry forward latest valid observation; "
            "record source date and feature age."
        ),
        "vintage_policy": (
            "Latest downloaded FRED historical values; "
            "not point-in-time vintage data."
        ),
        "warning": (
            "Publication timestamps and historical data "
            "vintages have not yet been verified."
        )
    }

    with open(policy_path, "w", encoding="utf-8") as file:
        json.dump(policy, file, indent=4)

    print("\n" + "=" * 65)
    print("EIA–FRED FEATURE DATASET COMPLETED")
    print("=" * 65)

    print(f"Total rows: {len(combined):,}")
    print(f"Total columns: {len(combined.columns)}")
    print(f"Benchmarks: {combined['benchmark'].nunique()}")

    print("\nFEATURE COVERAGE")
    print(coverage.to_string(index=False))

    print("\nOUTPUTS")
    print(parquet_path)
    print(csv_path)
    print(coverage_path)
    print(policy_path)


if __name__ == "__main__":
    main()
