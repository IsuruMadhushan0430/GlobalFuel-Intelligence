
from pathlib import Path
import json

import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed"
    / "eia_daily_crude_spot_prices.parquet"
)

REPORT_DIR = ROOT / "data" / "processed" / "eia_validation"

EXPECTED_BENCHMARKS = {
    "Brent": "RBRTE",
    "WTI": "RWTC",
}

REQUIRED_COLUMNS = [
    "observation_date",
    "benchmark",
    "series_code",
    "price_value",
    "currency",
    "unit",
    "price_type",
    "frequency",
    "source",
    "retrieved_at_utc",
    "quality_flag",
]

VERIFIED_NEGATIVE_EVENT = {
    "observation_date": pd.Timestamp("2020-04-20"),
    "benchmark": "WTI",
    "price_value": -36.98,
    "quality_flag": "historical_negative_price_verified",
}


# --------------------------------------------------
# Validation
# --------------------------------------------------

def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(INPUT_FILE)

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["observation_date"] = pd.to_datetime(
        df["observation_date"],
        errors="coerce",
    )

    df["price_value"] = pd.to_numeric(
        df["price_value"],
        errors="coerce",
    )

    # --------------------------------------------------
    # 1. Structural checks
    # --------------------------------------------------

    invalid_dates = int(
        df["observation_date"].isna().sum()
    )

    missing_prices = int(
        df["price_value"].isna().sum()
    )

    duplicate_rows = int(
        df.duplicated(
            subset=["benchmark", "observation_date"]
        ).sum()
    )

    unexpected_benchmarks = sorted(
        set(df["benchmark"].dropna().unique())
        - set(EXPECTED_BENCHMARKS)
    )

    incorrect_series_codes = {}

    for benchmark, expected_code in EXPECTED_BENCHMARKS.items():

        actual_codes = sorted(
            df.loc[
                df["benchmark"] == benchmark,
                "series_code",
            ].dropna().unique().tolist()
        )

        if actual_codes != [expected_code]:
            incorrect_series_codes[benchmark] = actual_codes

    # --------------------------------------------------
    # 2. Quality flag checks
    # --------------------------------------------------

    non_positive = (
        df["price_value"].notna()
        & (df["price_value"] <= 0)
    )

    unexplained_non_positive = df[
        non_positive
        & (
            df["quality_flag"]
            != "historical_negative_price_verified"
        )
    ]

    verified_event = df[
        (df["benchmark"] == VERIFIED_NEGATIVE_EVENT["benchmark"])
        & (
            df["observation_date"]
            == VERIFIED_NEGATIVE_EVENT["observation_date"]
        )
        & (
            df["price_value"]
            == VERIFIED_NEGATIVE_EVENT["price_value"]
        )
        & (
            df["quality_flag"]
            == VERIFIED_NEGATIVE_EVENT["quality_flag"]
        )
    ]

    verified_event_count = len(verified_event)

    # Check that the verified event has not been duplicated.
    historical_event_valid = verified_event_count == 1

    # --------------------------------------------------
    # 3. Benchmark coverage and weekday gaps
    # --------------------------------------------------

    benchmark_summaries = []
    weekday_gap_records = []

    for benchmark, expected_code in EXPECTED_BENCHMARKS.items():

        group = (
            df[df["benchmark"] == benchmark]
            .dropna(subset=["observation_date"])
            .sort_values("observation_date")
        )

        if group.empty:
            benchmark_summaries.append({
                "benchmark": benchmark,
                "series_code": expected_code,
                "observations": 0,
                "first_date": None,
                "last_date": None,
                "missing_weekdays": None,
            })
            continue

        observed_dates = pd.DatetimeIndex(
            group["observation_date"].dt.normalize().unique()
        )

        expected_weekdays = pd.bdate_range(
            start=observed_dates.min(),
            end=observed_dates.max(),
        )

        missing_weekdays = expected_weekdays.difference(
            observed_dates
        )

        for missing_date in missing_weekdays:
            weekday_gap_records.append({
                "benchmark": benchmark,
                "series_code": expected_code,
                "candidate_missing_weekday": missing_date,
                "review_status": (
                    "possible_market_holiday_or_source_gap"
                ),
            })

        benchmark_summaries.append({
            "benchmark": benchmark,
            "series_code": expected_code,
            "observations": len(group),
            "first_date": observed_dates.min().date().isoformat(),
            "last_date": observed_dates.max().date().isoformat(),
            "missing_weekdays": len(missing_weekdays),
            "missing_prices": int(group["price_value"].isna().sum()),
            "negative_prices": int((group["price_value"] < 0).sum()),
            "zero_prices": int((group["price_value"] == 0).sum()),
        })

    # --------------------------------------------------
    # 4. Provenance checks
    # --------------------------------------------------

    provenance_columns = [
        "currency",
        "unit",
        "price_type",
        "frequency",
        "source",
        "retrieved_at_utc",
    ]

    provenance_missing = {
        col: int(df[col].isna().sum())
        for col in provenance_columns
    }

    # --------------------------------------------------
    # 5. Create detailed reports
    # --------------------------------------------------

    benchmark_df = pd.DataFrame(benchmark_summaries)

    gaps_df = pd.DataFrame(weekday_gap_records)

    flagged_df = df[
        df["quality_flag"] != "none"
    ].copy()

    benchmark_df.to_csv(
        REPORT_DIR / "eia_benchmark_summary.csv",
        index=False,
    )

    gaps_df.to_csv(
        REPORT_DIR / "eia_weekday_gap_candidates.csv",
        index=False,
    )

    flagged_df.to_csv(
        REPORT_DIR / "eia_quality_flags.csv",
        index=False,
    )

    # --------------------------------------------------
    # 6. Overall validation result
    # --------------------------------------------------

    checks = {
        "required_columns_present": len(missing_columns) == 0,
        "no_invalid_dates": invalid_dates == 0,
        "no_missing_prices": missing_prices == 0,
        "no_duplicate_benchmark_dates": duplicate_rows == 0,
        "expected_benchmarks_only": len(unexpected_benchmarks) == 0,
        "correct_series_codes": len(incorrect_series_codes) == 0,
        "no_unexplained_non_positive_prices": (
            len(unexplained_non_positive) == 0
        ),
        "historical_negative_event_preserved": (
            historical_event_valid
        ),
    }

    overall_status = (
        "PASSED" if all(checks.values()) else "REVIEW_REQUIRED"
    )

    report = {
        "dataset": str(INPUT_FILE),
        "overall_status": overall_status,
        "total_observations": len(df),
        "benchmark_count": df["benchmark"].nunique(),
        "invalid_dates": invalid_dates,
        "missing_prices": missing_prices,
        "duplicate_benchmark_dates": duplicate_rows,
        "unexpected_benchmarks": unexpected_benchmarks,
        "incorrect_series_codes": incorrect_series_codes,
        "unexplained_non_positive_prices": len(
            unexplained_non_positive
        ),
        "verified_historical_negative_events": verified_event_count,
        "provenance_missing_values": provenance_missing,
        "checks": checks,
        "weekday_gap_candidates": len(gaps_df),
        "note": (
            "Weekday gaps are candidates for investigation, not "
            "confirmed missing observations. Market holidays and "
            "other non-trading days have not been excluded."
        ),
    }

    with open(
        REPORT_DIR / "eia_validation_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2, default=str)

    # --------------------------------------------------
    # 7. Terminal summary
    # --------------------------------------------------

    print("\nEIA DATASET VALIDATION")
    print("=" * 55)

    print(f"Overall status: {overall_status}")
    print(f"Total observations: {len(df):,}")
    print(f"Benchmarks: {df['benchmark'].nunique()}")

    print("\nSTRUCTURAL CHECKS")
    print("-" * 55)

    for check, passed in checks.items():
        print(f"{check}: {'PASS' if passed else 'FAIL'}")

    print("\nBENCHMARK SUMMARY")
    print("-" * 55)

    print(benchmark_df.to_string(index=False))

    print("\nQUALITY REVIEW")
    print("-" * 55)

    print(
        "Verified historical negative events:",
        verified_event_count,
    )

    print(
        "Unexplained non-positive prices:",
        len(unexplained_non_positive),
    )

    print(
        "Possible weekday gaps requiring investigation:",
        len(gaps_df),
    )

    print("\nPROVENANCE MISSING VALUES")
    print("-" * 55)

    for column, count in provenance_missing.items():
        print(f"{column}: {count}")

    print("\nREPORT FILES")
    print("-" * 55)

    for file in sorted(REPORT_DIR.iterdir()):
        print(file)

    print("\nValidation completed.")


if __name__ == "__main__":
    main()
