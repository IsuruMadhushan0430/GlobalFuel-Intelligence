
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("EIA_API_KEY")

API_URL = "https://api.eia.gov/v2/petroleum/pri/spt/data/"

PAGE_SIZE = 5000

SERIES = {
    "RBRTE": {
        "benchmark": "Brent",
        "description": "Europe Brent Spot Price FOB",
    },
    "RWTC": {
        "benchmark": "WTI",
        "description": "Cushing, Oklahoma WTI Spot Price FOB",
    },
}

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "eia"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# --------------------------------------------------
# Fetch one EIA series with pagination
# --------------------------------------------------

def fetch_series(series_code: str, retrieved_at: str):
    all_rows = []
    raw_pages = []
    offset = 0
    total_rows = None

    while total_rows is None or offset < total_rows:

        params = [
            ("frequency", "daily"),
            ("data[0]", "value"),
            ("facets[series][]", series_code),
            ("sort[0][column]", "period"),
            ("sort[0][direction]", "asc"),
            ("offset", str(offset)),
            ("length", str(PAGE_SIZE)),
        ]

        response = requests.get(
            API_URL,
            params=params,
            headers={"X-Api-Key": API_KEY},
            timeout=60,
        )

        response.raise_for_status()
        payload = response.json()

        if "error" in payload:
            raise RuntimeError(
                f"EIA API error for {series_code}: {payload['error']}"
            )

        api_response = payload.get("response", {})
        rows = api_response.get("data", [])

        if total_rows is None:
            total_rows = int(api_response.get("total", 0))
            print(f"{series_code}: API reports {total_rows:,} observations")

        raw_pages.append(payload)
        all_rows.extend(rows)

        if not rows:
            break

        offset += len(rows)

        print(
            f"  Retrieved {len(all_rows):,} / "
            f"{total_rows:,} observations"
        )

    if total_rows is not None and len(all_rows) != total_rows:
        raise RuntimeError(
            f"Incomplete retrieval for {series_code}: "
            f"expected {total_rows}, received {len(all_rows)}"
        )

    records = []

    for row in all_rows:
        records.append({
            "observation_date": row.get("period"),
            "benchmark": SERIES[series_code]["benchmark"],
            "series_code": series_code,
            "series_description": SERIES[series_code]["description"],
            "price_value": row.get("value"),
            "source_unit": row.get("value-units"),
            "currency": "USD",
            "unit": "barrel",
            "price_type": "spot",
            "frequency": "daily",
            "source": "EIA",
            "source_dataset": "Petroleum Spot Prices",
            "source_url": API_URL,
            "retrieved_at_utc": retrieved_at,
        })

    return records, raw_pages


# --------------------------------------------------
# Main pipeline
# --------------------------------------------------

def main():

    if not API_KEY:
        raise RuntimeError(
            "EIA_API_KEY is missing. Add it to the project-root .env file."
        )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    retrieved_at = datetime.now(timezone.utc).isoformat()

    all_records = []
    raw_responses = {}

    print("\nStarting EIA crude oil price ingestion...\n")

    for series_code in SERIES:

        print(f"Fetching {SERIES[series_code]['benchmark']}...")

        records, raw_pages = fetch_series(
            series_code,
            retrieved_at,
        )

        all_records.extend(records)
        raw_responses[series_code] = raw_pages

        print(
            f"Completed {SERIES[series_code]['benchmark']}: "
            f"{len(records):,} observations\n"
        )

    # Preserve original API responses.
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    raw_file = RAW_DIR / f"eia_crude_spot_prices_{timestamp}.json"

    with open(raw_file, "w", encoding="utf-8") as file:
        json.dump(
            {
                "source": "EIA",
                "retrieved_at_utc": retrieved_at,
                "endpoint": API_URL,
                "responses": raw_responses,
            },
            file,
            indent=2,
        )

    # Build processed dataset.
    df = pd.DataFrame(all_records)

    if df.empty:
        raise RuntimeError("EIA returned no observations.")

    df["observation_date"] = pd.to_datetime(
        df["observation_date"],
        errors="coerce",
    )

    df["price_value"] = pd.to_numeric(
        df["price_value"],
        errors="coerce",
    )

    df = df.sort_values(
        ["benchmark", "observation_date"]
    ).reset_index(drop=True)

    # Structural validation.
    print("\nVALIDATION")
    print("-" * 50)

    invalid_dates = df["observation_date"].isna().sum()
    missing_prices = df["price_value"].isna().sum()

    duplicates = df.duplicated(
        subset=["benchmark", "observation_date"]
    ).sum()

    non_positive_prices = (
        df["quality_flag"] == "non_positive_price_requires_review"
    ).sum()

    print(f"Total observations: {len(df):,}")
    print(f"Benchmarks: {df['benchmark'].nunique()}")
    print(f"Invalid dates: {invalid_dates}")
    print(f"Missing prices: {missing_prices}")
    print(f"Duplicate benchmark/date rows: {duplicates}")
    print(f"Non-positive prices requiring review: {non_positive_prices}")

    if invalid_dates or duplicates:
        raise ValueError(
            "EIA dataset failed structural validation. "
            "Inspect the API response before proceeding."
        )

    # Preserve missing values; do not silently remove them.
    df["quality_flag"] = "none"

    df.loc[
        df["price_value"].isna(),
        "quality_flag",
    ] = "missing_price"

    # Negative WTI spot price on 20 April 2020:
    # Historically documented market event. Preserve the observation.
    known_negative_event = (
        (df["benchmark"] == "WTI")
        & (df["observation_date"] == pd.Timestamp("2020-04-20"))
        & (df["price_value"] == -36.98)
    )

    df.loc[
        df["price_value"].notna()
        & (df["price_value"] <= 0)
        & ~known_negative_event,
        "quality_flag",
    ] = "non_positive_price_requires_review"

    df.loc[
        known_negative_event,
        "quality_flag",
    ] = "historical_negative_price_verified"

    # Save processed datasets.
    parquet_file = (
        PROCESSED_DIR / "eia_daily_crude_spot_prices.parquet"
    )

    csv_file = (
        PROCESSED_DIR / "eia_daily_crude_spot_prices.csv"
    )

    df.to_parquet(parquet_file, index=False)
    df.to_csv(csv_file, index=False)

    # Summary.
    print("\nBENCHMARK SUMMARY")
    print("-" * 50)

    for benchmark, group in df.groupby("benchmark"):

        print(f"\n{benchmark}")
        print(f"Observations: {len(group):,}")
        print(f"First date: {group['observation_date'].min()}")
        print(f"Last date: {group['observation_date'].max()}")
        print(
            f"Missing prices: {group['price_value'].isna().sum()}"
        )

    print("\nFILES CREATED")
    print(f"Raw JSON: {raw_file}")
    print(f"Parquet:  {parquet_file}")
    print(f"CSV:      {csv_file}")

    print("\nEIA ingestion completed.")


if __name__ == "__main__":
    main()
