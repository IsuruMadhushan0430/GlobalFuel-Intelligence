
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import requests

RAW_DIR = Path("data/raw/fred")
PROCESSED_DIR = Path("data/processed/fred")

SERIES = {
    "DTWEXBGS": {
        "name": "Nominal Broad U.S. Dollar Index",
        "units": "Index Jan 2006=100",
        "frequency": "Daily",
        "source": "Federal Reserve Board",
    },
    "DGS10": {
        "name": "10-Year Treasury Constant Maturity Rate",
        "units": "Percent",
        "frequency": "Daily",
        "source": "Federal Reserve Board",
    },
    "VIXCLS": {
        "name": "CBOE Volatility Index",
        "units": "Index",
        "frequency": "Daily close",
        "source": "Chicago Board Options Exchange",
    },
}

BASE_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def download_series(series_id, metadata):
    url = BASE_URL

    response = requests.get(
        url,
        params={"id": series_id},
        headers={"User-Agent": "GlobalFuel-Intelligence/1.0"},
        timeout=60,
    )

    response.raise_for_status()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    raw_file = RAW_DIR / f"{series_id}.csv"
    raw_file.write_bytes(response.content)

    from io import BytesIO

    df = pd.read_csv(BytesIO(response.content))

    date_column = next(
        (c for c in df.columns if c.upper() in
         ["DATE", "OBSERVATION_DATE"]),
        None
    )

    if date_column is None:
        raise ValueError(
            f"Date column not found for {series_id}: {list(df.columns)}"
        )

    value_columns = [c for c in df.columns if c != date_column]

    if not value_columns:
        raise ValueError(f"No value column found for {series_id}")

    value_column = value_columns[0]

    df = df.rename(
        columns={
            date_column: "observation_date",
            value_column: "value",
        }
    )

    df["observation_date"] = pd.to_datetime(
        df["observation_date"],
        errors="coerce"
    )

    df["value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    df = df.dropna(subset=["observation_date"])

    df["series_id"] = series_id
    df["series_name"] = metadata["name"]
    df["units"] = metadata["units"]
    df["frequency"] = metadata["frequency"]
    df["source"] = metadata["source"]
    df["source_url"] = (
        f"https://fred.stlouisfed.org/series/{series_id}"
    )
    df["retrieved_at_utc"] = datetime.now(
        timezone.utc
    ).isoformat()

    return df[
        [
            "observation_date",
            "series_id",
            "series_name",
            "value",
            "units",
            "frequency",
            "source",
            "source_url",
            "retrieved_at_utc",
        ]
    ]


def main():
    print("Downloading FRED daily market indicators...")

    frames = []

    for series_id, metadata in SERIES.items():
        print(f"\nDownloading {series_id}...")

        df = download_series(series_id, metadata)

        valid = df["value"].notna()

        print(f"Rows: {len(df):,}")
        print(f"Valid observations: {valid.sum():,}")
        print(f"Missing observations: {(~valid).sum():,}")
        print(
            f"Date range: {df['observation_date'].min().date()} "
            f"to {df['observation_date'].max().date()}"
        )

        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    combined = combined.sort_values(
        ["observation_date", "series_id"]
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    combined.to_parquet(
        PROCESSED_DIR / "fred_daily_market_indicators.parquet",
        index=False
    )

    combined.to_csv(
        PROCESSED_DIR / "fred_daily_market_indicators.csv",
        index=False
    )

    wide = combined.pivot(
        index="observation_date",
        columns="series_id",
        values="value"
    ).sort_index()

    wide.to_parquet(
        PROCESSED_DIR / "fred_daily_market_indicators_wide.parquet"
    )

    print("\n" + "=" * 60)
    print("FRED DATA INGESTION COMPLETED")
    print("=" * 60)

    print(f"Total records: {len(combined):,}")
    print(f"Unique dates: {combined['observation_date'].nunique():,}")
    print("\nCoverage:")
    print(
        combined.groupby("series_id").agg(
            observations=("value", "count"),
            first_date=("observation_date", "min"),
            last_date=("observation_date", "max"),
        ).to_string()
    )

    print(f"\nOutputs: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
