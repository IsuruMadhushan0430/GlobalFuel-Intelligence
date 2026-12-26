
from pathlib import Path
import pandas as pd

EXCEL_FILE = Path(
    "data/raw/world_bank/Global_Fuel_Prices_Database.xlsx"
)

INTERNATIONAL_FILE = Path(
    "data/processed/world_bank_retail_fuel_prices.parquet"
)

SRI_LANKA_FILE = Path(
    "data/processed/world_bank_sri_lanka_fuel_prices.parquet"
)


def inspect_parquet_dates(path, name):
    df = pd.read_parquet(path)

    print("\n" + "=" * 80)
    print(f"DATE DIAGNOSTICS: {name}")
    print("=" * 80)

    df["year_month"] = (
        df["observation_date"].dt.to_period("M")
    )

    print("\nObservation date day distribution:")
    print(df["observation_date"].dt.day.value_counts().sort_index())

    print("\nUnique year-month counts by product:")
    print(
        df.groupby("product")["year_month"]
        .nunique()
        .to_string()
    )

    print("\nSeries-level monthly coverage:")

    for (product, entity), group in df.groupby(
        ["product", "entity_label"]
    ):
        months = group["year_month"].drop_duplicates()

        expected = pd.period_range(
            months.min(),
            months.max(),
            freq="M",
        )

        missing = expected.difference(months)

        if len(missing):
            print(
                f"{product} | {entity} | "
                f"observations={len(group)} | "
                f"unique_months={len(months)} | "
                f"missing_months={len(missing)}"
            )


def inspect_duplicates():
    df = pd.read_parquet(INTERNATIONAL_FILE)

    print("\n" + "=" * 80)
    print("INTERNATIONAL DUPLICATE INVESTIGATION")
    print("=" * 80)

    keys = [
        "product",
        "entity_label",
        "observation_date",
    ]

    duplicate_rows = df[
        df.duplicated(subset=keys, keep=False)
    ].copy()

    print("Duplicate rows:", len(duplicate_rows))

    if duplicate_rows.empty:
        return

    print("\nFirst 30 duplicate records:")
    print(
        duplicate_rows[
            keys + [
                "price_value",
                "unit",
                "source_row_number",
            ]
        ]
        .sort_values(keys)
        .head(30)
        .to_string(index=False)
    )

    print("\nDuplicate groups with different values:")
    group_summary = (
        duplicate_rows.groupby(keys)
        .agg(
            row_count=("price_value", "size"),
            distinct_prices=("price_value", "nunique"),
            distinct_units=("unit", "nunique"),
            distinct_source_rows=("source_row_number", "nunique"),
        )
        .reset_index()
    )

    print(
        group_summary[
            (group_summary["distinct_prices"] > 1)
            | (group_summary["distinct_units"] > 1)
        ]
        .head(30)
        .to_string(index=False)
    )


def inspect_excel_headers():
    excel = pd.ExcelFile(EXCEL_FILE)

    print("\n" + "=" * 80)
    print("ORIGINAL EXCEL DATE HEADER INVESTIGATION")
    print("=" * 80)

    for sheet in [
        "Regular Gasoline (below RON 95)",
        "Diesel",
        "LPG",
        "Kerosene",
    ]:
        df = pd.read_excel(excel, sheet_name=sheet)

        date_columns = []

        for col in df.columns:
            parsed = pd.to_datetime(col, errors="coerce")

            if pd.notna(parsed) and 2000 <= parsed.year <= 2035:
                date_columns.append(parsed)

        days = pd.Series([d.day for d in date_columns])

        print(f"\nSheet: {sheet}")
        print("Date column count:", len(date_columns))
        print("First 10 dates:", date_columns[:10])
        print("Last 10 dates:", date_columns[-10:])
        print("Day-of-month distribution:")
        print(days.value_counts().sort_index().to_string())


def inspect_sri_lanka():
    df = pd.read_parquet(SRI_LANKA_FILE)

    print("\n" + "=" * 80)
    print("SRI LANKA MONTHLY OBSERVATION CHECK")
    print("=" * 80)

    for (product, entity), group in df.groupby(
        ["product", "entity_label"]
    ):
        group = group.sort_values("observation_date")

        print(f"\n{product} | {entity}")
        print("Rows:", len(group))
        print("Unique months:", group["observation_date"].dt.to_period("M").nunique())
        print("First date:", group["observation_date"].min())
        print("Last date:", group["observation_date"].max())

        print("First five observations:")
        print(
            group[
                ["observation_date", "price_value", "unit"]
            ].head().to_string(index=False)
        )

        print("Last five observations:")
        print(
            group[
                ["observation_date", "price_value", "unit"]
            ].tail().to_string(index=False)
        )


def main():
    inspect_excel_headers()
    inspect_parquet_dates(INTERNATIONAL_FILE, "INTERNATIONAL")
    inspect_parquet_dates(SRI_LANKA_FILE, "SRI LANKA")
    inspect_sri_lanka()
    inspect_duplicates()


if __name__ == "__main__":
    main()
