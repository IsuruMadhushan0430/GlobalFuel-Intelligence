
from pathlib import Path
import pandas as pd

FILES = {
    "international": Path(
        "data/processed/world_bank_retail_fuel_prices.parquet"
    ),
    "sri_lanka": Path(
        "data/processed/world_bank_sri_lanka_fuel_prices.parquet"
    ),
}

REQUIRED_COLUMNS = [
    "observation_date",
    "entity_label",
    "product",
    "price_value",
    "unit",
    "frequency",
    "source",
]


def validate_dataset(name, path):
    print("\n" + "=" * 75)
    print(f"VALIDATING: {name.upper()}")
    print("=" * 75)

    if not path.exists():
        print(f"ERROR: File not found: {path}")
        return

    df = pd.read_parquet(path)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    # 1. Required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    print("\n1. Missing required columns:", missing_columns)

    if missing_columns:
        return

    # 2. Missing values
    print("\n2. Missing values in required columns:")

    for col in REQUIRED_COLUMNS:
        print(f"{col}: {df[col].isna().sum():,}")

    # 3. Duplicate observations
    key_columns = [
        "product",
        "entity_label",
        "observation_date",
    ]

    duplicates = df.duplicated(
        subset=key_columns,
        keep=False,
    )

    print("\n3. Duplicate observation rows:", duplicates.sum())

    if duplicates.any():
        print(
            df.loc[duplicates, key_columns]
            .sort_values(key_columns)
            .head(20)
            .to_string(index=False)
        )

    # 4. Invalid prices
    negative = df["price_value"] < 0
    zero = df["price_value"] == 0

    print("\n4. Price checks:")
    print("Negative prices:", negative.sum())
    print("Zero prices:", zero.sum())

    if negative.any():
        print(df.loc[negative, key_columns + ["price_value"]])

    # 5. Date checks
    print("\n5. Date range:")
    print("First:", df["observation_date"].min())
    print("Last:", df["observation_date"].max())

    not_month_start = (
        df["observation_date"].dt.day != 1
    )

    print(
        "Dates not on first day of month:",
        not_month_start.sum(),
    )

    # 6. Series-level continuity
    print("\n6. Monthly continuity by series:")

    continuity_issues = []

    for (product, entity), group in df.groupby(
        ["product", "entity_label"]
    ):
        dates = (
            group["observation_date"]
            .drop_duplicates()
            .sort_values()
        )

        if len(dates) < 2:
            continue

        expected = pd.date_range(
            start=dates.min(),
            end=dates.max(),
            freq="MS",
        )

        missing_dates = expected.difference(dates)

        if len(missing_dates):
            continuity_issues.append({
                "product": product,
                "entity": entity,
                "missing_months": len(missing_dates),
                "examples": list(missing_dates[:5]),
            })

    print("Series with missing months:", len(continuity_issues))

    for issue in continuity_issues[:20]:
        print(issue)

    # 7. Units
    print("\n7. Product and unit combinations:")

    print(
        df.groupby(["product", "unit"])
        .size()
        .to_string()
    )

    # 8. Sri Lanka metadata check
    if name == "sri_lanka":
        print("\n8. Sri Lanka metadata:")

        print("Countries:", df["country"].dropna().unique())
        print("Country codes:", df["country_code"].dropna().unique())
        print("Currencies:", df["currency_code"].dropna().unique())

        print("\nProduct variants:")

        print(
            df.groupby(
                ["product", "entity_label"]
            ).agg(
                observations=("price_value", "count"),
                first_date=("observation_date", "min"),
                last_date=("observation_date", "max"),
            ).to_string()
        )

    print("\nValidation inspection completed.")


def main():
    for name, path in FILES.items():
        validate_dataset(name, path)


if __name__ == "__main__":
    main()
