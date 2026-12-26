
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

AUDIT_FILE = Path(
    "data/processed/world_bank_source_deduplication_audit.csv"
)

REQUIRED_COLUMNS = [
    "observation_date",
    "observation_month",
    "entity_label",
    "product",
    "product_variant",
    "price_value",
    "unit",
    "frequency",
    "is_zero_price",
    "quality_flag",
    "source",
    "source_sheet",
    "source_file",
    "source_row_number",
]

# These identify a particular observation series.
# Unit is important because the source can contain
# different currency representations for one entity.
KEY_COLUMNS = [
    "product",
    "entity_label",
    "unit",
    "observation_month",
]


def section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def validate_dataset(name, path):
    section(f"VALIDATING: {name.upper()}")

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

    print("\n1. Required column check")
    print("Missing columns:", missing_columns)

    if missing_columns:
        print("Cannot continue validation.")
        return

    # 2. Missing values
    print("\n2. Missing values")

    for col in [
        "observation_date",
        "observation_month",
        "entity_label",
        "product",
        "price_value",
        "unit",
        "source_row_number",
    ]:
        print(f"{col}: {df[col].isna().sum():,}")

    # Missing units are reported, not automatically treated
    # as invalid observations.
    missing_units = df["unit"].isna()

    print(
        "\nObservations with missing units:",
        missing_units.sum(),
    )

    if missing_units.any():
        print(
            df.loc[
                missing_units,
                [
                    "entity_label",
                    "product",
                    "observation_month",
                    "source_sheet",
                    "source_row_number",
                ],
            ]
            .drop_duplicates()
            .head(15)
            .to_string(index=False)
        )

    # 3. Duplicate observations
    print("\n3. Duplicate observation check")

    duplicates = df.duplicated(
        subset=KEY_COLUMNS,
        keep=False,
    )

    print("Duplicate rows:", duplicates.sum())

    if duplicates.any():
        print(
            df.loc[
                duplicates,
                KEY_COLUMNS + [
                    "price_value",
                    "source_row_number",
                ],
            ]
            .sort_values(KEY_COLUMNS)
            .head(30)
            .to_string(index=False)
        )

    # 4. Price validation
    print("\n4. Price validation")

    negative = df["price_value"] < 0
    zero = df["price_value"] == 0

    print("Negative prices:", negative.sum())
    print("Zero prices:", zero.sum())

    zero_flag_mismatch = (
        df["is_zero_price"] != zero
    )

    print(
        "Zero-price flag mismatches:",
        zero_flag_mismatch.sum(),
    )

    flagged_zero = df[
        df["quality_flag"] == "zero_price_requires_review"
    ]

    print(
        "Observations flagged for zero-price review:",
        len(flagged_zero),
    )

    if zero_flag_mismatch.any():
        print(
            df.loc[
                zero_flag_mismatch,
                [
                    "entity_label",
                    "observation_month",
                    "price_value",
                    "is_zero_price",
                    "quality_flag",
                ],
            ].head(20).to_string(index=False)
        )

    if negative.any():
        print(
            df.loc[
                negative,
                [
                    "entity_label",
                    "observation_month",
                    "price_value",
                ],
            ].head(20).to_string(index=False)
        )

    # 5. Date validation
    print("\n5. Date validation")

    print("First observation:", df["observation_date"].min())
    print("Last observation:", df["observation_date"].max())

    expected_month = (
        df["observation_date"]
        .dt.to_period("M")
        .astype(str)
    )

    month_mismatch = (
        expected_month != df["observation_month"]
    )

    print(
        "Observation-month mismatches:",
        month_mismatch.sum(),
    )

    day_distribution = (
        df["observation_date"]
        .dt.day
        .value_counts()
        .sort_index()
    )

    print("\nOriginal source date day distribution:")
    print(day_distribution.to_string())

    # 6. Monthly continuity
    print("\n6. Monthly continuity by series")

    continuity_issues = []

    for (product, entity, unit), group in df.groupby(
        ["product", "entity_label", "unit"],
        dropna=False,
    ):
        months = pd.PeriodIndex(
            group["observation_month"].dropna().unique(),
            freq="M",
        ).sort_values()

        if len(months) < 2:
            continue

        expected = pd.period_range(
            start=months.min(),
            end=months.max(),
            freq="M",
        )

        missing_months = expected.difference(months)

        if len(missing_months):
            continuity_issues.append({
                "product": product,
                "entity": entity,
                "unit": unit,
                "observed_months": len(months),
                "missing_months": len(missing_months),
                "examples": [
                    str(month)
                    for month in missing_months[:5]
                ],
            })

    print(
        "Series with missing months:",
        len(continuity_issues),
    )

    for issue in continuity_issues[:20]:
        print(issue)

    # 7. Product and unit combinations
    print("\n7. Product and unit combinations")

    print(
        df.groupby(
            ["product", "unit"],
            dropna=False,
        ).size().to_string()
    )

    # 8. Source provenance
    print("\n8. Source provenance")

    print(
        "Missing source sheet:",
        df["source_sheet"].isna().sum(),
    )

    print(
        "Missing source file:",
        df["source_file"].isna().sum(),
    )

    print(
        "Missing source row:",
        df["source_row_number"].isna().sum(),
    )

    # 9. Sri Lanka-specific checks
    if name == "sri_lanka":
        section("SRI LANKA METADATA")

        print("Countries:", df["country"].dropna().unique())
        print("Country codes:", df["country_code"].dropna().unique())
        print("Currencies:", df["currency_code"].dropna().unique())

        print("\nProduct variants:")

        print(
            df.groupby(
                ["product", "entity_label"],
                dropna=False,
            ).agg(
                observations=("price_value", "count"),
                first_date=("observation_date", "min"),
                last_date=("observation_date", "max"),
                unique_months=("observation_month", "nunique"),
            ).to_string()
        )

        print("\nSri Lanka unit consistency:")

        print(
            df.groupby(
                ["product", "unit"],
                dropna=False,
            ).size().to_string()
        )

        expected_variants = 5
        actual_variants = df[
            ["product", "entity_label"]
        ].drop_duplicates().shape[0]

        print(
            f"\nExpected product variants: {expected_variants}"
        )
        print(
            f"Actual product variants: {actual_variants}"
        )

    print("\nValidation inspection completed.")


def validate_deduplication_audit():
    section("VALIDATING DEDUPLICATION AUDIT")

    if not AUDIT_FILE.exists():
        print(f"ERROR: Audit file not found: {AUDIT_FILE}")
        return

    audit = pd.read_csv(AUDIT_FILE)

    print("Audit records:", len(audit))

    required = [
        "source_sheet",
        "excluded_source_row",
        "retained_source_row",
        "entity_label",
        "decision",
        "reason",
    ]

    missing = [
        col for col in required
        if col not in audit.columns
    ]

    print("Missing audit columns:", missing)

    if not missing:
        print("\nAudit records:")
        print(audit.to_string(index=False))

        print("\nUzbekistan AI-91 audit check:")

        matching = audit[
            (audit["excluded_source_row"] == 111)
            & (audit["retained_source_row"] == 112)
        ]

        print(
            "Expected duplicate decision found:",
            len(matching) == 1,
        )


def main():
    for name, path in FILES.items():
        validate_dataset(name, path)

    validate_deduplication_audit()


if __name__ == "__main__":
    main()
