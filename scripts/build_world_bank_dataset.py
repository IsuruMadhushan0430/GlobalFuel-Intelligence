
from pathlib import Path

import pandas as pd


SOURCE_FILE = Path(
    "data/raw/world_bank/Global_Fuel_Prices_Database.xlsx"
)

OUTPUT_DIR = Path("data/processed")

PRODUCT_SHEETS = {
    "Regular Gasoline (below RON 95)": "regular_gasoline",
    "Diesel": "diesel",
    "LPG": "lpg",
    "Kerosene": "kerosene",
}

SOURCE_NAME = "World Bank Global Fuel Prices Database"

# Verified duplicate-source decision:
# Excel row 111 is a duplicate of row 112 for Uzbekistan AI-91.
# All 37 overlapping observations are identical.
# Row 112 contains additional historical observations.
EXCLUDED_SOURCE_ROWS = {
    "Regular Gasoline (below RON 95)": {
        111: {
            "retained_row": 112,
            "reason": (
                "All 37 overlapping observations match row 112. "
                "Row 112 contains additional historical observations."
            ),
        }
    }
}


def identify_date_columns(df):
    result = {}

    for column in df.columns:
        parsed = pd.to_datetime(column, errors="coerce")

        if pd.notna(parsed) and 2000 <= parsed.year <= 2035:
            result[column] = parsed

    return result


def get_column(df, name):
    return next(
        (
            col for col in df.columns
            if str(col).strip().lower() == name.lower()
        ),
        None,
    )


def process_sheet(excel, sheet_name, product):
    print(f"\nProcessing: {sheet_name}")

    df = pd.read_excel(excel, sheet_name=sheet_name)

    date_columns = identify_date_columns(df)
    date_cols = list(date_columns.keys())

    if not date_cols:
        raise ValueError(
            f"No observation dates found in {sheet_name}"
        )

    label_col = df.columns[0]

    country_col = get_column(df, "country")
    country_code_col = get_column(df, "country code")
    units_col = get_column(df, "units")

    metadata_cols = [
        label_col,
        *[
            col for col in [
                country_col,
                country_code_col,
                units_col,
            ]
            if col is not None and col != label_col
        ],
    ]

    df = df[df[label_col].notna()].copy()

    # Preserve the original Excel row number.
    df["_source_row_number"] = df.index + 2

    # Remove only explicitly reviewed duplicate source rows.
    excluded_rows = EXCLUDED_SOURCE_ROWS.get(
        sheet_name, {}
    )

    if excluded_rows:
        df = df[
            ~df["_source_row_number"].isin(excluded_rows)
        ].copy()

    long_df = df.melt(
        id_vars=metadata_cols + ["_source_row_number"],
        value_vars=date_cols,
        var_name="original_date_column",
        value_name="price_value",
    )

    long_df["price_value"] = pd.to_numeric(
        long_df["price_value"],
        errors="coerce",
    )

    # Missing source observations remain absent from the
    # long-format dataset. They are not converted to zero.
    long_df = long_df.dropna(
        subset=["price_value"]
    ).copy()

    long_df["observation_date"] = (
        long_df["original_date_column"].map(date_columns)
    )

    # Keep original source date and add a calendar-month key.
    long_df["observation_month"] = (
        long_df["observation_date"]
        .dt.to_period("M")
        .astype(str)
    )

    long_df["entity_label"] = (
        long_df[label_col].astype("string").str.strip()
    )

    long_df["country"] = (
        long_df[country_col].astype("string").str.strip()
        if country_col is not None
        else pd.NA
    )

    long_df["country_code"] = (
        long_df[country_code_col].astype("string").str.strip()
        if country_code_col is not None
        else pd.NA
    )

    # Do not invent units when the source has no unit.
    long_df["unit"] = (
        long_df[units_col].astype("string").str.strip()
        if units_col is not None
        else pd.NA
    )

    long_df["product"] = product
    long_df["product_variant"] = long_df["entity_label"]

    # Currency remains unknown unless independently verified.
    long_df["currency_code"] = pd.NA
    long_df["currency_basis"] = "local_currency"

    # Verified Sri Lankan currency metadata.
    sri_lanka_mask = long_df["entity_label"].str.match(
        r"^Sri Lanka(?:\s|$)",
        case=False,
        na=False,
    )

    long_df.loc[sri_lanka_mask, "country"] = "Sri Lanka"
    long_df.loc[sri_lanka_mask, "country_code"] = "LKA"
    long_df.loc[sri_lanka_mask, "currency_code"] = "LKR"

    # Preserve suspicious values without silently changing them.
    long_df["is_zero_price"] = (
        long_df["price_value"] == 0
    )

    long_df["quality_flag"] = "none"

    long_df.loc[
        long_df["is_zero_price"],
        "quality_flag",
    ] = "zero_price_requires_review"

    long_df["source"] = SOURCE_NAME
    long_df["source_sheet"] = sheet_name
    long_df["source_file"] = SOURCE_FILE.name

    long_df["source_row_number"] = (
        long_df["_source_row_number"]
    )

    long_df["frequency"] = "monthly"

    output_columns = [
        "observation_date",
        "observation_month",
        "country",
        "country_code",
        "entity_label",
        "product",
        "product_variant",
        "price_value",
        "unit",
        "currency_code",
        "currency_basis",
        "frequency",
        "is_zero_price",
        "quality_flag",
        "source",
        "source_sheet",
        "source_file",
        "source_row_number",
    ]

    return long_df[output_columns]


def build_deduplication_audit():
    records = []

    for sheet_name, excluded in EXCLUDED_SOURCE_ROWS.items():
        for excluded_row, details in excluded.items():
            records.append({
                "source_sheet": sheet_name,
                "excluded_source_row": excluded_row,
                "retained_source_row": details["retained_row"],
                "entity_label": "Uzbekistan (AI-91)",
                "decision": "exclude_duplicate_from_curated_dataset",
                "reason": details["reason"],
            })

    return pd.DataFrame(records)


def main():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(SOURCE_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    excel = pd.ExcelFile(SOURCE_FILE)

    frames = []

    for sheet_name, product in PRODUCT_SHEETS.items():
        if sheet_name not in excel.sheet_names:
            print(f"Skipping missing sheet: {sheet_name}")
            continue

        processed = process_sheet(
            excel,
            sheet_name,
            product,
        )

        print(f"Valid observations: {len(processed):,}")

        frames.append(processed)

    if not frames:
        raise ValueError("No product sheets were processed.")

    dataset = pd.concat(
        frames,
        ignore_index=True,
    )

    dataset = dataset.sort_values(
        [
            "product",
            "entity_label",
            "observation_date",
            "source_row_number",
        ]
    ).reset_index(drop=True)

    explicit_match = (
        dataset["country"]
        .fillna("")
        .str.casefold()
        .eq("sri lanka")
    )

    label_match = dataset["entity_label"].str.match(
        r"^Sri Lanka(?:\s|$)",
        case=False,
        na=False,
    )

    sri_lanka = dataset[
        explicit_match | label_match
    ].copy()

    all_path = (
        OUTPUT_DIR / "world_bank_retail_fuel_prices.parquet"
    )

    sri_lanka_path = (
        OUTPUT_DIR / "world_bank_sri_lanka_fuel_prices.parquet"
    )

    audit_path = (
        OUTPUT_DIR / "world_bank_source_deduplication_audit.csv"
    )

    audit = build_deduplication_audit()

    dataset.to_parquet(all_path, index=False)
    sri_lanka.to_parquet(sri_lanka_path, index=False)
    audit.to_csv(audit_path, index=False)

    print("\n" + "=" * 70)
    print("DATASET BUILD COMPLETED")
    print("=" * 70)

    print(f"All observations: {len(dataset):,}")
    print(f"Sri Lanka observations: {len(sri_lanka):,}")

    print("\nObservations by product:")
    print(dataset.groupby("product").size().to_string())

    print("\nZero-price observations:")
    print(
        dataset["is_zero_price"].sum()
    )

    print("\nObservations with missing units:")
    print(
        dataset["unit"].isna().sum()
    )

    print("\nSri Lanka observations by product and variant:")
    print(
        sri_lanka.groupby(
            ["product", "entity_label"]
        ).size().to_string()
    )

    print("\nDeduplication audit:")
    print(audit.to_string(index=False))

    print("\nOutput files:")
    print(all_path)
    print(sri_lanka_path)
    print(audit_path)


if __name__ == "__main__":
    main()
