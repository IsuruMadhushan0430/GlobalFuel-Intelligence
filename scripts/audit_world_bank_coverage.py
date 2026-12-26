
import re
import pandas as pd

FILE_PATH = (
    "data/raw/world_bank/"
    "Global_Fuel_Prices_Database.xlsx"
)

SHEETS = [
    "Regular Gasoline (below RON 95)",
    "Diesel",
    "LPG",
    "Kerosene",
]


def get_date_columns(df):
    date_columns = {}

    for column in df.columns:
        parsed = pd.to_datetime(column, errors="coerce")

        if pd.notna(parsed) and 2000 <= parsed.year <= 2035:
            date_columns[column] = parsed

    return date_columns


def get_country_name(value):
    """Extract country from labels such as Sri Lanka (Diesel)."""
    if pd.isna(value):
        return None

    value = str(value).strip()

    # Remove product descriptions in parentheses.
    return re.sub(r"\s*\([^)]*\)\s*$", "", value).strip()


def audit_sheet(excel, sheet_name):
    print("\n" + "=" * 75)
    print(f"PRODUCT SHEET: {sheet_name}")
    print("=" * 75)

    df = pd.read_excel(excel, sheet_name=sheet_name)

    date_columns = get_date_columns(df)
    date_cols = list(date_columns.keys())

    if not date_cols:
        print("No date columns identified.")
        return

    print(f"Total rows: {len(df)}")
    print(f"Date columns: {len(date_cols)}")
    print(f"First date: {min(date_columns.values()).date()}")
    print(f"Last date: {max(date_columns.values()).date()}")

    # Some sheets have an explicit Country column.
    country_col = next(
        (
            col for col in df.columns
            if str(col).strip().lower() == "country"
        ),
        None
    )

    if country_col:
        data = df[df[country_col].notna()].copy()
        data["_country"] = data[country_col].astype(str).str.strip()
        metadata_columns = [
            col for col in df.columns if col not in date_cols
        ]
    else:
        # Other sheets store the country/product label in column 1.
        label_col = df.columns[0]

        data = df[df[label_col].notna()].copy()
        data["_country"] = data[label_col].apply(get_country_name)

        metadata_columns = [
            col for col in df.columns if col not in date_cols
        ]

    data = data[data["_country"].notna() & (data["_country"] != "")]

    data["_valid_observations"] = (
        data[date_cols].notna().sum(axis=1)
    )

    data["_coverage_percent"] = (
        data["_valid_observations"] / len(date_cols) * 100
    )

    print(f"Country records: {len(data)}")
    print(f"Unique countries: {data['_country'].nunique()}")

    country_summary = (
        data.groupby("_country")
        .agg(
            records=("_valid_observations", "count"),
            average_valid_observations=(
                "_valid_observations", "mean"
            ),
            average_coverage_percent=(
                "_coverage_percent", "mean"
            ),
        )
        .sort_values(
            "average_coverage_percent",
            ascending=False
        )
    )

    print("\nTop 15 countries by average record coverage:")
    print(country_summary.head(15).round(2).to_string())

    print("\nSri Lanka records:")

    sri_lanka = data[
        data["_country"].str.casefold() == "sri lanka"
    ]

    if sri_lanka.empty:
        print("No Sri Lanka records.")
        return

    for _, row in sri_lanka.iterrows():
        print("\nMetadata:")
        print(row[metadata_columns].dropna().to_string())

        print(
            "Valid observations:",
            int(row["_valid_observations"])
        )

        print(
            "Coverage:",
            round(row["_coverage_percent"], 2),
            "%"
        )


def main():
    excel = pd.ExcelFile(FILE_PATH)

    for sheet in SHEETS:
        if sheet in excel.sheet_names:
            audit_sheet(excel, sheet)


if __name__ == "__main__":
    main()
