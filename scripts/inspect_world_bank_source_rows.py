from pathlib import Path
import pandas as pd

EXCEL_FILE = Path(
    "data/raw/world_bank/Global_Fuel_Prices_Database.xlsx"
)

DATE_START = pd.Timestamp("2000-01-01")


def load_sheet(sheet_name):
    return pd.read_excel(
        EXCEL_FILE,
        sheet_name=sheet_name,
    )


def get_date_columns(df):
    result = []

    for col in df.columns:
        parsed = pd.to_datetime(col, errors="coerce")

        if pd.notna(parsed) and DATE_START <= parsed <= pd.Timestamp("2035-12-31"):
            result.append(col)

    return result


def inspect_row(sheet_name, excel_row):
    df = load_sheet(sheet_name)
    date_columns = get_date_columns(df)

    row_index = excel_row - 2

    if row_index < 0 or row_index >= len(df):
        print(f"Invalid row: {sheet_name}, Excel row {excel_row}")
        return

    row = df.iloc[row_index]

    print("\n" + "=" * 90)
    print(f"SHEET: {sheet_name} | EXCEL ROW: {excel_row}")
    print("=" * 90)

    print("\nMetadata fields:")
    metadata = row.drop(labels=date_columns, errors="ignore")
    print(metadata.dropna().to_string())

    values = pd.to_numeric(row[date_columns], errors="coerce")

    zero_dates = [
        pd.to_datetime(col)
        for col, value in zip(date_columns, values)
        if pd.notna(value) and value == 0
    ]

    nonzero_dates = [
        pd.to_datetime(col)
        for col, value in zip(date_columns, values)
        if pd.notna(value) and value != 0
    ]

    print("\nObservation summary:")
    print("Non-missing observations:", values.notna().sum())
    print("Zero observations:", len(zero_dates))

    if zero_dates:
        print("First zero month:", min(zero_dates))
        print("Last zero month:", max(zero_dates))

    if nonzero_dates:
        print("First non-zero month:", min(nonzero_dates))
        print("Last non-zero month:", max(nonzero_dates))

    print("\nFirst five date values:")
    print(row[date_columns[:5]].to_string())

    print("\nLast five date values:")
    print(row[date_columns[-5:]].to_string())


def compare_uzbekistan_rows():
    df = load_sheet("Regular Gasoline (below RON 95)")
    date_columns = get_date_columns(df)

    row_111 = df.iloc[111 - 2]
    row_112 = df.iloc[112 - 2]

    print("\n" + "=" * 90)
    print("UZBEKISTAN AI-91 SOURCE ROW COMPARISON")
    print("=" * 90)

    print("\nRow 111 metadata:")
    print(
        row_111.drop(labels=date_columns, errors="ignore")
        .dropna()
        .to_string()
    )

    print("\nRow 112 metadata:")
    print(
        row_112.drop(labels=date_columns, errors="ignore")
        .dropna()
        .to_string()
    )

    values_111 = pd.to_numeric(row_111[date_columns], errors="coerce")
    values_112 = pd.to_numeric(row_112[date_columns], errors="coerce")

    print("\nPrice values identical:", values_111.equals(values_112))
    print(
        "Different price columns:",
        int((values_111 != values_112).sum()),
    )

    print("\nNon-null date values in row 111:")
    print(values_111.dropna().to_string())

    print("\nNon-null date values in row 112:")
    print(values_112.dropna().to_string())


def main():
    # Missing unit records
    inspect_row("Diesel", 147)
    inspect_row("Kerosene", 4)

    # Duplicate Uzbekistan AI-91 records
    compare_uzbekistan_rows()

    # Zero-price records
    inspect_row("Diesel", 123)  # Nepal
    inspect_row("Diesel", 194)  # Venezuela
    inspect_row("LPG", 28)      # El Salvador
    inspect_row(
        "Regular Gasoline (below RON 95)",
        114,
    )  # Uzbekistan AI-92


if __name__ == "__main__":
    main()