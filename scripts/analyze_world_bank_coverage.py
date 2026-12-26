
import pandas as pd

FILE_PATH = (
    "data/raw/world_bank/"
    "Global_Fuel_Prices_Database.xlsx"
)

SHEETS = [
    "Regular Gasoline (below RON 95)",
    "Reg Gasoline (below RON 95) USD",
    "Diesel",
    "Diesel USD",
]


def inspect_sheet(sheet_name):
    print("\n" + "=" * 85)
    print(f"SHEET: {sheet_name}")
    print("=" * 85)

    df = pd.read_excel(
        FILE_PATH,
        sheet_name=sheet_name,
        header=0
    )

    # Identify date columns.
    date_columns = []

    for column in df.columns:
        parsed = pd.to_datetime(column, errors="coerce")

        if not pd.isna(parsed):
            date_columns.append(column)

    dates = pd.to_datetime(date_columns)

    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Date columns: {len(date_columns)}")

    if len(dates):
        print(f"First date column: {dates.min()}")
        print(f"Last date column: {dates.max()}")

    print("\nSri Lanka records:")

    # Search all text columns for Sri Lanka.
    text_df = df.astype(str)

    mask = text_df.apply(
        lambda column: column.str.contains(
            "Sri Lanka",
            case=False,
            na=False
        )
    ).any(axis=1)

    matches = df[mask]

    if matches.empty:
        print("No Sri Lanka records found.")
        return

    for index, row in matches.iterrows():
        print(f"\nRecord index: {index}")

        # Show descriptive columns.
        metadata = row.drop(labels=date_columns)

        print("Metadata:")
        print(metadata.to_string())

        # Convert observations to numeric values.
        prices = pd.to_numeric(
            row[date_columns],
            errors="coerce"
        )

        valid = prices.dropna()

        print(f"\nTotal date columns: {len(prices)}")
        print(f"Valid observations: {len(valid)}")
        print(f"Missing observations: {prices.isna().sum()}")

        if not valid.empty:
            valid_dates = pd.to_datetime(valid.index)

            print(f"First observed date: {valid_dates.min()}")
            print(f"Last observed date: {valid_dates.max()}")

        missing_dates = pd.to_datetime(
            prices[prices.isna()].index
        )

        print("\nFirst 10 missing dates:")
        print(list(missing_dates[:10]))

        print("\nFirst 5 observations:")
        print(valid.head().to_string())

        print("\nLast 5 observations:")
        print(valid.tail().to_string())


def main():
    for sheet in SHEETS:
        inspect_sheet(sheet)


if __name__ == "__main__":
    main()
