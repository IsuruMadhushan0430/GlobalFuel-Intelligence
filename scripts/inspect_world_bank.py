
import pandas as pd

FILE_PATH = (
    "data/raw/world_bank/"
    "Global_Fuel_Prices_Database.xlsx"
)

SHEETS_TO_INSPECT = [
    "Regular Gasoline (below RON 95)",
    "Reg Gasoline (below RON 95) USD",
    "Diesel",
    "Diesel USD",
    "LPG",
    "LPG USD",
    "Monthly ER - LC to USD",
]

def inspect_sheet(excel_file, sheet_name):
    print("\n" + "=" * 90)
    print(f"SHEET: {sheet_name}")
    print("=" * 90)

    df = pd.read_excel(
        excel_file,
        sheet_name=sheet_name,
        header=None
    )

    print(f"Dimensions: {df.shape}")

    print("\nFirst 8 rows (first 12 columns):")
    print(df.iloc[:8, :12].to_string(index=True, header=False))

    print("\nRows containing 'Sri Lanka':")

    found = False

    for index, row in df.iterrows():
        values = row.dropna().astype(str)

        matches = values[
            values.str.contains(
                "Sri Lanka",
                case=False,
                na=False
            )
        ]

        if not matches.empty:
            found = True
            print(f"\nRow index: {index}")
            print(row.dropna().to_string())

    if not found:
        print("No Sri Lanka match found in this sheet.")

def main():
    excel = pd.ExcelFile(FILE_PATH)

    for sheet in SHEETS_TO_INSPECT:
        if sheet in excel.sheet_names:
            inspect_sheet(FILE_PATH, sheet)

if __name__ == "__main__":
    main()
