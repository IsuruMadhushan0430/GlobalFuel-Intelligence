
import pandas as pd

FILE_PATH = "data/raw/world_bank/Global_Fuel_Prices_Database.xlsx"
SHEET_NAME = "Regular Gasoline (below RON 95)"

df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)

row_111 = df.iloc[111 - 2]
row_112 = df.iloc[112 - 2]

date_columns = [
    col for col in df.columns
    if pd.notna(pd.to_datetime(col, errors="coerce"))
]

comparison = pd.DataFrame({
    "observation_date": pd.to_datetime(date_columns),
    "row_111_price": [row_111[col] for col in date_columns],
    "row_112_price": [row_112[col] for col in date_columns],
})

# Compare only months where both rows have actual observations.
overlap = comparison.dropna(
    subset=["row_111_price", "row_112_price"]
).copy()

overlap["difference"] = (
    overlap["row_111_price"] - overlap["row_112_price"]
)

conflicts = overlap[overlap["difference"] != 0]

print("\n" + "=" * 80)
print("UZBEKISTAN AI-91: OVERLAPPING OBSERVATION COMPARISON")
print("=" * 80)

print(f"Row 111 observations: {row_111[date_columns].count()}")
print(f"Row 112 observations: {row_112[date_columns].count()}")
print(f"Overlapping months: {len(overlap)}")
print(f"Identical overlapping prices: {len(overlap) - len(conflicts)}")
print(f"Conflicting overlapping prices: {len(conflicts)}")

print("\nConflicting observations:")
print(
    conflicts[
        ["observation_date", "row_111_price", "row_112_price", "difference"]
    ].to_string(index=False)
)

print("\nSummary:")
if len(overlap) > 0:
    print(
        "Mean absolute price difference:",
        overlap["difference"].abs().mean()
    )
    print(
        "Maximum absolute price difference:",
        overlap["difference"].abs().max()
    )

print("\nSource row metadata:")
print("\nRow 111:")
print(row_111.drop(labels=date_columns).to_string())

print("\nRow 112:")
print(row_112.drop(labels=date_columns).to_string())
