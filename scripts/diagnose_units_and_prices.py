from pathlib import Path
import pandas as pd

FILE = Path("data/processed/world_bank_retail_fuel_prices.parquet")


def main():
    df = pd.read_parquet(FILE)

    print("=" * 80)
    print("MISSING UNIT INVESTIGATION")
    print("=" * 80)

    missing_units = df[df["unit"].isna() | df["unit"].astype(str).str.strip().eq("")]

    print("Missing unit rows:", len(missing_units))

    if not missing_units.empty:
        print(
            missing_units[
                [
                    "product",
                    "entity_label",
                    "observation_date",
                    "price_value",
                    "source_sheet",
                    "source_row_number",
                ]
            ].to_string(index=False)
        )

    print("\n" + "=" * 80)
    print("ZERO PRICE INVESTIGATION")
    print("=" * 80)

    zero_prices = df[df["price_value"].eq(0)]

    print("Zero-price rows:", len(zero_prices))

    if not zero_prices.empty:
        print(
            zero_prices[
                [
                    "product",
                    "entity_label",
                    "observation_date",
                    "price_value",
                    "unit",
                    "source_row_number",
                ]
            ].to_string(index=False)
        )

        print("\nZero prices grouped by product and entity:")

        print(
            zero_prices.groupby(
                ["product", "entity_label", "unit"],
                dropna=False,
            )
            .size()
            .reset_index(name="zero_count")
            .to_string(index=False)
        )

    print("\n" + "=" * 80)
    print("DUPLICATES AFTER INCLUDING UNIT")
    print("=" * 80)

    keys = [
        "product",
        "entity_label",
        "observation_date",
        "unit",
    ]

    duplicates = df[
        df.duplicated(subset=keys, keep=False)
    ].copy()

    print("Duplicate rows:", len(duplicates))

    if not duplicates.empty:
        print(
            duplicates[
                keys + [
                    "price_value",
                    "source_row_number",
                ]
            ]
            .sort_values(keys)
            .head(50)
            .to_string(index=False)
        )

    print("\n" + "=" * 80)
    print("MONTHLY COVERAGE USING UNIT")
    print("=" * 80)

    df["observation_month"] = (
        df["observation_date"].dt.to_period("M")
    )

    for (product, entity, unit), group in df.groupby(
        ["product", "entity_label", "unit"],
        dropna=False,
    ):
        months = group["observation_month"].drop_duplicates()

        if months.empty:
            continue

        expected = pd.period_range(
            months.min(),
            months.max(),
            freq="M",
        )

        missing = expected.difference(months)

        if len(missing):
            print(
                f"{product} | {entity} | {unit} | "
                f"observations={len(group)} | "
                f"unique_months={len(months)} | "
                f"missing_months={len(missing)}"
            )


if __name__ == "__main__":
    main()