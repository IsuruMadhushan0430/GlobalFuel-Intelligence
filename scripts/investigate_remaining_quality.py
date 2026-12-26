
from pathlib import Path
import pandas as pd

INPUT = Path("data/processed/world_bank_retail_fuel_prices.parquet")
OUTPUT = Path("data/processed")

def main():
    df = pd.read_parquet(INPUT)

    # Identify each source series using its original provenance.
    keys = [
        "product",
        "entity_label",
        "source_sheet",
        "source_row_number",
    ]

    # --------------------------------------------------
    # 1. Missing-unit investigation
    # --------------------------------------------------
    missing_units = df[df["unit"].isna()].copy()

    missing_unit_summary = (
        missing_units.groupby(keys, dropna=False)
        .agg(
            missing_observations=("price_value", "size"),
            first_month=("observation_month", "min"),
            last_month=("observation_month", "max"),
        )
        .reset_index()
    )

    missing_units.to_csv(
        OUTPUT / "world_bank_missing_unit_details.csv",
        index=False,
    )

    missing_unit_summary.to_csv(
        OUTPUT / "world_bank_missing_unit_summary.csv",
        index=False,
    )

    # --------------------------------------------------
    # 2. Missing-month investigation
    # --------------------------------------------------
    gap_records = []

    for identity, group in df.groupby(keys, dropna=False):
        months = pd.PeriodIndex(
            group["observation_month"].unique(),
            freq="M",
        ).sort_values()

        if len(months) == 0:
            continue

        expected = pd.period_range(
            start=months.min(),
            end=months.max(),
            freq="M",
        )

        missing = expected.difference(months)

        if len(missing) > 0:
            record = dict(zip(keys, identity))
            record.update({
                "first_month": str(months.min()),
                "last_month": str(months.max()),
                "observed_months": len(months),
                "expected_months": len(expected),
                "missing_month_count": len(missing),
                "missing_months": ", ".join(map(str, missing)),
            })
            gap_records.append(record)

    gaps = pd.DataFrame(gap_records)

    if gaps.empty:
        print("No missing-month gaps found.")
    else:
        gaps = gaps.sort_values(
            ["product", "entity_label"]
        )
        gaps.to_csv(
            OUTPUT / "world_bank_missing_month_summary.csv",
            index=False,
        )

    # --------------------------------------------------
    # 3. Final report
    # --------------------------------------------------
    print("\n" + "=" * 75)
    print("REMAINING WORLD BANK DATA QUALITY INVESTIGATION")
    print("=" * 75)

    print("\nMISSING UNITS")
    print("Affected observations:", len(missing_units))
    print("Affected source series:", len(missing_unit_summary))
    if not missing_unit_summary.empty:
        print(missing_unit_summary.to_string(index=False))

    print("\nMISSING MONTHS")
    print("Affected source series:", len(gaps))
    if not gaps.empty:
        print(
            "Total missing months across series:",
            gaps["missing_month_count"].sum(),
        )
        print("\nLargest gaps:")
        print(
            gaps.sort_values(
                "missing_month_count",
                ascending=False,
            ).head(15).to_string(index=False)
        )

    print("\nREPORTS GENERATED")
    print("- world_bank_missing_unit_details.csv")
    print("- world_bank_missing_unit_summary.csv")
    print("- world_bank_missing_month_summary.csv")


if __name__ == "__main__":
    main()
