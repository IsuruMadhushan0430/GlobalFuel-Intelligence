
from pathlib import Path
import pandas as pd

INPUT_FILE = Path("data/processed/world_bank_retail_fuel_prices.parquet")
OUTPUT_DIR = Path("data/processed")

def main():
    df = pd.read_parquet(INPUT_FILE)

    df["month_period"] = pd.PeriodIndex(
        df["observation_month"], freq="M"
    )

    zeros = df[df["is_zero_price"]].copy()

    if zeros.empty:
        print("No zero-price observations found.")
        return

    detail_columns = [
        "country", "entity_label", "product",
        "observation_date", "observation_month",
        "price_value", "unit", "source_sheet",
        "source_row_number", "quality_flag",
    ]

    # 1. Detailed zero-price observations
    details = zeros[detail_columns].sort_values(
        ["product", "entity_label", "observation_date"]
    )

    details.to_csv(
        OUTPUT_DIR / "world_bank_zero_price_details.csv",
        index=False,
    )

    # 2. Summary by affected series
    summary = (
        zeros.groupby(
            ["product", "entity_label", "unit"],
            dropna=False,
        )
        .agg(
            zero_observations=("price_value", "size"),
            first_zero_month=("observation_month", "min"),
            last_zero_month=("observation_month", "max"),
            source_rows=("source_row_number", "unique"),
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT_DIR / "world_bank_zero_price_summary.csv",
        index=False,
    )

    # 3. Surrounding price context
    context_frames = []

    for (product, entity), group in zeros.groupby(
        ["product", "entity_label"]
    ):
        start = group["month_period"].min()
        end = group["month_period"].max()

        series = df[
            (df["product"] == product)
            & (df["entity_label"] == entity)
        ].copy()

        context = series[
            (series["month_period"] >= start - 6)
            & (series["month_period"] <= end + 6)
        ].copy()

        context["zero_period"] = context["month_period"].between(
            start, end
        )

        context_frames.append(context)

    context_df = pd.concat(context_frames, ignore_index=True)

    context_df = context_df.drop(columns=["month_period"])

    context_df.to_csv(
        OUTPUT_DIR / "world_bank_zero_price_context.csv",
        index=False,
    )

    # 4. Display concise investigation results
    print("\n" + "=" * 75)
    print("WORLD BANK ZERO-PRICE INVESTIGATION")
    print("=" * 75)

    print("Total zero observations:", len(zeros))
    print("Affected series:", len(summary))

    print("\nAffected series:")
    print(summary.to_string(index=False))

    print("\nSurrounding price observations:")
    for (product, entity), group in context_df.groupby(
        ["product", "entity_label"]
    ):
        print(f"\n{product.upper()} | {entity}")
        print(
            group[
                [
                    "observation_month",
                    "price_value",
                    "unit",
                    "zero_period",
                ]
            ].to_string(index=False)
        )

    print("\nReports generated:")
    print("- world_bank_zero_price_details.csv")
    print("- world_bank_zero_price_summary.csv")
    print("- world_bank_zero_price_context.csv")


if __name__ == "__main__":
    main()
