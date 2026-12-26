
from pathlib import Path
import pandas as pd

SOURCE = Path("data/processed/world_bank_retail_fuel_prices.parquet")
OUTPUT = Path("data/processed")

SERIES_KEYS = [
    "product",
    "entity_label",
    "source_sheet",
    "source_row_number",
]

def main():
    df = pd.read_parquet(SOURCE).copy()

    df["month_period"] = pd.PeriodIndex(
        df["observation_month"], freq="M"
    )

    # Assign an explicit treatment status to every observation.
    df["quality_exclusion_reason"] = ""

    zero_mask = df["is_zero_price"].fillna(False)
    missing_unit_mask = df["unit"].isna()
    missing_price_mask = df["price_value"].isna()

    df.loc[zero_mask, "quality_exclusion_reason"] += (
        "suspicious_zero_price;"
    )

    df.loc[missing_unit_mask, "quality_exclusion_reason"] += (
        "missing_unit;"
    )

    df.loc[missing_price_mask, "quality_exclusion_reason"] += (
        "missing_price;"
    )

    df["model_candidate"] = (
        ~zero_mask
        & ~missing_unit_mask
        & ~missing_price_mask
        & (df["price_value"] > 0)
    )

    df["analytical_status"] = "candidate"
    df.loc[~df["model_candidate"], "analytical_status"] = (
        "excluded_pending_review"
    )

    # Preserve every source observation in the analytical dataset.
    df.drop(columns=["month_period"]).to_parquet(
        OUTPUT / "world_bank_analytical_observations.parquet",
        index=False,
    )

    # Produce a series-level coverage and eligibility report.
    summaries = []

    for identity, group in df.groupby(SERIES_KEYS, dropna=False):
        months = pd.PeriodIndex(
            group["observation_month"].unique(), freq="M"
        ).sort_values()

        expected = pd.period_range(
            months.min(), months.max(), freq="M"
        )

        missing_months = expected.difference(months)

        record = dict(zip(SERIES_KEYS, identity))

        record.update({
            "country": group["country"].iloc[0],
            "unit": group["unit"].iloc[0],
            "currency_code": group["currency_code"].iloc[0],
            "first_month": str(months.min()),
            "last_month": str(months.max()),
            "observed_months": len(months),
            "expected_months": len(expected),
            "missing_months": len(missing_months),
            "coverage_ratio": round(
                len(months) / len(expected), 4
            ),
            "candidate_observations": int(
                group["model_candidate"].sum()
            ),
            "excluded_observations": int(
                (~group["model_candidate"]).sum()
            ),
        })

        count = record["candidate_observations"]

        if count >= 96:
            record["coverage_tier"] = "high"
        elif count >= 60:
            record["coverage_tier"] = "moderate"
        elif count >= 24:
            record["coverage_tier"] = "limited"
        else:
            record["coverage_tier"] = "insufficient"

        summaries.append(record)

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        OUTPUT / "world_bank_analytical_series_summary.csv",
        index=False,
    )

    # Separate Sri Lankan observations without changing their values.
    sri_lanka = df[df["country_code"] == "LKA"].copy()

    sri_lanka.drop(columns=["month_period"]).to_parquet(
        OUTPUT / "world_bank_sri_lanka_analytical.parquet",
        index=False,
    )

    print("\n" + "=" * 75)
    print("WORLD BANK ANALYTICAL DATASET PREPARATION")
    print("=" * 75)

    print("Total source observations:", len(df))
    print("Modeling candidates:", int(df["model_candidate"].sum()))
    print("Excluded pending review:", int((~df["model_candidate"]).sum()))

    print("\nCoverage tiers:")
    print(summary["coverage_tier"].value_counts().to_string())

    print("\nSri Lanka observations:", len(sri_lanka))
    print(
        "Sri Lanka modeling candidates:",
        int(sri_lanka["model_candidate"].sum()),
    )

    print("\nGenerated files:")
    print("- world_bank_analytical_observations.parquet")
    print("- world_bank_analytical_series_summary.csv")
    print("- world_bank_sri_lanka_analytical.parquet")


if __name__ == "__main__":
    main()
