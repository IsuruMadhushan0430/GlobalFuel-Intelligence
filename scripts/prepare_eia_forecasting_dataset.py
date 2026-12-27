
from pathlib import Path

import pandas as pd


SOURCE_FILE = Path(
    "data/processed/eia_daily_crude_spot_prices.parquet"
)

OUTPUT_DIR = Path("data/processed/eia_forecasting")

LAG_PERIODS = [1, 2, 3, 4, 5, 10, 19, 20]
ROLLING_WINDOWS = [5, 10, 20, 30]


def build_benchmark_features(group):
    group = group.sort_values("observation_date").copy()
    group = group.reset_index(drop=True)

    price = group["price_value"].astype(float)

    # Percentage returns are only meaningful when both prices are positive.
    previous_price = price.shift(1)
    valid_returns = (price > 0) & (previous_price > 0)

    group["return_pct"] = (
        price.div(previous_price).sub(1).mul(100)
    ).where(valid_returns)

    # Historical price lags.
    for lag in LAG_PERIODS:
        group[f"price_lag_{lag}"] = price.shift(lag)

    # Historical return lags.
    for lag in [1, 2, 3, 5, 10]:
        group[f"return_lag_{lag}"] = group["return_pct"].shift(lag)

    # Rolling price statistics. These include only information available
    # at the current observation date.
    for window in ROLLING_WINDOWS:
        group[f"price_mean_{window}"] = (
            price.rolling(window=window).mean()
        )
        group[f"price_std_{window}"] = (
            price.rolling(window=window).std()
        )

    # Rolling return volatility.
    for window in [5, 10, 20, 30]:
        group[f"return_volatility_{window}"] = (
            group["return_pct"].rolling(window=window).std()
        )

    # Calendar features for the current observation.
    group["year"] = group["observation_date"].dt.year
    group["month"] = group["observation_date"].dt.month
    group["quarter"] = group["observation_date"].dt.quarter
    group["day_of_week"] = group["observation_date"].dt.dayofweek

    # Next available observation is the prediction target.
    group["target_date"] = group["observation_date"].shift(-1)
    group["target_price"] = price.shift(-1)

    return group


def main():
    print("Loading EIA dataset...")

    df = pd.read_parquet(SOURCE_FILE)
    df["observation_date"] = pd.to_datetime(
        df["observation_date"]
    )

    print(f"Loaded {len(df):,} observations.")

    all_datasets = []
    summaries = []

    for benchmark, group in df.groupby("benchmark"):
        print(f"\nPreparing {benchmark}...")

        features = build_benchmark_features(group)

        # Remove rows that cannot form a complete feature/target record.
        features = features.dropna(
            subset=[
                "price_lag_20",
                "price_mean_30",
                "price_std_30",
                "return_volatility_30",
                "target_price",
                "target_date",
            ]
        ).copy()

        features = features.reset_index(drop=True)

        total = len(features)

        train_end = int(total * 0.70)
        validation_end = int(total * 0.85)

        features["dataset_split"] = "test"
        features.loc[:train_end - 1, "dataset_split"] = "train"
        features.loc[
            train_end:validation_end - 1,
            "dataset_split",
        ] = "validation"

        features["benchmark"] = benchmark

        all_datasets.append(features)

        summaries.append({
            "benchmark": benchmark,
            "total_samples": total,
            "train_samples": train_end,
            "validation_samples": validation_end - train_end,
            "test_samples": total - validation_end,
            "first_feature_date": str(
                features["observation_date"].min().date()
            ),
            "last_feature_date": str(
                features["observation_date"].max().date()
            ),
            "first_target_date": str(
                features["target_date"].min().date()
            ),
            "last_target_date": str(
                features["target_date"].max().date()
            ),
        })

        print(f"Samples: {total:,}")
        print(f"Training: {train_end:,}")
        print(f"Validation: {validation_end - train_end:,}")
        print(f"Testing: {total - validation_end:,}")

    final_df = pd.concat(all_datasets, ignore_index=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset_path = OUTPUT_DIR / "eia_forecasting_dataset.parquet"
    summary_path = OUTPUT_DIR / "eia_forecasting_split_summary.csv"

    final_df.to_parquet(dataset_path, index=False)

    pd.DataFrame(summaries).to_csv(
        summary_path,
        index=False,
    )

    print("\n" + "=" * 60)
    print("EIA FORECASTING DATASET PREPARATION COMPLETED")
    print("=" * 60)

    print(f"\nTotal samples: {len(final_df):,}")
    print("\nSplit distribution:")
    print(
        final_df.groupby(
            ["benchmark", "dataset_split"]
        ).size().to_string()
    )

    print("\nOutput files:")
    print(dataset_path)
    print(summary_path)


if __name__ == "__main__":
    main()
