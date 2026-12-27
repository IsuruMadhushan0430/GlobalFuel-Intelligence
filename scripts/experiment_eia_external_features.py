
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore", category=UserWarning)

INPUT_FILE = Path(
    "data/processed/eia_fred/"
    "eia_fred_forecasting_dataset.parquet"
)

OUTPUT_DIR = Path(
    "reports/eia_external_feature_experiment"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2006-01-01"
RANDOM_STATE = 42

EXTERNAL_FEATURES = [
    "fred_DGS10",
    "fred_DGS10_age_days",
    "fred_DTWEXBGS",
    "fred_DTWEXBGS_age_days",
    "fred_VIXCLS",
    "fred_VIXCLS_age_days"
]

EXPERIMENTS = {
    "price_only": {
        "description": "Historical EIA price features only"
    },
    "price_plus_fred": {
        "description": "Historical EIA features plus FRED indicators"
    }
}


def rebuild_common_period_splits(df):
    """
    Rebuild chronological splits after restricting
    the dataset to the common 2006+ evaluation period.
    """

    df = df.copy()

    df["observation_date"] = pd.to_datetime(
        df["observation_date"]
    )

    df["dataset_split"] = None

    for benchmark, group in df.groupby("benchmark"):
        group = group.sort_values(
            "observation_date"
        )

        n = len(group)

        train_end = int(n * 0.70)
        validation_end = int(n * 0.85)

        train_indices = group.index[:train_end]
        validation_indices = group.index[
            train_end:validation_end
        ]
        test_indices = group.index[validation_end:]

        df.loc[train_indices, "dataset_split"] = "train"
        df.loc[validation_indices, "dataset_split"] = "validation"
        df.loc[test_indices, "dataset_split"] = "test"

    return df


def get_feature_columns(df, include_fred):
    excluded = {
        "observation_date",
        "target_date",
        "target_price",
        "benchmark",
        "experiment_split",
        "split",
        "data_split",
        "dataset_split",
        "set",
        "partition",
        "series_code",
        "series_description",
        "source",
        "source_url",
        "retrieved_at_utc",
        "fred_vintage_policy"
    }

    excluded.update(
        column for column in df.columns
        if column.startswith("target_")
    )

    if not include_fred:
        excluded.update(
            column for column in df.columns
            if column.startswith("fred_")
        )

    else:
        # Keep only the intended external indicators and their ages.
        excluded.update(
            column for column in df.columns
            if column.startswith("fred_")
            and column not in EXTERNAL_FEATURES
        )

    features = [
        column for column in df.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(df[column])
    ]

    if not features:
        raise ValueError("No numeric model features were identified.")

    return features


def model_candidates():
    candidates = []

    rf_configs = [
        {"n_estimators": 150, "max_depth": 8, "min_samples_leaf": 5},
        {"n_estimators": 150, "max_depth": 12, "min_samples_leaf": 5},
        {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 10}
    ]

    for config in rf_configs:
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                **config,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ])

        candidates.append(("RandomForest", config, model))

    hgb_configs = [
        {"max_iter": 100, "learning_rate": 0.05, "max_leaf_nodes": 15},
        {"max_iter": 150, "learning_rate": 0.05, "max_leaf_nodes": 15},
        {"max_iter": 100, "learning_rate": 0.08, "max_leaf_nodes": 31}
    ]

    for config in hgb_configs:
        model = HistGradientBoostingRegressor(
            **config,
            random_state=RANDOM_STATE,
            l2_regularization=1.0
        )

        candidates.append(("HistGradientBoosting", config, model))

    return candidates


def calculate_metrics(actual, predicted, current_price):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    current_price = np.asarray(current_price)

    direction_actual = np.sign(actual - current_price)
    direction_predicted = np.sign(predicted - current_price)

    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "directional_accuracy": np.mean(
            direction_actual == direction_predicted
        ) * 100
    }


def evaluate_predictions(
    benchmark,
    experiment,
    model_name,
    period,
    frame,
    predictions
):
    metrics = calculate_metrics(
        frame["target_price"],
        predictions,
        frame["price_value"]
    )

    return {
        "benchmark": benchmark,
        "experiment": experiment,
        "model": model_name,
        "period": period,
        "observations": len(frame),
        **metrics
    }


def run_experiment(
    benchmark,
    experiment_name,
    frame,
    feature_columns
):
    train = frame[
        frame["dataset_split"] == "train"
    ].copy()

    validation = frame[
        frame["dataset_split"] == "validation"
    ].copy()

    test = frame[
        frame["dataset_split"] == "test"
    ].copy()

    for name, part in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:
        if part.empty:
            raise ValueError(
                f"{benchmark}/{experiment_name}: "
                f"{name} partition is empty."
            )

    X_train = train[feature_columns]
    y_train = train["target_price"]

    X_validation = validation[feature_columns]
    y_validation = validation["target_price"]

    X_test = test[feature_columns]

    print(
        f"\n{benchmark} | {experiment_name} | "
        f"features={len(feature_columns)}"
    )

    print(
        f"Train={len(train):,}, "
        f"Validation={len(validation):,}, "
        f"Test={len(test):,}"
    )

    tuning_results = []
    best_model = None
    best_name = None
    best_config = None
    best_mae = float("inf")

    for model_name, config, model in model_candidates():
        model.fit(X_train, y_train)

        validation_predictions = model.predict(X_validation)

        validation_mae = mean_absolute_error(
            y_validation,
            validation_predictions
        )

        tuning_results.append({
            "benchmark": benchmark,
            "experiment": experiment_name,
            "model": model_name,
            "configuration": json.dumps(config),
            "validation_mae": validation_mae
        })

        print(
            f"{model_name}: validation MAE "
            f"{validation_mae:.4f}"
        )

        if validation_mae < best_mae:
            best_mae = validation_mae
            best_model = model
            best_name = model_name
            best_config = config

    # Refit the selected configuration on train + validation.
    train_validation = pd.concat(
        [train, validation],
        ignore_index=True
    )

    final_model = next(
        model for name, config, model in model_candidates()
        if name == best_name and config == best_config
    )

    final_model.fit(
        train_validation[feature_columns],
        train_validation["target_price"]
    )

    test_predictions = final_model.predict(X_test)

    selected_validation_model = best_model

    validation_predictions = selected_validation_model.predict(
        X_validation
    )

    records = []

    records.append(evaluate_predictions(
        benchmark,
        experiment_name,
        best_name,
        "validation",
        validation,
        validation_predictions
    ))

    records.append(evaluate_predictions(
        benchmark,
        experiment_name,
        best_name,
        "test",
        test,
        test_predictions
    ))

    prediction_frame = pd.DataFrame({
        "benchmark": benchmark,
        "experiment": experiment_name,
        "observation_date": test["observation_date"].values,
        "target_date": test["target_date"].values,
        "current_price": test["price_value"].values,
        "actual_price": test["target_price"].values,
        "predicted_price": test_predictions,
        "model": best_name
    })

    selected = {
        "benchmark": benchmark,
        "experiment": experiment_name,
        "selected_model": best_name,
        "selected_configuration": json.dumps(best_config),
        "validation_mae": best_mae,
        "feature_count": len(feature_columns),
        "feature_columns": json.dumps(feature_columns)
    }

    return records, tuning_results, prediction_frame, selected


def main():
    print("Loading EIA–FRED forecasting dataset...")

    df = pd.read_parquet(INPUT_FILE)

    required = {
        "observation_date",
        "benchmark",
        "target_date",
        "target_price",
        "price_value"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df = df.copy()

    df["observation_date"] = pd.to_datetime(
        df["observation_date"]
    )

    df["target_date"] = pd.to_datetime(
        df["target_date"]
    )

    df["target_price"] = pd.to_numeric(
        df["target_price"], errors="coerce"
    )

    df["price_value"] = pd.to_numeric(
        df["price_value"], errors="coerce"
    )

    # Use one common post-2006 evaluation population.
    df = df[
        df["observation_date"] >= START_DATE
    ].copy()

    df = df.dropna(
        subset=[
            "observation_date",
            "target_date",
            "target_price",
            "price_value"
        ]
    )

    missing_external = [
        column for column in EXTERNAL_FEATURES
        if column not in df.columns
    ]

    if missing_external:
        raise ValueError(
            f"Missing external features: {missing_external}"
        )

    # Require all three indicators and age features for every
    # experiment, so comparisons use exactly the same observations.
    df = df.dropna(
        subset=EXTERNAL_FEATURES
    )

    df = rebuild_common_period_splits(df)

    print(f"\nCommon evaluation rows: {len(df):,}")
    print(
        "Evaluation period:",
        df["observation_date"].min().date(),
        "to",
        df["observation_date"].max().date()
    )

    all_metrics = []
    all_tuning = []
    all_predictions = []
    all_selected = []

    for benchmark, group in df.groupby("benchmark"):
        group = group.sort_values(
            "observation_date"
        ).reset_index(drop=True)

        for experiment_name, config in EXPERIMENTS.items():
            include_fred = (
                experiment_name == "price_plus_fred"
            )

            features = get_feature_columns(
                group,
                include_fred
            )

            metrics, tuning, predictions, selected = run_experiment(
                benchmark,
                experiment_name,
                group,
                features
            )

            all_metrics.extend(metrics)
            all_tuning.extend(tuning)
            all_predictions.append(predictions)
            all_selected.append(selected)

    metrics_df = pd.DataFrame(all_metrics)
    tuning_df = pd.DataFrame(all_tuning)
    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )
    selected_df = pd.DataFrame(all_selected)

    # Naive forecast: next available EIA price equals current price.
    naive_records = []

    for benchmark, group in df.groupby("benchmark"):
        for period in ["validation", "test"]:
            subset = group[
                group["dataset_split"] == period
            ]

            naive_records.append(
                evaluate_predictions(
                    benchmark,
                    "naive_baseline",
                    "Naive",
                    period,
                    subset,
                    subset["price_value"]
                )
            )

    metrics_df = pd.concat(
        [metrics_df, pd.DataFrame(naive_records)],
        ignore_index=True
    )

    metrics_df.to_csv(
        OUTPUT_DIR / "experiment_metrics.csv",
        index=False
    )

    tuning_df.to_csv(
        OUTPUT_DIR / "validation_tuning_results.csv",
        index=False
    )

    predictions_df.to_parquet(
        OUTPUT_DIR / "test_predictions.parquet",
        index=False
    )

    selected_df.to_csv(
        OUTPUT_DIR / "selected_models.csv",
        index=False
    )

    # Pivot test MAE for direct model comparison.
    test_comparison = metrics_df[
        metrics_df["period"] == "test"
    ].pivot_table(
        index="benchmark",
        columns="experiment",
        values="mae"
    ).reset_index()

    test_comparison.to_csv(
        OUTPUT_DIR / "test_mae_comparison.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("EXTERNAL FEATURE EXPERIMENT COMPLETED")
    print("=" * 75)

    print("\nTEST METRICS")
    print(
        metrics_df[
            metrics_df["period"] == "test"
        ].to_string(index=False)
    )

    print("\nTEST MAE COMPARISON")
    print(test_comparison.to_string(index=False))

    print("\nSELECTED MODELS")
    print(selected_df[
        [
            "benchmark",
            "experiment",
            "selected_model",
            "selected_configuration",
            "validation_mae"
        ]
    ].to_string(index=False))

    print(f"\nReports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
