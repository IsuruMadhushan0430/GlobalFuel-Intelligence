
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
    "reports/eia_individual_external_feature_experiment"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2006-01-01"
RANDOM_STATE = 42

ALL_EXTERNAL_FEATURES = [
    "fred_DGS10",
    "fred_DGS10_age_days",
    "fred_DTWEXBGS",
    "fred_DTWEXBGS_age_days",
    "fred_VIXCLS",
    "fred_VIXCLS_age_days"
]

EXPERIMENTS = {
    "price_only": [],
    "price_plus_dgs10": [
        "fred_DGS10",
        "fred_DGS10_age_days"
    ],
    "price_plus_dollar": [
        "fred_DTWEXBGS",
        "fred_DTWEXBGS_age_days"
    ],
    "price_plus_vix": [
        "fred_VIXCLS",
        "fred_VIXCLS_age_days"
    ]
}


def rebuild_common_period_splits(df):
    df = df.copy()
    df["dataset_split"] = None

    for benchmark, group in df.groupby("benchmark"):
        group = group.sort_values("observation_date")
        n = len(group)

        train_end = int(n * 0.70)
        validation_end = int(n * 0.85)

        df.loc[group.index[:train_end], "dataset_split"] = "train"

        df.loc[
            group.index[train_end:validation_end],
            "dataset_split"
        ] = "validation"

        df.loc[
            group.index[validation_end:],
            "dataset_split"
        ] = "test"

    return df


def get_feature_columns(df, selected_external_features):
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

    # Exclude all external features first.
    excluded.update(
        column for column in df.columns
        if column.startswith("fred_")
    )

    # Add back only the external features for this experiment.
    allowed = set(selected_external_features)

    features = [
        column for column in df.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(df[column])
    ]

    features.extend(
        column for column in selected_external_features
        if column in df.columns
    )

    features = list(dict.fromkeys(features))

    if not features:
        raise ValueError("No numeric features identified.")

    if not allowed.issubset(df.columns):
        raise ValueError("Some selected external features are missing.")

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
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(
                **config,
                random_state=RANDOM_STATE,
                l2_regularization=1.0
            ))
        ])

        candidates.append(("HistGradientBoosting", config, model))

    return candidates


def calculate_metrics(actual, predicted, current_price):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    current_price = np.asarray(current_price)

    actual_direction = np.sign(actual - current_price)
    predicted_direction = np.sign(predicted - current_price)

    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "directional_accuracy_pct": np.mean(
            actual_direction == predicted_direction
        ) * 100,
        "predicted_no_change_pct": np.mean(
            predicted_direction == 0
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

    if train.empty or validation.empty or test.empty:
        raise ValueError(f"Empty split: {benchmark}/{experiment_name}")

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

    # Refit selected configuration using training + validation.
    train_validation = pd.concat(
        [train, validation],
        ignore_index=True
    )

    final_model = next(
        model
        for name, config, model in model_candidates()
        if name == best_name and config == best_config
    )

    final_model.fit(
        train_validation[feature_columns],
        train_validation["target_price"]
    )

    test_predictions = final_model.predict(X_test)

    validation_predictions = best_model.predict(X_validation)

    metrics = [
        evaluate_predictions(
            benchmark,
            experiment_name,
            best_name,
            "validation",
            validation,
            validation_predictions
        ),
        evaluate_predictions(
            benchmark,
            experiment_name,
            best_name,
            "test",
            test,
            test_predictions
        )
    ]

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

    return metrics, tuning_results, prediction_frame, selected


def build_naive_predictions(df):
    records = []

    for benchmark, group in df.groupby("benchmark"):
        test = group[
            group["dataset_split"] == "test"
        ].copy()

        records.append(pd.DataFrame({
            "benchmark": benchmark,
            "experiment": "naive_baseline",
            "observation_date": test["observation_date"].values,
            "target_date": test["target_date"].values,
            "current_price": test["price_value"].values,
            "actual_price": test["target_price"].values,
            "predicted_price": test["price_value"].values,
            "model": "Naive"
        }))

    return pd.concat(records, ignore_index=True)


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
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()

    for column in ["observation_date", "target_date"]:
        df[column] = pd.to_datetime(df[column])

    for column in ["target_price", "price_value"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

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
        column for column in ALL_EXTERNAL_FEATURES
        if column not in df.columns
    ]

    if missing_external:
        raise ValueError(
            f"Missing external features: {missing_external}"
        )

    # Common complete-case population across all four experiments.
    # This ensures identical evaluation dates.
    df = df.dropna(subset=ALL_EXTERNAL_FEATURES)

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

        for experiment_name, external_features in EXPERIMENTS.items():
            features = get_feature_columns(
                group,
                external_features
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

    # Add naive baseline predictions and metrics.
    naive_predictions = build_naive_predictions(df)
    all_predictions.append(naive_predictions)

    naive_metrics = []

    for benchmark, group in df.groupby("benchmark"):
        for period in ["validation", "test"]:
            subset = group[
                group["dataset_split"] == period
            ]

            naive_metrics.append(
                evaluate_predictions(
                    benchmark,
                    "naive_baseline",
                    "Naive",
                    period,
                    subset,
                    subset["price_value"]
                )
            )

    all_metrics.extend(naive_metrics)

    metrics_df = pd.DataFrame(all_metrics)
    tuning_df = pd.DataFrame(all_tuning)
    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )
    selected_df = pd.DataFrame(all_selected)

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

    # Test MAE comparison.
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

    # Annual test performance.
    predictions_df["target_year"] = pd.to_datetime(
        predictions_df["target_date"]
    ).dt.year

    annual_results = []

    for (benchmark, experiment, year), group in (
        predictions_df.groupby(
            ["benchmark", "experiment", "target_year"]
        )
    ):
        annual_results.append({
            "benchmark": benchmark,
            "experiment": experiment,
            "year": year,
            "observations": len(group),
            "mae": mean_absolute_error(
                group["actual_price"],
                group["predicted_price"]
            ),
            "rmse": np.sqrt(mean_squared_error(
                group["actual_price"],
                group["predicted_price"]
            ))
        })

    annual_df = pd.DataFrame(annual_results)

    annual_df.to_csv(
        OUTPUT_DIR / "annual_test_performance.csv",
        index=False
    )

    # Paired absolute-error comparison against naive.
    error_frame = predictions_df.copy()

    error_frame["absolute_error"] = (
        error_frame["actual_price"]
        - error_frame["predicted_price"]
    ).abs()

    naive_errors = (
        error_frame[
            error_frame["experiment"] == "naive_baseline"
        ][
            ["benchmark", "observation_date", "absolute_error"]
        ]
        .rename(columns={"absolute_error": "naive_absolute_error"})
    )

    error_frame = error_frame.merge(
        naive_errors,
        on=["benchmark", "observation_date"],
        how="left",
        validate="many_to_one"
    )

    error_frame["mae_improvement_vs_naive"] = (
        error_frame["naive_absolute_error"]
        - error_frame["absolute_error"]
    )

    paired_summary = (
        error_frame[
            error_frame["experiment"] != "naive_baseline"
        ]
        .groupby(["benchmark", "experiment"])
        .agg(
            observations=("absolute_error", "size"),
            mean_model_absolute_error=("absolute_error", "mean"),
            mean_naive_absolute_error=("naive_absolute_error", "mean"),
            mean_absolute_error_improvement=(
                "mae_improvement_vs_naive", "mean"
            ),
            model_wins=(
                "mae_improvement_vs_naive",
                lambda values: (values > 0).mean() * 100
            )
        )
        .reset_index()
    )

    paired_summary.to_csv(
        OUTPUT_DIR / "paired_error_comparison.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("INDIVIDUAL FRED FEATURE EXPERIMENT COMPLETED")
    print("=" * 75)

    print("\nTEST METRICS")
    print(
        metrics_df[
            metrics_df["period"] == "test"
        ].to_string(index=False)
    )

    print("\nTEST MAE COMPARISON")
    print(test_comparison.to_string(index=False))

    print("\nPAIRED ERROR COMPARISON")
    print(paired_summary.to_string(index=False))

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
