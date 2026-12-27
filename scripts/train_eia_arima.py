
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA


INPUT_FILE = Path(
    "data/processed/eia_forecasting/eia_forecasting_dataset.parquet"
)

OUTPUT_DIR = Path("reports/eia_machine_learning/arima")

ARIMA_ORDERS = [
    (1, 1, 0),
    (1, 1, 1),
    (2, 1, 1),
]


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return {
        "observations": len(actual),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
    }


def fit_arima(values, order):
    model = ARIMA(
        np.asarray(values, dtype=float),
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        return model.fit()


def rolling_forecast(fitted_model, actual_values):
    """
    Forecast one observation ahead, then append its actual value.
    This simulates continuously updated forecasting.
    """
    predictions = []
    current_model = fitted_model

    for actual in np.asarray(actual_values, dtype=float):
        prediction = float(current_model.forecast(steps=1)[0])
        predictions.append(prediction)

        current_model = current_model.append(
            [actual],
            refit=False,
        )

    return np.array(predictions)


def main():
    print("Loading EIA forecasting dataset...")

    df = pd.read_parquet(INPUT_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    prediction_frames = []
    selected_configs = []

    for benchmark in sorted(df["benchmark"].unique()):
        print("\n" + "=" * 60)
        print(f"ARIMA EXPERIMENT: {benchmark}")
        print("=" * 60)

        data = df[df["benchmark"] == benchmark].copy()

        train = data[
            data["dataset_split"] == "train"
        ].sort_values("observation_date")

        validation = data[
            data["dataset_split"] == "validation"
        ].sort_values("observation_date")

        test = data[
            data["dataset_split"] == "test"
        ].sort_values("observation_date")

        train_values = train["price_value"].to_numpy(dtype=float)
        validation_actual = validation["target_price"].to_numpy(dtype=float)
        test_actual = test["target_price"].to_numpy(dtype=float)

        best_order = None
        best_validation_mae = float("inf")

        # Select the ARIMA order using validation data only.
        for order in ARIMA_ORDERS:
            print(f"\nFitting ARIMA{order}...")

            try:
                fitted = fit_arima(train_values, order)

                validation_predictions = rolling_forecast(
                    fitted,
                    validation_actual,
                )

                metrics = calculate_metrics(
                    validation_actual,
                    validation_predictions,
                )

                print(
                    f"Validation MAE: {metrics['MAE']:.4f} | "
                    f"RMSE: {metrics['RMSE']:.4f}"
                )

                results.append({
                    "benchmark": benchmark,
                    "model": f"ARIMA{order}",
                    "split": "validation",
                    **metrics,
                })

                if metrics["MAE"] < best_validation_mae:
                    best_validation_mae = metrics["MAE"]
                    best_order = order

            except Exception as exc:
                print(f"ARIMA{order} failed: {exc}")

        if best_order is None:
            raise RuntimeError(
                f"No ARIMA configuration succeeded for {benchmark}."
            )

        print(f"\nSelected order: ARIMA{best_order}")

        # Refit using training observations plus all actual validation
        # targets. This gives the test forecast the latest available history.
        test_training_values = np.concatenate([
            train_values,
            validation_actual,
        ])

        final_model = fit_arima(
            test_training_values,
            best_order,
        )

        test_predictions = rolling_forecast(
            final_model,
            test_actual,
        )

        test_metrics = calculate_metrics(
            test_actual,
            test_predictions,
        )

        results.append({
            "benchmark": benchmark,
            "model": f"ARIMA{best_order}",
            "split": "test",
            **test_metrics,
        })

        # Naive baseline for direct comparison.
        naive_predictions = test["price_value"].to_numpy(dtype=float)

        naive_metrics = calculate_metrics(
            test_actual,
            naive_predictions,
        )

        results.append({
            "benchmark": benchmark,
            "model": "naive_baseline",
            "split": "test",
            **naive_metrics,
        })

        prediction_frames.append(pd.DataFrame({
            "benchmark": benchmark,
            "target_date": test["target_date"].to_numpy(),
            "actual_price": test_actual,
            "arima_prediction": test_predictions,
            "naive_prediction": naive_predictions,
        }))

        selected_configs.append({
            "benchmark": benchmark,
            "selected_order": str(best_order),
            "validation_mae": best_validation_mae,
            "test_mae": test_metrics["MAE"],
            "test_rmse": test_metrics["RMSE"],
        })

        print("\nTEST PERFORMANCE")
        print(f"ARIMA MAE: {test_metrics['MAE']:.4f}")
        print(f"ARIMA RMSE: {test_metrics['RMSE']:.4f}")
        print(f"Naive MAE: {naive_metrics['MAE']:.4f}")
        print(f"Naive RMSE: {naive_metrics['RMSE']:.4f}")

    results_df = pd.DataFrame(results)
    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    results_df.to_csv(
        OUTPUT_DIR / "arima_metrics.csv",
        index=False,
    )

    predictions_df.to_parquet(
        OUTPUT_DIR / "arima_predictions.parquet",
        index=False,
    )

    pd.DataFrame(selected_configs).to_csv(
        OUTPUT_DIR / "selected_arima_configurations.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("ARIMA EXPERIMENT COMPLETED")
    print("=" * 60)

    print("\nFINAL RESULTS")
    print(results_df.to_string(index=False))

    print(f"\nOutputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
