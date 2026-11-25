"""
Train and evaluate the three diagnostic methods for Experiment 3.

Training and test sets are generated separately:
- Training data: central 70% of each scenario feature range.
- Test data: withheld lower and upper 15% edge bands.

Methods:
1. Fixed engineering thresholds
2. Random Forest
3. Support Vector Machine (RBF kernel)

Outputs:
    reports/experiment_3/metrics_comparison.csv
    reports/experiment_3/classification_reports.txt
    reports/experiment_3/confusion_matrix_*.png
    reports/experiment_3/random_forest.joblib
    reports/experiment_3/svm_pipeline.joblib

This is a synthetic range-holdout experiment, not validation on real devices.
"""

from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "experiment_3_train.csv"
TEST_PATH = PROCESSED_DIR / "experiment_3_test.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "experiment_3"

FEATURES = ["voltage", "current", "temperature", "humidity"]
CLASS_NAMES = [
    "normal", "overvoltage", "voltage_drop", "overcurrent",
    "overtemperature", "high_humidity", "temperature_humidity",
    "current_temperature", "voltage_humidity", "multiple_anomalies",
]
RANDOM_STATE = 42


def load_datasets():
    """Load separate training and test files and validate their contents."""
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "Experiment 3 train/test CSV files not found. "
            "Run generate_experiment_3_dataset.py first."
        )

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    required = FEATURES + ["label"]
    for name, dataframe in [("train", train), ("test", test)]:
        missing = [column for column in required if column not in dataframe]
        if missing:
            raise ValueError(f"Missing columns in {name} data: {missing}")
        if dataframe[required].isna().any().any():
            raise ValueError(f"Missing values in {name} data.")

    return train, test


def predict_with_thresholds(dataframe):
    """Apply the fixed threshold baseline to measured sensor values."""
    predictions = []

    for row in dataframe.itertuples(index=False):
        high_voltage = row.voltage > 13.0
        low_voltage = row.voltage < 10.5
        high_current = row.current > 5.0
        high_temperature = row.temperature > 60.0
        high_humidity = row.humidity > 70.0

        if (
            high_voltage and high_current
            and high_temperature and high_humidity
        ):
            label = "multiple_anomalies"
        elif high_voltage and high_humidity:
            label = "voltage_humidity"
        elif high_current and high_temperature:
            label = "current_temperature"
        elif high_temperature and high_humidity:
            label = "temperature_humidity"
        elif high_voltage:
            label = "overvoltage"
        elif low_voltage:
            label = "voltage_drop"
        elif high_current:
            label = "overcurrent"
        elif high_temperature:
            label = "overtemperature"
        elif high_humidity:
            label = "high_humidity"
        else:
            label = "normal"

        predictions.append(label)

    return np.array(predictions)


def calculate_false_alarm_rate(y_true, y_pred):
    """Calculate macro one-vs-rest false positive rate."""
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)
    total = matrix.sum()
    rates = []

    for index in range(len(CLASS_NAMES)):
        true_positive = matrix[index, index]
        false_negative = matrix[index, :].sum() - true_positive
        false_positive = matrix[:, index].sum() - true_positive
        true_negative = total - (
            true_positive + false_negative + false_positive
        )
        denominator = false_positive + true_negative
        rates.append(
            false_positive / denominator if denominator else 0.0
        )

    return float(np.mean(rates))


def evaluate_model(
    name, y_true, y_pred, training_seconds, prediction_seconds
):
    """Calculate classification metrics and timing measurements."""
    prediction_ms_per_sample = (
        prediction_seconds / len(y_true) * 1000
    )
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "false_alarm_rate_macro": calculate_false_alarm_rate(
            y_true, y_pred
        ),
        "training_time_seconds": training_seconds,
        "prediction_time_ms_per_sample": prediction_ms_per_sample,
    }


def save_confusion_matrix(name, y_true, y_pred, filename):
    """Save a labelled confusion matrix."""
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)
    figure, axis = plt.subplots(figsize=(11, 9))
    image = axis.imshow(matrix, interpolation="nearest")
    figure.colorbar(image, ax=axis, label="Number of samples")

    axis.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ylabel="True label",
        xlabel="Predicted label",
        title=f"Confusion matrix: {name}",
    )
    plt.setp(
        axis.get_xticklabels(), rotation=55, ha="right",
        rotation_mode="anchor"
    )

    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column, row, str(matrix[row, column]),
                ha="center", va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=8
            )

    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train, test = load_datasets()

    X_train = train[FEATURES]
    y_train = train["label"]
    X_test = test[FEATURES]
    y_test = test["label"]

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print("Evaluation uses the separate range-holdout test dataset.")

    results = []
    predictions = {}

    # Fixed threshold baseline.
    start = time.perf_counter()
    threshold_predictions = predict_with_thresholds(test)
    threshold_prediction_time = time.perf_counter() - start
    predictions["Thresholds"] = threshold_predictions
    results.append(evaluate_model(
        "Thresholds", y_test, threshold_predictions,
        0.0, threshold_prediction_time
    ))

    # Random Forest.
    random_forest = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )
    start = time.perf_counter()
    random_forest.fit(X_train, y_train)
    rf_training_time = time.perf_counter() - start

    start = time.perf_counter()
    rf_predictions = random_forest.predict(X_test)
    rf_prediction_time = time.perf_counter() - start
    predictions["Random Forest"] = rf_predictions
    results.append(evaluate_model(
        "Random Forest", y_test, rf_predictions,
        rf_training_time, rf_prediction_time
    ))

    # SVM with scaling fitted only on the training data.
    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
        )),
    ])
    start = time.perf_counter()
    svm_pipeline.fit(X_train, y_train)
    svm_training_time = time.perf_counter() - start

    start = time.perf_counter()
    svm_predictions = svm_pipeline.predict(X_test)
    svm_prediction_time = time.perf_counter() - start
    predictions["SVM"] = svm_predictions
    results.append(evaluate_model(
        "SVM", y_test, svm_predictions,
        svm_training_time, svm_prediction_time
    ))

    metrics = pd.DataFrame(results)
    metrics.to_csv(OUTPUT_DIR / "metrics_comparison.csv", index=False)

    joblib.dump(random_forest, OUTPUT_DIR / "random_forest.joblib")
    joblib.dump(svm_pipeline, OUTPUT_DIR / "svm_pipeline.joblib")

    save_confusion_matrix(
        "Thresholds", y_test, predictions["Thresholds"],
        "confusion_matrix_thresholds.png"
    )
    save_confusion_matrix(
        "Random Forest", y_test, predictions["Random Forest"],
        "confusion_matrix_random_forest.png"
    )
    save_confusion_matrix(
        "SVM", y_test, predictions["SVM"],
        "confusion_matrix_svm.png"
    )

    with (OUTPUT_DIR / "classification_reports.txt").open(
        "w", encoding="utf-8"
    ) as report_file:
        for name in ["Thresholds", "Random Forest", "SVM"]:
            report_file.write(f"\n{'=' * 70}\n{name}\n{'=' * 70}\n")
            report_file.write(classification_report(
                y_test, predictions[name],
                labels=CLASS_NAMES, zero_division=0
            ))

    print("\nExperiment 3 results:")
    print(metrics.to_string(index=False))
    print(f"\nResults saved to: {OUTPUT_DIR}")
    print("Experiment 3 training and evaluation completed successfully.")


if __name__ == "__main__":
    main()
