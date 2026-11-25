"""
Prepare the synthetic dataset and compare three diagnostic approaches:
1. Engineering threshold rules
2. Random Forest
3. Support Vector Machine (SVM)

Input:
    data/processed/synthetic_dataset.csv

Outputs:
    reports/model_comparison/
        metrics_comparison.csv
        classification_reports.txt
        confusion_matrix_thresholds.png
        confusion_matrix_random_forest.png
        confusion_matrix_svm.png
        random_forest.joblib
        svm_pipeline.joblib

Important:
    The dataset is synthetic. Results measure performance on the defined
    synthetic scenarios and should not be interpreted as validation on
    real electronic equipment.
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# -----------------------------
# Paths and experiment settings
# -----------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "experiment_2_noise.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "experiment_2"
MODEL_DIR = OUTPUT_DIR

FEATURES = ["voltage", "current", "temperature", "humidity"]
TARGET = "label"

TEST_SIZE = 0.20
RANDOM_STATE = 42

CLASS_NAMES = [
    "normal",
    "overvoltage",
    "voltage_drop",
    "overcurrent",
    "overtemperature",
    "high_humidity",
    "temperature_humidity",
    "current_temperature",
    "voltage_humidity",
    "multiple_anomalies",
]


# -----------------------------
# Data preparation
# -----------------------------

def load_and_prepare_data():
    """Load the CSV, validate it, and create stratified train/test sets."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    dataframe = pd.read_csv(DATA_PATH)

    required_columns = FEATURES + [TARGET]
    missing_columns = [column for column in required_columns
                       if column not in dataframe.columns]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if dataframe[required_columns].isna().any().any():
        raise ValueError("The selected features or target contain missing values.")

    X = dataframe[FEATURES].copy()
    y = dataframe[TARGET].copy()

    unknown_classes = sorted(set(y.unique()) - set(CLASS_NAMES))
    if unknown_classes:
        raise ValueError(f"Unexpected target labels: {unknown_classes}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


# -----------------------------
# Threshold-based baseline
# -----------------------------

def predict_with_thresholds(dataframe):
    """
    Classify samples using fixed engineering thresholds.

    These thresholds are experimental assumptions for this prototype.
    Combined conditions are checked before individual anomalies.
    """
    predictions = []

    for row in dataframe.itertuples(index=False):
        high_voltage = row.voltage > 13.0
        low_voltage = row.voltage < 10.5
        high_current = row.current > 5.0
        high_temperature = row.temperature > 60.0
        high_humidity = row.humidity > 70.0

        if (high_voltage and high_current and high_temperature
                and high_humidity):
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


# -----------------------------
# Evaluation and reporting
# -----------------------------

def calculate_false_alarm_rate(y_true, y_pred):
    """
    Calculate the macro one-vs-rest false positive rate.

    For each class:
        FPR = FP / (FP + TN)

    The reported value is the unweighted mean across classes.
    """
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)
    false_positive_rates = []

    total = matrix.sum()

    for class_index in range(len(CLASS_NAMES)):
        true_positive = matrix[class_index, class_index]
        false_negative = matrix[class_index, :].sum() - true_positive
        false_positive = matrix[:, class_index].sum() - true_positive
        true_negative = total - (
            true_positive + false_negative + false_positive
        )

        denominator = false_positive + true_negative
        rate = false_positive / denominator if denominator else 0.0
        false_positive_rates.append(rate)

    return float(np.mean(false_positive_rates))


def evaluate_model(
    model_name,
    y_true,
    y_pred,
    training_time_seconds,
    prediction_time_seconds,
):
    """Calculate classification metrics and execution times."""
    prediction_time_ms_per_sample = (
        prediction_time_seconds / len(y_true) * 1000
    )

    return {
        "model": model_name,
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
        "false_alarm_rate_macro": calculate_false_alarm_rate(y_true, y_pred),
        "training_time_seconds": training_time_seconds,
        "prediction_time_ms_per_sample": prediction_time_ms_per_sample,
    }


def save_confusion_matrix(model_name, y_true, y_pred, filename):
    """Save a labelled confusion matrix plot."""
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
        title=f"Confusion matrix: {model_name}",
    )

    plt.setp(axis.get_xticklabels(), rotation=55, ha="right",
             rotation_mode="anchor")

    threshold = matrix.max() / 2.0 if matrix.size else 0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                str(matrix[row_index, column_index]),
                ha="center",
                va="center",
                color="white" if matrix[row_index, column_index] > threshold
                else "black",
                fontsize=8,
            )

    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close(figure)


def save_classification_report(model_name, y_true, y_pred, file_handle):
    """Append a detailed per-class report to the text report."""
    file_handle.write(f"\n{'=' * 72}\n")
    file_handle.write(f"{model_name}\n")
    file_handle.write(f"{'=' * 72}\n")
    file_handle.write(
        classification_report(
            y_true,
            y_pred,
            labels=CLASS_NAMES,
            zero_division=0,
        )
    )


# -----------------------------
# Main experiment
# -----------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_prepare_data()

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Input features: {FEATURES}")
    print(f"Number of classes: {len(CLASS_NAMES)}")

    results = []
    predictions_by_model = {}

    # Threshold baseline: no model fitting is performed.
    start_time = time.perf_counter()
    threshold_predictions = predict_with_thresholds(X_test)
    threshold_time = time.perf_counter() - start_time

    results.append(
        evaluate_model(
            "Thresholds",
            y_test,
            threshold_predictions,
            training_time_seconds=0.0,
            prediction_time_seconds=threshold_time,
        )
    )
    predictions_by_model["Thresholds"] = threshold_predictions

    # Random Forest.
    random_forest = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )

    start_time = time.perf_counter()
    random_forest.fit(X_train, y_train)
    random_forest_training_time = time.perf_counter() - start_time

    start_time = time.perf_counter()
    random_forest_predictions = random_forest.predict(X_test)
    random_forest_prediction_time = time.perf_counter() - start_time

    results.append(
        evaluate_model(
            "Random Forest",
            y_test,
            random_forest_predictions,
            random_forest_training_time,
            random_forest_prediction_time,
        )
    )
    predictions_by_model["Random Forest"] = random_forest_predictions

    # SVM: scaling is fitted only on the training data through the pipeline.
    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
        )),
    ])

    start_time = time.perf_counter()
    svm_pipeline.fit(X_train, y_train)
    svm_training_time = time.perf_counter() - start_time

    start_time = time.perf_counter()
    svm_predictions = svm_pipeline.predict(X_test)
    svm_prediction_time = time.perf_counter() - start_time

    results.append(
        evaluate_model(
            "SVM",
            y_test,
            svm_predictions,
            svm_training_time,
            svm_prediction_time,
        )
    )
    predictions_by_model["SVM"] = svm_predictions

    # Save metrics and trained models.
    results_dataframe = pd.DataFrame(results)
    results_dataframe.to_csv(
        OUTPUT_DIR / "metrics_comparison.csv",
        index=False,
    )

    joblib.dump(random_forest, MODEL_DIR / "random_forest.joblib")
    joblib.dump(svm_pipeline, MODEL_DIR / "svm_pipeline.joblib")

    # Save confusion matrices and detailed reports.
    save_confusion_matrix(
        "Thresholds",
        y_test,
        predictions_by_model["Thresholds"],
        "confusion_matrix_thresholds.png",
    )
    save_confusion_matrix(
        "Random Forest",
        y_test,
        predictions_by_model["Random Forest"],
        "confusion_matrix_random_forest.png",
    )
    save_confusion_matrix(
        "SVM",
        y_test,
        predictions_by_model["SVM"],
        "confusion_matrix_svm.png",
    )

    with (OUTPUT_DIR / "classification_reports.txt").open(
        "w", encoding="utf-8"
    ) as report_file:
        save_classification_report(
            "Thresholds", y_test, predictions_by_model["Thresholds"],
            report_file,
        )
        save_classification_report(
            "Random Forest", y_test, predictions_by_model["Random Forest"],
            report_file,
        )
        save_classification_report(
            "SVM", y_test, predictions_by_model["SVM"], report_file,
        )

    print("\nModel comparison:")
    print(results_dataframe.to_string(index=False))
    print(f"\nResults saved to: {OUTPUT_DIR}")
    print("Experiment 2 training and evaluation completed successfully.")


if __name__ == "__main__":
    main()
