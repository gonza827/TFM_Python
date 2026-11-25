"""
Exploratory Data Analysis for Experiment 3.

Inputs:
    data/processed/experiment_3_train.csv
    data/processed/experiment_3_test.csv

Outputs:
    reports/experiment_3/eda/
        dataset_overview.txt
        class_distribution_train_test.csv
        descriptive_statistics_train.csv
        descriptive_statistics_test.csv
        feature_ranges_train_test.csv
        histograms_train_test.png
        boxplots_train_test.png
        train_test_feature_comparison.png
        correlation_heatmap_train.png
        noise_statistics_train.csv
        noise_statistics_test.csv

The analysis checks that the training and test sets occupy distinct
subranges while retaining the same scenario classes.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "experiment_3_train.csv"
TEST_PATH = PROCESSED_DIR / "experiment_3_test.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "experiment_3" / "eda"

FEATURES = ["voltage", "current", "temperature", "humidity"]
TRUE_FEATURES = [
    "voltage_true", "current_true", "temperature_true", "humidity_true"
]
CLASS_ORDER = [
    "normal", "overvoltage", "voltage_drop", "overcurrent",
    "overtemperature", "high_humidity", "temperature_humidity",
    "current_temperature", "voltage_humidity", "multiple_anomalies",
]
LABELS = {
    "voltage": "Voltage (V)",
    "current": "Current (A)",
    "temperature": "Temperature (°C)",
    "humidity": "Humidity (%)",
}


def load_data():
    """Load and validate the training and test datasets."""
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "Experiment 3 train/test CSV files were not found. "
            "Run generate_experiment_3_dataset.py first."
        )

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    required = ["sample_id", "split", "label"] + TRUE_FEATURES + FEATURES
    for name, dataframe in [("train", train), ("test", test)]:
        missing = [column for column in required if column not in dataframe]
        if missing:
            raise ValueError(f"Missing columns in {name} dataset: {missing}")
        if dataframe[required].isna().any().any():
            raise ValueError(f"Missing values found in {name} dataset.")

    return train, test


def save_reports(train, test):
    """Save dataset checks, descriptive statistics, and class counts."""
    overview_path = OUTPUT_DIR / "dataset_overview.txt"
    with overview_path.open("w", encoding="utf-8") as file:
        file.write("EXPERIMENT 3 DATASET OVERVIEW\n")
        file.write("============================\n\n")
        for name, dataframe in [("TRAIN", train), ("TEST", test)]:
            file.write(f"{name} SET\n")
            file.write(f"Rows: {len(dataframe)}\n")
            file.write(f"Duplicate rows: {dataframe.duplicated().sum()}\n")
            file.write(
                f"Duplicate sample IDs: "
                f"{dataframe['sample_id'].duplicated().sum()}\n"
            )
            file.write(f"Missing values: {dataframe.isna().sum().sum()}\n")
            file.write("\nClass counts:\n")
            file.write(
                dataframe["label"].value_counts()
                .reindex(CLASS_ORDER, fill_value=0).to_string()
            )
            file.write("\n\n")

    train[TRUE_FEATURES + FEATURES].describe().T.to_csv(
        OUTPUT_DIR / "descriptive_statistics_train.csv"
    )
    test[TRUE_FEATURES + FEATURES].describe().T.to_csv(
        OUTPUT_DIR / "descriptive_statistics_test.csv"
    )

    distribution = pd.DataFrame({
        "label": CLASS_ORDER,
        "train_count": [
            int((train["label"] == label).sum()) for label in CLASS_ORDER
        ],
        "test_count": [
            int((test["label"] == label).sum()) for label in CLASS_ORDER
        ],
    })
    distribution.to_csv(
        OUTPUT_DIR / "class_distribution_train_test.csv", index=False
    )

    range_rows = []
    for feature in FEATURES:
        for split_name, dataframe in [("train", train), ("test", test)]:
            range_rows.append({
                "feature": feature,
                "split": split_name,
                "minimum": dataframe[feature].min(),
                "maximum": dataframe[feature].max(),
                "mean": dataframe[feature].mean(),
                "standard_deviation": dataframe[feature].std(),
            })
    pd.DataFrame(range_rows).to_csv(
        OUTPUT_DIR / "feature_ranges_train_test.csv", index=False
    )


def save_noise_statistics(dataframe, split_name):
    """Calculate measurement error statistics for one split."""
    rows = []
    for feature, true_feature in zip(FEATURES, TRUE_FEATURES):
        error = dataframe[feature] - dataframe[true_feature]
        rows.append({
            "feature": feature,
            "mean_error": error.mean(),
            "std_error": error.std(),
            "mean_absolute_error": error.abs().mean(),
            "root_mean_squared_error": np.sqrt(np.mean(error ** 2)),
            "minimum_error": error.min(),
            "maximum_error": error.max(),
        })
    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / f"noise_statistics_{split_name}.csv", index=False
    )


def plot_histograms(train, test):
    """Compare measured feature distributions between train and test."""
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    for axis, feature in zip(axes.flatten(), FEATURES):
        axis.hist(
            train[feature], bins=40, alpha=0.55, label="Training",
            edgecolor="black"
        )
        axis.hist(
            test[feature], bins=40, alpha=0.55, label="Test",
            edgecolor="black"
        )
        axis.set_title(f"{LABELS[feature]} distribution")
        axis.set_xlabel(LABELS[feature])
        axis.set_ylabel("Frequency")
        axis.legend()
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "histograms_train_test.png", dpi=200)
    plt.close(figure)


def plot_boxplots(train, test):
    """Plot train and test feature distributions side by side."""
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    for axis, feature in zip(axes.flatten(), FEATURES):
        axis.boxplot(
            [train[feature], test[feature]],
            tick_labels=["Training", "Test"],
            showfliers=False,
        )
        axis.set_title(f"{LABELS[feature]}: training vs test")
        axis.set_ylabel(LABELS[feature])
        axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "boxplots_train_test.png", dpi=200)
    plt.close(figure)


def plot_train_test_feature_comparison(train, test):
    """Show true-versus-measured values for both data splits."""
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    for axis, feature, true_feature in zip(
        axes.flatten(), FEATURES, TRUE_FEATURES
    ):
        axis.scatter(
            train[true_feature], train[feature],
            alpha=0.2, s=9, label="Training"
        )
        axis.scatter(
            test[true_feature], test[feature],
            alpha=0.2, s=9, label="Test"
        )
        low = min(
            train[true_feature].min(), test[true_feature].min(),
            train[feature].min(), test[feature].min()
        )
        high = max(
            train[true_feature].max(), test[true_feature].max(),
            train[feature].max(), test[feature].max()
        )
        axis.plot([low, high], [low, high], linestyle="--", linewidth=1)
        axis.set_title(LABELS[feature])
        axis.set_xlabel(f"True {LABELS[feature]}")
        axis.set_ylabel(f"Measured {LABELS[feature]}")
        axis.legend()
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "train_test_feature_comparison.png", dpi=200
    )
    plt.close(figure)


def plot_correlation(train):
    """Plot Pearson correlations of measured training features."""
    correlation = train[FEATURES + ["power"]].corr()
    correlation.to_csv(OUTPUT_DIR / "correlation_heatmap_train.csv")

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(correlation.values, vmin=-1, vmax=1, cmap="viridis")
    axis.set_xticks(range(len(correlation.columns)))
    axis.set_yticks(range(len(correlation.index)))
    axis.set_xticklabels(correlation.columns, rotation=35, ha="right")
    axis.set_yticklabels(correlation.index)
    axis.set_title("Pearson correlation matrix: training data")
    for row in range(len(correlation.index)):
        for column in range(len(correlation.columns)):
            axis.text(
                column, row, f"{correlation.iloc[row, column]:.2f}",
                ha="center", va="center"
            )
    figure.colorbar(image, ax=axis, label="Correlation coefficient")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "correlation_heatmap_train.png", dpi=200)
    plt.close(figure)



def check_range_separation(train, test):
    """
    Check range separation per scenario and feature using true values.

    Test samples are split into lower and upper edge bands. Their true
    values must remain outside the observed training interval. Measured
    values may overlap because sensor noise is intentionally retained.
    """
    rows = []

    for label in CLASS_ORDER:
        train_class = train[train["label"] == label]
        test_class = test[test["label"] == label]

        for feature, true_feature in zip(FEATURES, TRUE_FEATURES):
            train_values = train_class[true_feature]
            test_values = test_class[true_feature]

            train_min = float(train_values.min())
            train_max = float(train_values.max())

            lower_test = test_values[test_values < train_min]
            upper_test = test_values[test_values > train_max]

            lower_test_max = (
                float(lower_test.max()) if not lower_test.empty else np.nan
            )
            upper_test_min = (
                float(upper_test.min()) if not upper_test.empty else np.nan
            )

            lower_separated = (
                not lower_test.empty and lower_test_max < train_min
            )
            upper_separated = (
                not upper_test.empty and upper_test_min > train_max
            )

            # All test samples must be outside the observed training interval.
            outside_training_interval = bool(
                ((test_values < train_min) | (test_values > train_max)).all()
            )

            rows.append({
                "scenario": label,
                "feature": feature,
                "train_true_min": train_min,
                "train_true_max": train_max,
                "test_lower_true_min": (
                    float(lower_test.min()) if not lower_test.empty else np.nan
                ),
                "test_lower_true_max": lower_test_max,
                "test_upper_true_min": upper_test_min,
                "test_upper_true_max": (
                    float(upper_test.max()) if not upper_test.empty else np.nan
                ),
                "lower_band_separated": bool(lower_separated),
                "upper_band_separated": bool(upper_separated),
                "all_test_values_outside_train_interval":
                    outside_training_interval,
                "test_samples_below_train": int(len(lower_test)),
                "test_samples_above_train": int(len(upper_test)),
                "separation_pass": bool(
                    lower_separated and upper_separated
                    and outside_training_interval
                ),
            })

    report = pd.DataFrame(rows)
    report.to_csv(
        OUTPUT_DIR / "scenario_feature_range_check.csv", index=False
    )

    summary = {
        "checks": int(len(report)),
        "passed": int(report["separation_pass"].sum()),
        "failed": int((~report["separation_pass"]).sum()),
        "all_checks_passed": bool(report["separation_pass"].all()),
    }
    pd.DataFrame([summary]).to_csv(
        OUTPUT_DIR / "range_separation_summary.csv", index=False
    )

    print("\nRange separation validation:")
    print(f"Checks performed: {summary['checks']}")
    print(f"Passed: {summary['passed']}")
    print(f"Failed: {summary['failed']}")
    print(f"All checks passed: {summary['all_checks_passed']}")

    if not summary["all_checks_passed"]:
        failed = report.loc[
            ~report["separation_pass"], ["scenario", "feature"]
        ]
        print("Failed scenario/feature combinations:")
        print(failed.to_string(index=False))

    return report

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train, test = load_data()

    save_reports(train, test)
    check_range_separation(train, test)
    save_noise_statistics(train, "train")
    save_noise_statistics(test, "test")
    plot_histograms(train, test)
    plot_boxplots(train, test)
    plot_train_test_feature_comparison(train, test)
    plot_correlation(train)

    print("Experiment 3 EDA completed successfully.")
    print(f"Training samples: {len(train)}")
    print(f"Test samples: {len(test)}")
    print(f"Results directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
