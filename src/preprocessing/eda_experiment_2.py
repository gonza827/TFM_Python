"""
Exploratory Data Analysis (EDA) for Experiment 2.

Input:
    data/processed/experiment_2_noise.csv

Outputs:
    reports/experiment_2/eda/
        dataset_overview.txt
        descriptive_statistics.csv
        class_distribution.csv
        correlation_matrix_measured.csv
        histograms_measured.png
        boxplots_by_class.png
        scatter_voltage_current.png
        scatter_temperature_humidity.png
        correlation_heatmap.png
        noise_comparison.png
        noise_statistics.csv

The model input variables are the measured values:
    voltage, current, temperature, humidity

The *_true columns represent latent values before measurement noise.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "experiment_2_noise.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "reports" / "experiment_2" / "eda"

FEATURES = ["voltage", "current", "temperature", "humidity"]
TRUE_FEATURES = [
    "voltage_true",
    "current_true",
    "temperature_true",
    "humidity_true",
]
POWER_COLUMNS = ["power_true", "power"]

CLASS_ORDER = [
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

FEATURE_LABELS = {
    "voltage": "Voltage (V)",
    "current": "Current (A)",
    "temperature": "Temperature (°C)",
    "humidity": "Humidity (%)",
}


# ---------------------------------------------------------------------
# Data loading and validation
# ---------------------------------------------------------------------

def load_dataset():
    """Load the Experiment 2 CSV and validate its required columns."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Check that experiment_2_noise.csv is in data/processed/."
        )

    dataframe = pd.read_csv(DATA_PATH)

    required_columns = (
        ["sample_id", "label"]
        + TRUE_FEATURES
        + FEATURES
        + POWER_COLUMNS
    )

    missing_columns = [
        column for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns in Experiment 2 dataset: "
            f"{missing_columns}"
        )

    return dataframe


def validate_dataset(dataframe):
    """Return basic structural checks for the dataset."""
    checks = {
        "rows": len(dataframe),
        "columns": len(dataframe.columns),
        "missing_values": int(dataframe.isna().sum().sum()),
        "duplicate_rows": int(dataframe.duplicated().sum()),
        "duplicate_sample_ids": int(dataframe["sample_id"].duplicated().sum()),
        "number_of_classes": int(dataframe["label"].nunique()),
    }
    return checks


# ---------------------------------------------------------------------
# Tabular reports
# ---------------------------------------------------------------------

def save_overview(dataframe, checks):
    """Save dataset structure, missing values, and class counts."""
    output_path = OUTPUT_DIR / "dataset_overview.txt"

    class_counts = (
        dataframe["label"]
        .value_counts()
        .reindex(CLASS_ORDER, fill_value=0)
    )

    with output_path.open("w", encoding="utf-8") as file:
        file.write("EXPERIMENT 2 DATASET OVERVIEW\n")
        file.write("============================\n\n")

        for name, value in checks.items():
            file.write(f"{name}: {value}\n")

        file.write("\nDATA TYPES\n")
        file.write(dataframe.dtypes.to_string())

        file.write("\n\nMISSING VALUES BY COLUMN\n")
        file.write(dataframe.isna().sum().to_string())

        file.write("\n\nCLASS DISTRIBUTION\n")
        file.write(class_counts.to_string())
        file.write("\n")

    print(f"Saved: {output_path}")


def save_statistics(dataframe):
    """Save descriptive statistics for true and measured variables."""
    statistics_columns = TRUE_FEATURES + FEATURES + POWER_COLUMNS

    statistics = dataframe[statistics_columns].describe().T
    statistics.to_csv(OUTPUT_DIR / "descriptive_statistics.csv")

    class_distribution = (
        dataframe["label"]
        .value_counts()
        .reindex(CLASS_ORDER, fill_value=0)
        .rename_axis("label")
        .reset_index(name="sample_count")
    )
    class_distribution.to_csv(
        OUTPUT_DIR / "class_distribution.csv",
        index=False,
    )

    print("Saved descriptive statistics and class distribution.")


def save_noise_statistics(dataframe):
    """Calculate the measurement error for each sensor variable."""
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

    noise_statistics = pd.DataFrame(rows)
    noise_statistics.to_csv(
        OUTPUT_DIR / "noise_statistics.csv",
        index=False,
    )

    print("Saved noise_statistics.csv")


# ---------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------

def plot_measured_histograms(dataframe):
    """Plot histograms of the measured features used by the classifiers."""
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for axis, feature in zip(axes, FEATURES):
        axis.hist(
            dataframe[feature],
            bins=45,
            edgecolor="black",
            alpha=0.85,
        )
        axis.set_title(f"{FEATURE_LABELS[feature]} distribution")
        axis.set_xlabel(FEATURE_LABELS[feature])
        axis.set_ylabel("Frequency")
        axis.grid(alpha=0.25)

    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "histograms_measured.png",
        dpi=200,
    )
    plt.close(figure)

    print("Saved histograms_measured.png")


def plot_boxplots_by_class(dataframe):
    """Compare measured features across all scenario classes."""
    figure, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()

    for axis, feature in zip(axes, FEATURES):
        grouped_values = [
            dataframe.loc[dataframe["label"] == label, feature].values
            for label in CLASS_ORDER
        ]

        axis.boxplot(
            grouped_values,
            tick_labels=CLASS_ORDER,
            showfliers=False,
        )
        axis.set_title(f"{FEATURE_LABELS[feature]} by scenario")
        axis.set_ylabel(FEATURE_LABELS[feature])
        axis.tick_params(axis="x", labelrotation=55)
        axis.grid(axis="y", alpha=0.25)

    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "boxplots_by_class.png",
        dpi=200,
    )
    plt.close(figure)

    print("Saved boxplots_by_class.png")


def plot_scatter(dataframe):
    """Plot selected measured feature pairs, colored by scenario."""
    figure, axis = plt.subplots(figsize=(9, 6))

    scatter = axis.scatter(
        dataframe["voltage"],
        dataframe["current"],
        c=pd.Categorical(
            dataframe["label"],
            categories=CLASS_ORDER,
        ).codes,
        alpha=0.45,
        s=12,
    )

    axis.set_title("Measured voltage vs current by scenario")
    axis.set_xlabel(FEATURE_LABELS["voltage"])
    axis.set_ylabel(FEATURE_LABELS["current"])
    axis.grid(alpha=0.25)

    colorbar = figure.colorbar(scatter, ax=axis)
    colorbar.set_label("Scenario class index")

    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "scatter_voltage_current.png",
        dpi=200,
    )
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 6))

    scatter = axis.scatter(
        dataframe["temperature"],
        dataframe["humidity"],
        c=pd.Categorical(
            dataframe["label"],
            categories=CLASS_ORDER,
        ).codes,
        alpha=0.45,
        s=12,
    )

    axis.set_title("Measured temperature vs humidity by scenario")
    axis.set_xlabel(FEATURE_LABELS["temperature"])
    axis.set_ylabel(FEATURE_LABELS["humidity"])
    axis.grid(alpha=0.25)

    colorbar = figure.colorbar(scatter, ax=axis)
    colorbar.set_label("Scenario class index")

    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "scatter_temperature_humidity.png",
        dpi=200,
    )
    plt.close(figure)

    print("Saved scatter plots.")


def plot_correlation(dataframe):
    """Calculate and plot Pearson correlations for measured variables."""
    correlation = dataframe[FEATURES + ["power"]].corr(method="pearson")

    correlation.to_csv(
        OUTPUT_DIR / "correlation_matrix_measured.csv"
    )

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(
        correlation.values,
        vmin=-1,
        vmax=1,
        cmap="viridis",
    )

    axis.set_xticks(range(len(correlation.columns)))
    axis.set_yticks(range(len(correlation.index)))
    axis.set_xticklabels(correlation.columns, rotation=35, ha="right")
    axis.set_yticklabels(correlation.index)
    axis.set_title("Pearson correlation matrix: measured variables")

    for row_index in range(len(correlation.index)):
        for column_index in range(len(correlation.columns)):
            value = correlation.iloc[row_index, column_index]
            axis.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
            )

    figure.colorbar(image, ax=axis, label="Correlation coefficient")
    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "correlation_heatmap.png",
        dpi=200,
    )
    plt.close(figure)

    print("Saved correlation_heatmap.png")


def plot_noise_comparison(dataframe):
    """Compare true and measured values for each feature."""
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for axis, feature, true_feature in zip(
        axes,
        FEATURES,
        TRUE_FEATURES,
    ):
        axis.scatter(
            dataframe[true_feature],
            dataframe[feature],
            alpha=0.25,
            s=10,
        )

        minimum_value = min(
            dataframe[true_feature].min(),
            dataframe[feature].min(),
        )
        maximum_value = max(
            dataframe[true_feature].max(),
            dataframe[feature].max(),
        )

        axis.plot(
            [minimum_value, maximum_value],
            [minimum_value, maximum_value],
            linestyle="--",
            linewidth=1,
        )

        axis.set_title(f"True vs measured: {FEATURE_LABELS[feature]}")
        axis.set_xlabel(f"True {FEATURE_LABELS[feature]}")
        axis.set_ylabel(f"Measured {FEATURE_LABELS[feature]}")
        axis.grid(alpha=0.25)

    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "noise_comparison.png",
        dpi=200,
    )
    plt.close(figure)

    print("Saved noise_comparison.png")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataframe = load_dataset()
    checks = validate_dataset(dataframe)

    print("Experiment 2 EDA")
    print("================")
    for name, value in checks.items():
        print(f"{name}: {value}")

    save_overview(dataframe, checks)
    save_statistics(dataframe)
    save_noise_statistics(dataframe)
    plot_measured_histograms(dataframe)
    plot_boxplots_by_class(dataframe)
    plot_scatter(dataframe)
    plot_correlation(dataframe)
    plot_noise_comparison(dataframe)

    print("\nExperiment 2 EDA completed successfully.")
    print(f"Results directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
