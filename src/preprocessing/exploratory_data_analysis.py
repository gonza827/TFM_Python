"""
Exploratory Data Analysis (EDA) for the electronic equipment monitoring TFM.

Input:
    data/processed/synthetic_dataset.csv

Outputs:
    reports/eda/
        dataset_overview.txt
        descriptive_statistics.csv
        class_distribution.csv
        correlation_matrix.csv
        histograms.png
        boxplots_by_class.png
        scatter_voltage_current.png
        scatter_temperature_humidity.png
        correlation_heatmap.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# -----------------------------
# Paths and configuration
# -----------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "synthetic_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"

NUMERIC_FEATURES = [
    "voltage",
    "current",
    "temperature",
    "humidity",
]

ALL_NUMERIC_COLUMNS = NUMERIC_FEATURES + ["power"]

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


def load_dataset():
    """Load the dataset and validate the required columns."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Check that synthetic_dataset.csv is in data/processed/."
        )

    dataframe = pd.read_csv(DATA_PATH)

    required_columns = {
        "sample_id",
        "scenario_id",
        "label",
        "voltage",
        "current",
        "temperature",
        "humidity",
        "power",
    }

    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    return dataframe


def save_dataset_overview(dataframe):
    """Save structural checks and dataset information to a text file."""
    output_path = OUTPUT_DIR / "dataset_overview.txt"

    duplicate_rows = int(dataframe.duplicated().sum())
    duplicate_sample_ids = int(dataframe["sample_id"].duplicated().sum())
    missing_values = dataframe.isna().sum()

    with output_path.open("w", encoding="utf-8") as file:
        file.write("DATASET OVERVIEW\n")
        file.write("================\n\n")
        file.write(f"Rows: {dataframe.shape[0]}\n")
        file.write(f"Columns: {dataframe.shape[1]}\n\n")
        file.write("DATA TYPES\n")
        file.write(dataframe.dtypes.to_string())
        file.write("\n\nMISSING VALUES\n")
        file.write(missing_values.to_string())
        file.write("\n\n")
        file.write(f"Duplicate rows: {duplicate_rows}\n")
        file.write(f"Duplicate sample IDs: {duplicate_sample_ids}\n\n")
        file.write("CLASS DISTRIBUTION\n")
        file.write(dataframe["label"].value_counts().to_string())
        file.write("\n")

    print(f"Saved: {output_path}")


def save_statistics(dataframe):
    """Save descriptive statistics and class distribution."""
    statistics = dataframe[ALL_NUMERIC_COLUMNS].describe().T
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


def plot_histograms(dataframe):
    """Plot the distributions of the four input features."""
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    titles = {
        "voltage": "Voltage distribution",
        "current": "Current distribution",
        "temperature": "Temperature distribution",
        "humidity": "Humidity distribution",
    }

    for axis, feature in zip(axes, NUMERIC_FEATURES):
        axis.hist(dataframe[feature], bins=35, edgecolor="black")
        axis.set_title(titles[feature])
        axis.set_xlabel(feature.replace("_", " ").title())
        axis.set_ylabel("Frequency")
        axis.grid(alpha=0.25)

    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "histograms.png", dpi=200)
    plt.close(figure)

    print("Saved histograms.png")


def plot_boxplots_by_class(dataframe):
    """Compare each input feature across the ten scenario classes."""
    figure, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()

    for axis, feature in zip(axes, NUMERIC_FEATURES):
        grouped_values = [
            dataframe.loc[dataframe["label"] == label, feature].values
            for label in CLASS_ORDER
        ]

        axis.boxplot(grouped_values, tick_labels=CLASS_ORDER, showfliers=False)
        axis.set_title(f"{feature.replace('_', ' ').title()} by scenario")
        axis.set_ylabel(feature.replace("_", " ").title())
        axis.tick_params(axis="x", labelrotation=55)
        axis.grid(axis="y", alpha=0.25)

    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "boxplots_by_class.png", dpi=200)
    plt.close(figure)

    print("Saved boxplots_by_class.png")


def plot_scatter(dataframe):
    """Plot selected pairs of features, colored by scenario ID."""
    figure, axis = plt.subplots(figsize=(9, 6))
    scatter = axis.scatter(
        dataframe["voltage"],
        dataframe["current"],
        c=dataframe["scenario_id"],
        alpha=0.45,
        s=12,
    )
    axis.set_title("Voltage vs current by scenario")
    axis.set_xlabel("Voltage (V)")
    axis.set_ylabel("Current (A)")
    axis.grid(alpha=0.25)
    colorbar = figure.colorbar(scatter, ax=axis)
    colorbar.set_label("Scenario ID")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "scatter_voltage_current.png", dpi=200)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 6))
    scatter = axis.scatter(
        dataframe["temperature"],
        dataframe["humidity"],
        c=dataframe["scenario_id"],
        alpha=0.45,
        s=12,
    )
    axis.set_title("Temperature vs humidity by scenario")
    axis.set_xlabel("Temperature (°C)")
    axis.set_ylabel("Humidity (%)")
    axis.grid(alpha=0.25)
    colorbar = figure.colorbar(scatter, ax=axis)
    colorbar.set_label("Scenario ID")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "scatter_temperature_humidity.png", dpi=200)
    plt.close(figure)

    print("Saved scatter plots.")


def plot_correlation(dataframe):
    """Calculate and plot the Pearson correlation matrix."""
    correlation = dataframe[ALL_NUMERIC_COLUMNS].corr(method="pearson")
    correlation.to_csv(OUTPUT_DIR / "correlation_matrix.csv")

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(correlation.values, vmin=-1, vmax=1)

    axis.set_xticks(range(len(correlation.columns)))
    axis.set_yticks(range(len(correlation.index)))
    axis.set_xticklabels(correlation.columns, rotation=35, ha="right")
    axis.set_yticklabels(correlation.index)
    axis.set_title("Pearson correlation matrix")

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
    figure.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=200)
    plt.close(figure)

    print("Saved correlation_heatmap.png")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataframe = load_dataset()

    print(f"Loaded dataset: {dataframe.shape[0]} rows, {dataframe.shape[1]} columns")
    print(f"Missing values: {int(dataframe.isna().sum().sum())}")
    print(f"Duplicate rows: {int(dataframe.duplicated().sum())}")
    print(f"Duplicate sample IDs: {int(dataframe['sample_id'].duplicated().sum())}")

    save_dataset_overview(dataframe)
    save_statistics(dataframe)
    plot_histograms(dataframe)
    plot_boxplots_by_class(dataframe)
    plot_scatter(dataframe)
    plot_correlation(dataframe)

    print("\nEDA completed successfully.")
    print(f"Results directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
