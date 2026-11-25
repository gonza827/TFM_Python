"""
Generate Experiment 3: generalization to unseen operating ranges.

For each scenario and feature:
- Training samples are drawn from the central 70% of the scenario range.
- Test samples are drawn from the lower and upper 15% edge bands.
- Gaussian sensor noise is added to measured values.
- Labels identify the underlying scenario, not the noisy measurements.

Outputs:
    data/processed/experiment_3_train.csv
    data/processed/experiment_3_test.csv
    data/processed/experiment_3_generalization.csv

This is a controlled synthetic generalization experiment. It evaluates
performance on withheld regions of the defined scenario ranges; it does
not establish generalization to real equipment or unknown fault types.
"""

from pathlib import Path
import csv
import random

RANDOM_SEED = 2027
TRAIN_SAMPLES_PER_CLASS = 700
TEST_SAMPLES_PER_CLASS = 300

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

NOISE_STD = {
    "voltage": 0.25,
    "current": 0.12,
    "temperature": 1.5,
    "humidity": 2.5,
}

MEASUREMENT_LIMITS = {
    "voltage": (0.0, 15.0),
    "current": (0.0, 6.0),
    "temperature": (-10.0, 100.0),
    "humidity": (0.0, 100.0),
}

SCENARIOS = {
    "normal": {
        "voltage": (10.7, 12.95), "current": (0.5, 4.95),
        "temperature": (25.0, 59.8), "humidity": (20.0, 69.8),
    },
    "overvoltage": {
        "voltage": (13.05, 14.5), "current": (0.5, 4.95),
        "temperature": (25.0, 59.8), "humidity": (20.0, 69.8),
    },
    "voltage_drop": {
        "voltage": (8.5, 10.45), "current": (0.5, 4.95),
        "temperature": (25.0, 59.8), "humidity": (20.0, 69.8),
    },
    "overcurrent": {
        "voltage": (10.7, 12.95), "current": (5.05, 5.9),
        "temperature": (25.0, 59.8), "humidity": (20.0, 69.8),
    },
    "overtemperature": {
        "voltage": (10.7, 12.95), "current": (0.5, 4.95),
        "temperature": (60.2, 85.0), "humidity": (20.0, 69.8),
    },
    "high_humidity": {
        "voltage": (10.7, 12.95), "current": (0.5, 4.95),
        "temperature": (25.0, 59.8), "humidity": (70.2, 95.0),
    },
    "temperature_humidity": {
        "voltage": (10.7, 12.95), "current": (0.5, 4.95),
        "temperature": (60.2, 85.0), "humidity": (70.2, 95.0),
    },
    "current_temperature": {
        "voltage": (10.7, 12.95), "current": (5.05, 5.9),
        "temperature": (60.2, 85.0), "humidity": (20.0, 69.8),
    },
    "voltage_humidity": {
        "voltage": (13.05, 14.5), "current": (0.5, 4.95),
        "temperature": (25.0, 59.8), "humidity": (70.2, 95.0),
    },
    "multiple_anomalies": {
        "voltage": (13.05, 14.5), "current": (5.05, 5.9),
        "temperature": (60.2, 85.0), "humidity": (70.2, 95.0),
    },
}

FEATURES = ["voltage", "current", "temperature", "humidity"]
FIELDNAMES = [
    "sample_id", "split", "label",
    "voltage_true", "current_true", "temperature_true", "humidity_true",
    "voltage", "current", "temperature", "humidity",
    "power_true", "power",
]


def sample_training_value(value_range):
    """Sample from the central 70% of a scenario feature range."""
    low, high = value_range
    width = high - low
    return random.uniform(low + 0.15 * width, high - 0.15 * width)


def sample_test_value(value_range):
    """Sample from the withheld lower or upper 15% edge band."""
    low, high = value_range
    width = high - low
    lower_band = (low, low + 0.15 * width)
    upper_band = (high - 0.15 * width, high)
    selected_band = random.choice([lower_band, upper_band])
    return random.uniform(*selected_band)


def add_noise(value, feature):
    """Add Gaussian measurement noise and apply sensor limits."""
    measured = random.gauss(value, NOISE_STD[feature])
    minimum, maximum = MEASUREMENT_LIMITS[feature]
    return max(minimum, min(measured, maximum))


def generate_sample(sample_number, split, label, ranges):
    """Generate one latent sample and its noisy sensor measurements."""
    sampler = sample_training_value if split == "train" else sample_test_value

    true_values = {
        feature: sampler(ranges[feature])
        for feature in FEATURES
    }
    measured_values = {
        feature: add_noise(true_values[feature], feature)
        for feature in FEATURES
    }

    return {
        "sample_id": f"exp3_{sample_number:05d}",
        "split": split,
        "label": label,
        "voltage_true": round(true_values["voltage"], 4),
        "current_true": round(true_values["current"], 4),
        "temperature_true": round(true_values["temperature"], 4),
        "humidity_true": round(true_values["humidity"], 4),
        "voltage": round(measured_values["voltage"], 4),
        "current": round(measured_values["current"], 4),
        "temperature": round(measured_values["temperature"], 4),
        "humidity": round(measured_values["humidity"], 4),
        "power_true": round(
            true_values["voltage"] * true_values["current"], 4
        ),
        "power": round(
            measured_values["voltage"] * measured_values["current"], 4
        ),
    }


def save_csv(path, rows):
    """Write rows to a UTF-8 CSV file."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def main():
    random.seed(RANDOM_SEED)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    train_rows = []
    test_rows = []
    sample_number = 1

    for label, ranges in SCENARIOS.items():
        for _ in range(TRAIN_SAMPLES_PER_CLASS):
            train_rows.append(
                generate_sample(sample_number, "train", label, ranges)
            )
            sample_number += 1

        for _ in range(TEST_SAMPLES_PER_CLASS):
            test_rows.append(
                generate_sample(sample_number, "test", label, ranges)
            )
            sample_number += 1

    random.shuffle(train_rows)
    random.shuffle(test_rows)
    all_rows = train_rows + test_rows
    random.shuffle(all_rows)

    save_csv(PROCESSED_DIR / "experiment_3_train.csv", train_rows)
    save_csv(PROCESSED_DIR / "experiment_3_test.csv", test_rows)
    save_csv(PROCESSED_DIR / "experiment_3_generalization.csv", all_rows)

    print("Experiment 3 datasets generated successfully.")
    print(f"Training samples: {len(train_rows)}")
    print(f"Test samples: {len(test_rows)}")
    print(f"Total samples: {len(all_rows)}")
    print(f"Scenario classes: {len(SCENARIOS)}")
    print(f"Training samples per class: {TRAIN_SAMPLES_PER_CLASS}")
    print(f"Test samples per class: {TEST_SAMPLES_PER_CLASS}")
    print(f"Output directory: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
