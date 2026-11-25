"""
Generate Experiment 2: variable operating conditions and sensor measurement noise.

The dataset contains:
- 10 scenario classes
- 1,000 samples per class
- Latent physical values (the simulated true values)
- Noisy measured values (the model input features)

The class label is assigned from the latent scenario, not from the noisy
measurement. This allows the experiment to evaluate robustness to sensor noise.

Output:
    data/processed/experiment_2_noise.csv
"""

from pathlib import Path
import csv
import random

# -----------------------------
# Configuration
# -----------------------------

RANDOM_SEED = 2026
SAMPLES_PER_SCENARIO = 1_000

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "experiment_2_noise.csv"
)

# Gaussian measurement noise standard deviations.
NOISE_STD = {
    "voltage": 0.25,
    "current": 0.12,
    "temperature": 1.5,
    "humidity": 2.5,
}

# Measurement limits of the simulated sensor model.
MEASUREMENT_LIMITS = {
    "voltage": (0.0, 15.0),
    "current": (0.0, 6.0),
    "temperature": (-10.0, 100.0),
    "humidity": (0.0, 100.0),
}

# Latent value ranges for each scenario.
# Each anomaly range is on the corresponding side of its experimental
# threshold. Non-fault variables use wider normal operating ranges.
SCENARIOS = {
    "normal": {
        "voltage": (10.7, 12.95),
        "current": (0.5, 4.95),
        "temperature": (25.0, 59.8),
        "humidity": (20.0, 69.8),
    },
    "overvoltage": {
        "voltage": (13.05, 14.5),
        "current": (0.5, 4.95),
        "temperature": (25.0, 59.8),
        "humidity": (20.0, 69.8),
    },
    "voltage_drop": {
        "voltage": (8.5, 10.45),
        "current": (0.5, 4.95),
        "temperature": (25.0, 59.8),
        "humidity": (20.0, 69.8),
    },
    "overcurrent": {
        "voltage": (10.7, 12.95),
        "current": (5.05, 5.9),
        "temperature": (25.0, 59.8),
        "humidity": (20.0, 69.8),
    },
    "overtemperature": {
        "voltage": (10.7, 12.95),
        "current": (0.5, 4.95),
        "temperature": (60.2, 85.0),
        "humidity": (20.0, 69.8),
    },
    "high_humidity": {
        "voltage": (10.7, 12.95),
        "current": (0.5, 4.95),
        "temperature": (25.0, 59.8),
        "humidity": (70.2, 95.0),
    },
    "temperature_humidity": {
        "voltage": (10.7, 12.95),
        "current": (0.5, 4.95),
        "temperature": (60.2, 85.0),
        "humidity": (70.2, 95.0),
    },
    "current_temperature": {
        "voltage": (10.7, 12.95),
        "current": (5.05, 5.9),
        "temperature": (60.2, 85.0),
        "humidity": (20.0, 69.8),
    },
    "voltage_humidity": {
        "voltage": (13.05, 14.5),
        "current": (0.5, 4.95),
        "temperature": (25.0, 59.8),
        "humidity": (70.2, 95.0),
    },
    "multiple_anomalies": {
        "voltage": (13.05, 14.5),
        "current": (5.05, 5.9),
        "temperature": (60.2, 85.0),
        "humidity": (70.2, 95.0),
    },
}


def sample_uniform(value_range):
    """Sample a latent value uniformly from the specified interval."""
    return random.uniform(value_range[0], value_range[1])


def add_measurement_noise(true_value, standard_deviation, limits):
    """Add Gaussian measurement noise and apply sensor limits."""
    measured_value = random.gauss(true_value, standard_deviation)
    measured_value = max(limits[0], min(measured_value, limits[1]))
    return measured_value


def generate_dataset():
    """Generate noisy measurements for all reference scenario classes."""
    rows = []
    sample_number = 1

    for label, ranges in SCENARIOS.items():
        for _ in range(SAMPLES_PER_SCENARIO):
            true_values = {
                feature: sample_uniform(ranges[feature])
                for feature in NOISE_STD
            }

            measured_values = {
                feature: add_measurement_noise(
                    true_values[feature],
                    NOISE_STD[feature],
                    MEASUREMENT_LIMITS[feature],
                )
                for feature in NOISE_STD
            }

            true_power = true_values["voltage"] * true_values["current"]
            measured_power = (
                measured_values["voltage"] * measured_values["current"]
            )

            rows.append({
                "sample_id": f"exp2_{sample_number:05d}",
                "label": label,
                "voltage_true": round(true_values["voltage"], 4),
                "current_true": round(true_values["current"], 4),
                "temperature_true": round(true_values["temperature"], 4),
                "humidity_true": round(true_values["humidity"], 4),
                "voltage": round(measured_values["voltage"], 4),
                "current": round(measured_values["current"], 4),
                "temperature": round(measured_values["temperature"], 4),
                "humidity": round(measured_values["humidity"], 4),
                "power_true": round(true_power, 4),
                "power": round(measured_power, 4),
            })

            sample_number += 1

    random.shuffle(rows)
    return rows


def save_dataset(rows):
    """Save the generated dataset to CSV."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id",
        "label",
        "voltage_true",
        "current_true",
        "temperature_true",
        "humidity_true",
        "voltage",
        "current",
        "temperature",
        "humidity",
        "power_true",
        "power",
    ]

    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    random.seed(RANDOM_SEED)

    dataset = generate_dataset()
    save_dataset(dataset)

    print("Experiment 2 dataset generated successfully.")
    print(f"Total samples: {len(dataset)}")
    print(f"Scenario classes: {len(SCENARIOS)}")
    print(f"Samples per class: {SAMPLES_PER_SCENARIO}")
    print(f"Output file: {OUTPUT_PATH}")
    print("Model input columns: voltage, current, temperature, humidity")
    print("Ground-truth labels are based on latent scenario conditions.")


if __name__ == "__main__":
    main()
