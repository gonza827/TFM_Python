"""
Expand the 10 reference scenarios into a 10,000-row synthetic dataset.

The script creates 1,000 variations around each reference scenario.
It writes:
- data/processed/synthetic_dataset.csv

The generated records are synthetic training/evaluation data.
They are not measurements acquired from Wokwi or physical hardware.
"""

from pathlib import Path
import csv
import random

# -----------------------------
# Configuration
# -----------------------------

RANDOM_SEED = 42
SAMPLES_PER_SCENARIO = 1_000
OUTPUT_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "processed"
    / "synthetic_dataset.csv"
)

# Maximum random variation around each reference point.
# These values are experimental assumptions and can be adjusted.
VARIATION = {
    "voltage": 0.40,       # volts
    "current": 0.20,       # amperes
    "temperature": 3.0,    # degrees Celsius
    "humidity": 5.0,        # percentage points
}

# Sensor/model limits used to keep generated values within plausible ranges.
LIMITS = {
    "voltage": (0.0, 15.0),
    "current": (0.0, 6.0),
    "temperature": (-10.0, 100.0),
    "humidity": (0.0, 100.0),
}

# The ten reference scenarios previously defined for the TFM.
# Each scenario is the center of a group of 1,000 generated samples.
REFERENCE_SCENARIOS = [
    {
        "scenario_id": 0,
        "label": "normal",
        "voltage": 12.0,
        "current": 2.0,
        "temperature": 35.0,
        "humidity": 40.0,
    },
    {
        "scenario_id": 1,
        "label": "overvoltage",
        "voltage": 14.0,
        "current": 2.0,
        "temperature": 35.0,
        "humidity": 40.0,
    },
    {
        "scenario_id": 2,
        "label": "voltage_drop",
        "voltage": 9.0,
        "current": 2.0,
        "temperature": 35.0,
        "humidity": 40.0,
    },
    {
        "scenario_id": 3,
        "label": "overcurrent",
        "voltage": 12.0,
        "current": 5.5,
        "temperature": 35.0,
        "humidity": 40.0,
    },
    {
        "scenario_id": 4,
        "label": "overtemperature",
        "voltage": 12.0,
        "current": 2.0,
        "temperature": 75.0,
        "humidity": 40.0,
    },
    {
        "scenario_id": 5,
        "label": "high_humidity",
        "voltage": 12.0,
        "current": 2.0,
        "temperature": 35.0,
        "humidity": 80.0,
    },
    {
        "scenario_id": 6,
        "label": "temperature_humidity",
        "voltage": 12.0,
        "current": 2.0,
        "temperature": 75.0,
        "humidity": 80.0,
    },
    {
        "scenario_id": 7,
        "label": "current_temperature",
        "voltage": 12.0,
        "current": 5.5,
        "temperature": 75.0,
        "humidity": 40.0,
    },
    {
        "scenario_id": 8,
        "label": "voltage_humidity",
        "voltage": 14.0,
        "current": 2.0,
        "temperature": 35.0,
        "humidity": 80.0,
    },
    {
        "scenario_id": 9,
        "label": "multiple_anomalies",
        "voltage": 14.0,
        "current": 5.5,
        "temperature": 75.0,
        "humidity": 80.0,
    },
]


def clamp(value, lower, upper):
    """Keep a numeric value within the specified limits."""
    return max(lower, min(value, upper))


def generate_variation(reference_value, variation, limits, decimals):
    """Generate one perturbed value around a reference value."""
    generated_value = random.uniform(
        reference_value - variation,
        reference_value + variation,
    )
    generated_value = clamp(generated_value, limits[0], limits[1])
    return round(generated_value, decimals)


def generate_dataset():
    """Generate the requested number of samples for every reference scenario."""
    rows = []

    for scenario in REFERENCE_SCENARIOS:
        for sample_index in range(1, SAMPLES_PER_SCENARIO + 1):
            voltage = generate_variation(
                scenario["voltage"],
                VARIATION["voltage"],
                LIMITS["voltage"],
                2,
            )
            current = generate_variation(
                scenario["current"],
                VARIATION["current"],
                LIMITS["current"],
                2,
            )
            temperature = generate_variation(
                scenario["temperature"],
                VARIATION["temperature"],
                LIMITS["temperature"],
                1,
            )
            humidity = generate_variation(
                scenario["humidity"],
                VARIATION["humidity"],
                LIMITS["humidity"],
                1,
            )

            rows.append({
                "sample_id": f'{scenario["scenario_id"]}_{sample_index:04d}',
                "scenario_id": scenario["scenario_id"],
                "label": scenario["label"],
                "voltage": voltage,
                "current": current,
                "temperature": temperature,
                "humidity": humidity,
                "power": round(voltage * current, 2),
            })

    random.shuffle(rows)
    return rows


def save_dataset(rows):
    """Save the generated dataset as a CSV file."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id",
        "scenario_id",
        "label",
        "voltage",
        "current",
        "temperature",
        "humidity",
        "power",
    ]

    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    random.seed(RANDOM_SEED)

    dataset = generate_dataset()
    save_dataset(dataset)

    print("Synthetic dataset generated successfully.")
    print(f"Total samples: {len(dataset)}")
    print(f"Reference scenarios: {len(REFERENCE_SCENARIOS)}")
    print(f"Samples per scenario: {SAMPLES_PER_SCENARIO}")
    print(f"Output file: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
