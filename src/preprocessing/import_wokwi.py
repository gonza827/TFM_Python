
from pathlib import Path
import pandas as pd

# Directorio principal del proyecto Python
BASE_DIR = Path(__file__).resolve().parents[2]

# Archivos de entrada y salida
INPUT_FILE = BASE_DIR / "data" / "raw" / "wokwi_serial.log"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "wokwi_reference.csv"

# Escenarios de referencia, en el mismo orden que el YAML
SCENARIOS = {
    0: "normal",
    1: "sobretension",
    2: "caida_tension",
    3: "sobrecorriente",
    4: "sobretemperatura",
    5: "humedad_elevada",
    6: "temperatura_humedad",
    7: "corriente_temperatura",
    8: "tension_humedad",
    9: "multiples_anomalias",
}


def load_serial_data(file_path):
    """Extrae las lecturas CSV del registro serie de Wokwi."""

    records = []

    with open(file_path, "r", encoding="utf-8-sig", errors="replace") as file:
        for line in file:
            line = line.strip()

            if not line or line.startswith("timestamp"):
                continue

            values = line.split(",")

            if len(values) != 6:
                continue

            try:
                record = {
                    "timestamp": int(values[0]),
                    "voltage": float(values[1]),
                    "current": float(values[2]),
                    "temperature": float(values[3]),
                    "humidity": float(values[4]),
                    "power": float(values[5]),
                }
                records.append(record)

            except ValueError:
                continue

    return pd.DataFrame(records)


def assign_scenarios(df):
    """
    Asigna escenarios según el tiempo de simulación.

    Supone que cada escenario dura 10 segundos y que
    las lecturas se realizan cada 2 segundos.
    """

    df = df.copy()

    df["scenario_id"] = (df["timestamp"] // 10000).astype(int)

    if (df["scenario_id"] >= len(SCENARIOS)).any():
        raise ValueError(
            "Hay lecturas fuera de los diez escenarios previstos."
        )

    df["scenario"] = df["scenario_id"].map(SCENARIOS)

    return df


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"No se encuentra el archivo: {INPUT_FILE}"
        )

    df = load_serial_data(INPUT_FILE)

    if df.empty:
        raise ValueError("No se han encontrado lecturas numéricas.")

    df = assign_scenarios(df)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("\nIMPORTACIÓN COMPLETADA")
    print("----------------------")
    print(f"Total de registros: {len(df)}")
    print(f"Archivo generado: {OUTPUT_FILE}")

    print("\nRegistros por escenario:")
    print(df["scenario"].value_counts().sort_index())

    print("\nPrimeras lecturas:")
    print(df.head())


if __name__ == "__main__":
    main()
