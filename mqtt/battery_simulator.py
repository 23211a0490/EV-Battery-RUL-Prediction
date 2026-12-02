import os
import time
import pandas as pd

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset path
DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "processed",
    "battery_cycles.csv"
)


def generate_battery_readings(battery_id="B0005", delay=2):
    """
    Simulates live battery readings using NASA dataset records.
    """

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError("Battery dataset not found!")

    df = pd.read_csv(DATASET_PATH)

    battery_df = df[df["battery_id"] == battery_id].copy()
    battery_df = battery_df.sort_values("discharge_cycle")

    if battery_df.empty:
        raise ValueError(f"No records found for {battery_id}")

    print(f"\nStarting battery simulation: {battery_id}")
    print("----------------------------------------")

    while True:
        for _, row in battery_df.iterrows():

            reading = {
                "battery_id": battery_id,
                "discharge_cycle": int(row["discharge_cycle"]),
                "capacity_Ah": float(row["capacity_Ah"]),
                "avg_voltage": float(row["avg_voltage"]),
                "avg_current": float(row["avg_current"]),
                "avg_temperature": float(row["avg_temperature"]),
                "SOH": float(row["SOH"])
            }

            print("\nSimulated Battery Reading:")
            print(reading)

            yield reading

            time.sleep(delay)


if __name__ == "__main__":

    simulator = generate_battery_readings(
        battery_id="B0005",
        delay=2
    )

    for reading in simulator:
        pass