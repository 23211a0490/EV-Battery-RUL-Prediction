
import os
import sys
import numpy as np
import pandas as pd
from scipy.io import loadmat

# Project root
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, BASE_DIR)

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, EOL_THRESHOLD


BATTERY_IDS = ["B0005", "B0006", "B0007", "B0018"]


def extract_battery_data(battery_id):

    file_path = os.path.join(
        RAW_DATA_DIR,
        battery_id + ".mat"
    )

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"NASA file not found: {file_path}"
        )

    mat = loadmat(
        file_path,
        squeeze_me=True,
        struct_as_record=False
    )

    battery = mat[battery_id]

    records = []

    discharge_cycle = 0

    for cycle in np.atleast_1d(battery.cycle):

        if str(cycle.type).lower() != "discharge":
            continue

        data = cycle.data

        discharge_cycle += 1

        voltage = np.asarray(
            data.Voltage_measured,
            dtype=float
        )

        current = np.asarray(
            data.Current_measured,
            dtype=float
        )

        temperature = np.asarray(
            data.Temperature_measured,
            dtype=float
        )

        capacity = float(data.Capacity)

        records.append({
            "battery_id": battery_id,
            "discharge_cycle": discharge_cycle,
            "capacity_Ah": capacity,
            "avg_voltage": float(np.mean(voltage)),
            "avg_current": float(np.mean(current)),
            "avg_temperature": float(np.mean(temperature))
        })

    return records


def main():

    all_records = []

    for battery_id in BATTERY_IDS:

        print(f"\nProcessing {battery_id}...")

        records = extract_battery_data(battery_id)

        if not records:
            print("No discharge records found.")
            continue

        battery_df = pd.DataFrame(records)

        # First discharge capacity
        initial_capacity = battery_df.iloc[0]["capacity_Ah"]

        # Calculate State of Health
        battery_df["SOH"] = (
            battery_df["capacity_Ah"] /
            initial_capacity
        ) * 100

        # Find first cycle reaching or falling below EOL threshold
        eol_records = battery_df[
            battery_df["SOH"] <= EOL_THRESHOLD
        ]

        if eol_records.empty:
            raise ValueError(
                f"EOL threshold not reached for {battery_id}"
            )

        eol_cycle = int(
            eol_records.iloc[0]["discharge_cycle"]
        )

        # Calculate Remaining Useful Life
        battery_df["RUL_cycles"] = (
            eol_cycle - battery_df["discharge_cycle"]
        ).clip(lower=0)

        print("Discharge cycles:", len(battery_df))
        print("Initial capacity:", round(initial_capacity, 4))
        print("Final SOH:", round(battery_df.iloc[-1]["SOH"], 2))
        print("EOL cycle:", eol_cycle)

        all_records.extend(
            battery_df.to_dict(orient="records")
        )

    # Combine all battery records
    final_df = pd.DataFrame(all_records)

    # Create output directory
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    output_path = os.path.join(
        PROCESSED_DATA_DIR,
        "battery_cycles.csv"
    )

    final_df.to_csv(output_path, index=False)

    print("\n====================================")
    print("DATA PREPROCESSING COMPLETED")
    print("====================================")

    print("Total records:", len(final_df))
    print("Batteries:", final_df["battery_id"].nunique())
    print("Saved dataset:", output_path)

    print("\nDataset preview:")
    print(final_df.head())


if __name__ == "__main__":
    main()
