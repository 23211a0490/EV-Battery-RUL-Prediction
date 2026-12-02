
import os
import sys
import json

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from streamlit_autorefresh import st_autorefresh

# Project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from config import DATASET_PATH, EOL_THRESHOLD
from src.prediction import predict_rul


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="EV Battery RUL Prediction",
    page_icon="🔋",
    layout="wide"
)

st.title("🔋 EV Battery Remaining Useful Life Prediction")
st.caption(
    "Machine Learning-Based Battery Health Monitoring "
    "| NASA Dataset | MQTT | Extra Trees Regression"
)


# =====================================
# FILE PATHS
# =====================================

MQTT_DATA_FILE = os.path.join(
    BASE_DIR,
    "mqtt",
    "latest_reading.json"
)


# =====================================
# LOAD DATASET
# =====================================

if not os.path.exists(DATASET_PATH):
    st.error("Processed battery dataset not found.")
    st.stop()

df = pd.read_csv(DATASET_PATH)

battery_ids = sorted(df["battery_id"].unique())


# =====================================
# SIDEBAR
# =====================================

st.sidebar.header("Dashboard Settings")

selected_battery = st.sidebar.selectbox(
    "Select Historical Battery",
    battery_ids
)

show_mqtt = st.sidebar.checkbox(
    "Enable MQTT monitoring",
    value=True
)


# =====================================
# MQTT AUTO REFRESH
# =====================================

if show_mqtt:
    st_autorefresh(
        interval=2000,
        limit=None,
        key="mqtt_refresh"
    )


# =====================================
# READ LATEST MQTT DATA
# =====================================

mqtt_data = None

if os.path.exists(MQTT_DATA_FILE):

    try:
        with open(MQTT_DATA_FILE, "r") as file:
            mqtt_data = json.load(file)

    except (json.JSONDecodeError, OSError):
        mqtt_data = None


# =====================================
# MQTT BATTERY MONITORING
# =====================================

st.header("1. MQTT Battery Monitoring")

if mqtt_data:

    st.success("MQTT reading available")

    mqtt_battery = mqtt_data.get("battery_id", "Unknown")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Battery SOH",
        f"{mqtt_data['SOH']:.2f}%"
    )

    col2.metric(
        "Predicted RUL",
        f"{mqtt_data['predicted_rul']:.2f} cycles"
    )

    col3.metric(
        "Capacity",
        f"{mqtt_data['capacity_Ah']:.3f} Ah"
    )

    col4.metric(
        "Temperature",
        f"{mqtt_data['avg_temperature']:.2f} °C"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Battery ID",
        mqtt_battery
    )

    col2.metric(
        "Discharge Cycle",
        mqtt_data["discharge_cycle"]
    )

    col3.metric(
        "Average Voltage",
        f"{mqtt_data['avg_voltage']:.3f} V"
    )

    st.caption(
        "Last received: "
        + str(mqtt_data.get("received_at", "Timestamp unavailable"))
    )

    st.info(
        "These are historical NASA battery readings replayed "
        "through MQTT simulation, not physical live sensor measurements."
    )

else:

    st.warning(
        "No MQTT data available. Start the MQTT subscriber "
        "and publisher to receive battery readings."
    )


st.divider()


# =====================================
# HISTORICAL BATTERY DATA
# =====================================

battery_df = df[
    df["battery_id"] == selected_battery
].sort_values("discharge_cycle").copy()

latest = battery_df.iloc[-1]

valid_records = battery_df[
    battery_df["SOH"] >= EOL_THRESHOLD
]

if not valid_records.empty:
    prediction_record = valid_records.iloc[0]
else:
    prediction_record = latest


# =====================================
# BATTERY HEALTH INFORMATION
# =====================================

st.header("2. Historical Battery Health Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Latest SOH",
    f"{latest['SOH']:.2f}%"
)

col2.metric(
    "Latest Capacity",
    f"{latest['capacity_Ah']:.3f} Ah"
)

col3.metric(
    "Total Discharge Cycles",
    int(latest["discharge_cycle"])
)

col4.metric(
    "End-of-Life Threshold",
    f"{EOL_THRESHOLD}%"
)


# =====================================
# SOH GRAPH
# =====================================

st.header("3. Battery SOH Degradation")

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    battery_df["discharge_cycle"],
    battery_df["SOH"],
    label="Battery SOH"
)

ax.axhline(
    y=EOL_THRESHOLD,
    linestyle="--",
    label="80% EOL Threshold"
)

ax.set_xlabel("Discharge Cycle")
ax.set_ylabel("State of Health (%)")
ax.set_title(f"{selected_battery} - SOH Degradation")

ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)


# =====================================
# CAPACITY DEGRADATION GRAPH
# =====================================

st.header("4. Battery Capacity Degradation")

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    battery_df["discharge_cycle"],
    battery_df["capacity_Ah"],
    label="Capacity",
    color="green"
)

ax.set_xlabel("Discharge Cycle")
ax.set_ylabel("Capacity (Ah)")
ax.set_title(f"{selected_battery} - Capacity Degradation")

ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)


# =====================================
# VOLTAGE AND TEMPERATURE
# =====================================

st.header("5. Voltage and Temperature Monitoring")

col1, col2 = st.columns(2)

with col1:

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(
        battery_df["discharge_cycle"],
        battery_df["avg_voltage"]
    )

    ax.set_xlabel("Discharge Cycle")
    ax.set_ylabel("Average Voltage (V)")
    ax.set_title("Voltage Trend")
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)


with col2:

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(
        battery_df["discharge_cycle"],
        battery_df["avg_temperature"],
        color="orange"
    )

    ax.set_xlabel("Discharge Cycle")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Temperature Trend")
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)


# =====================================
# RUL ANALYSIS GRAPH
# =====================================

st.header("6. Actual vs Model-Predicted RUL")

plot_df = battery_df.copy()

plot_df = plot_df[
    plot_df["SOH"] >= EOL_THRESHOLD
].copy()

if not plot_df.empty:

    try:

        predictions = []

        for _, row in plot_df.iterrows():

            prediction = predict_rul(
                row["discharge_cycle"],
                row["capacity_Ah"],
                row["avg_voltage"],
                row["avg_current"],
                row["avg_temperature"],
                row["SOH"]
            )

            predictions.append(prediction)

        plot_df["Predicted_RUL"] = predictions

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.plot(
            plot_df["discharge_cycle"],
            plot_df["RUL_cycles"],
            label="Dataset RUL"
        )

        ax.plot(
            plot_df["discharge_cycle"],
            plot_df["Predicted_RUL"],
            linestyle="--",
            label="ML Predicted RUL"
        )

        ax.set_xlabel("Discharge Cycle")
        ax.set_ylabel("Remaining Useful Life (Cycles)")
        ax.set_title(f"{selected_battery} - RUL Comparison")

        ax.legend()
        ax.grid(True)

        st.pyplot(fig)
        plt.close(fig)

    except Exception as error:
        st.error(f"RUL graph error: {error}")

else:

    st.warning("No records available above the EOL threshold.")


# =====================================
# MANUAL RUL PREDICTION
# =====================================

st.header("7. Manual Remaining Useful Life Prediction")

st.write(
    "Enter battery parameters to estimate the remaining "
    "discharge cycles using the trained ML model."
)

col1, col2 = st.columns(2)

with col1:

    discharge_cycle = st.number_input(
        "Discharge Cycle",
        min_value=1,
        value=int(prediction_record["discharge_cycle"])
    )

    capacity_Ah = st.number_input(
        "Capacity (Ah)",
        min_value=0.0,
        value=float(prediction_record["capacity_Ah"])
    )

    avg_voltage = st.number_input(
        "Average Voltage (V)",
        min_value=0.0,
        value=float(prediction_record["avg_voltage"])
    )


with col2:

    avg_current = st.number_input(
        "Average Current (A)",
        value=float(prediction_record["avg_current"])
    )

    avg_temperature = st.number_input(
        "Average Temperature (°C)",
        value=float(prediction_record["avg_temperature"])
    )

    SOH = st.number_input(
        "State of Health (%)",
        min_value=0.0,
        max_value=100.0,
        value=float(prediction_record["SOH"])
    )


if st.button("Predict Remaining Useful Life"):

    try:

        predicted_rul = predict_rul(
            discharge_cycle,
            capacity_Ah,
            avg_voltage,
            avg_current,
            avg_temperature,
            SOH
        )

        st.success(
            f"Estimated Remaining Useful Life: "
            f"{predicted_rul} discharge cycles"
        )

        st.caption(
            "This is an ML estimate based on the NASA dataset, "
            "not a guaranteed battery-life measurement."
        )

    except Exception as error:

        st.error(f"Prediction error: {error}")


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "EV Battery Remaining Useful Life Prediction "
    "| NASA Lithium-Ion Battery Aging Dataset "
    "| MQTT Simulation | Extra Trees Regression"
)
