# Run python -m mqtt.mqtt_subscriber
import json
import os
from datetime import datetime

import paho.mqtt.client as mqtt

from src.prediction import predict_rul

# HiveMQ Cloud configuration
from config import (
    MQTT_BROKER,
    MQTT_PORT,
    MQTT_USERNAME,
    MQTT_PASSWORD,
    MQTT_TOPIC
)

# Latest reading file
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LATEST_DATA_FILE = os.path.join(
    BASE_DIR,
    "mqtt",
    "latest_reading.json"
)


def save_latest_reading(reading):

    temp_file = LATEST_DATA_FILE + ".tmp"

    with open(temp_file, "w") as file:
        json.dump(reading, file, indent=4)

    os.replace(temp_file, LATEST_DATA_FILE)


def on_connect(client, userdata, flags, reason_code, properties):

    if reason_code == 0:
        print("Connected to HiveMQ Cloud!")

        client.subscribe(MQTT_TOPIC, qos=1)

        print("Subscribed to:", MQTT_TOPIC)

    else:
        print("Connection failed:", reason_code)


def on_message(client, userdata, message):

    try:
        payload = message.payload.decode("utf-8")

        reading = json.loads(payload)

        battery_id = reading["battery_id"]
        discharge_cycle = reading["discharge_cycle"]
        capacity_Ah = reading["capacity_Ah"]
        avg_voltage = reading["avg_voltage"]
        avg_current = reading["avg_current"]
        avg_temperature = reading["avg_temperature"]
        SOH = reading["SOH"]

        # ML prediction
        predicted_rul = predict_rul(
            discharge_cycle,
            capacity_Ah,
            avg_voltage,
            avg_current,
            avg_temperature,
            SOH
        )

        # Add prediction and timestamp
        reading["predicted_rul"] = predicted_rul

        reading["received_at"] = datetime.now().isoformat(
            timespec="seconds"
        )

        # Save latest reading for Streamlit
        save_latest_reading(reading)

        print("\n========== BATTERY STATUS ==========")

        print("Battery ID:", battery_id)
        print("Discharge Cycle:", discharge_cycle)
        print("Capacity:", capacity_Ah, "Ah")
        print("Average Voltage:", avg_voltage, "V")
        print("Average Current:", avg_current, "A")
        print("Average Temperature:", avg_temperature, "°C")
        print("SOH:", SOH, "%")

        print("------------------------------------")
        print("Predicted RUL:", predicted_rul, "cycles")
        print("Saved latest reading:", LATEST_DATA_FILE)
        print("====================================")

    except Exception as error:
        print("Error processing MQTT message:", error)


def main():

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="EV_Battery_Subscriber"
    )

    client.username_pw_set(
        MQTT_USERNAME,
        MQTT_PASSWORD
    )

    client.tls_set()

    client.on_connect = on_connect
    client.on_message = on_message

    print("Connecting to HiveMQ Cloud...")

    try:
        client.connect(MQTT_BROKER, MQTT_PORT, 60)
        client.loop_forever()

    except KeyboardInterrupt:
        print("\nSubscriber stopped.")
        client.disconnect()

    except Exception as error:
        print("MQTT error:", error)


if __name__ == "__main__":
    main()
