#Run python -m mqtt.mqtt_publisher then after run streamlit run app.py
import json
import time
import paho.mqtt.client as mqtt

from .battery_simulator import generate_battery_readings


# HiveMQ Cloud credentials
from config import (
    MQTT_BROKER,
    MQTT_PORT,
    MQTT_USERNAME,
    MQTT_PASSWORD,
    MQTT_TOPIC
)


# MQTT client
client = mqtt.Client(
    mqtt.CallbackAPIVersion.VERSION2,
    client_id="EV_Battery_Publisher"
)

client.username_pw_set(
    MQTT_USERNAME,
    MQTT_PASSWORD
)

client.tls_set()


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print("Connected to HiveMQ Cloud successfully!")
    else:
        print("MQTT connection failed:", reason_code)


client.on_connect = on_connect


def main():

    print("Connecting to HiveMQ Cloud...")

    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_start()

    try:
        simulator = generate_battery_readings(
            battery_id="B0005",
            delay=2
        )

        for reading in simulator:

            payload = json.dumps(reading)

            result = client.publish(
                MQTT_TOPIC,
                payload,
                qos=1
            )

            result.wait_for_publish()

            print("\nPublished to MQTT:")
            print(payload)

    except KeyboardInterrupt:
        print("\nPublisher stopped.")

    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()