
import os
from dotenv import load_dotenv

# Project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load credentials from .env file in the project root
load_dotenv(os.path.join(BASE_DIR, ".env"))

# Dataset paths
RAW_DATA_DIR = os.path.join(BASE_DIR, "dataset", "raw")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")

DATASET_PATH = os.path.join(
    PROCESSED_DATA_DIR,
    "battery_cycles.csv"
)

# Model paths
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "battery_rul_model.joblib"
)

# Project settings
EOL_THRESHOLD = 80

FEATURES = [
    "discharge_cycle",
    "capacity_Ah",
    "avg_voltage",
    "avg_current",
    "avg_temperature",
    "SOH"
]

TARGET = "RUL_cycles"

# MQTT Configuration (loaded from .env)
MQTT_BROKER = os.getenv("MQTT_BROKER")
MQTT_PORT = int(os.getenv("MQTT_PORT", 8883))
MQTT_USERNAME = os.getenv("MQTT_USERNAME")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "ev/battery/data")

# Create required directories if missing
os.makedirs(RAW_DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
