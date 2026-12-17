
from pathlib import Path

# Absolute path to config.py
CONFIG_FILE = Path(__file__).resolve()

# Absolute path to src/
SRC_DIR = CONFIG_FILE.parent

# Absolute path to project root
PROJECT_ROOT = SRC_DIR.parent

# Project directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Dataset
DATA_FILE_PATH = RAW_DATA_DIR / "heart.csv"

# Other directories
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Model configuration
TARGET_COLUMN = "HeartDisease"
TEST_SIZE = 0.2
RANDOM_STATE = 42
