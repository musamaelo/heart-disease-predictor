from pathlib import Path

# project root directory
PROJECT_PATH = Path()

PROJECT_ROOT = PROJECT_PATH.resolve().parent

# data directories
RAW_DATA_DIR = PROJECT_ROOT/'data'/'raw'
INTERIM_DATA_DIR = PROJECT_ROOT/'data'/'interim'
PROCESSED_DATA_DIR = PROJECT_ROOT/'data'/'processed'
DATA_FILE_PATH = RAW_DATA_DIR/'heart.csv'

# model directory
MODEL_DIR = PROJECT_ROOT/'models'

# report directory
REPORTS_DIR = PROJECT_ROOT/'reports'

TARGET_COLUMN = "HeartDisease"
TEST_SIZE = 0.2
RANDOM_STATE =42
