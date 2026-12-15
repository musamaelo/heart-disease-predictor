import pandas as pd
from src.config import (
   DATA_FILE_PATH,
   PROCESSED_DATA_DIR,
)

def load_data() -> pd.DataFrame:
    """
    load the heart disease csv file
    """
    if not DATA_FILE_PATH.exists():
        raise FileNotFoundError(f"The file path {DATA_FILE_PATH} does not exist")
    df = pd.read_csv(DATA_FILE_PATH)
    return df    
        

def save_raw_copy(dataframe:pd.DataFrame) -> None:
    """
    Save a copy of the loaded data
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DATA_DIR / "loaded_data.csv"
    dataframe.to_csv(output_path, index=False)
    print(f"Saved loaded data to :{output_path}")


if __name__ == "__main__":
    dataframe = load_data()
    save_raw_copy(dataframe)
    