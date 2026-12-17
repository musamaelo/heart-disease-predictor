
"""Data ingestion utilities."""

import pandas as pd

from src.config import DATA_FILE_PATH, PROCESSED_DATA_DIR


def load_data() -> pd.DataFrame:
    """
    Load the raw heart disease dataset.

    Returns:
        pd.DataFrame: Loaded dataset.
    
    Raises:
        FileNotFoundError: If the dataset does not exist.
        ValueError: If the dataset is empty.
    """
    if not DATA_FILE_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_FILE_PATH}\n"
            "Please ensure that heart.csv is located inside "
            "the project's data/raw/ directory."
        )

    if not DATA_FILE_PATH.is_file():
        raise FileNotFoundError(
            f"The specified dataset path is not a file: {DATA_FILE_PATH}"
        )

    dataframe = pd.read_csv(DATA_FILE_PATH)

    if dataframe.empty:
        raise ValueError(
            f"The dataset is empty: {DATA_FILE_PATH}"
        )

    return dataframe


def save_raw_copy(dataframe: pd.DataFrame) -> None:
    """
    Save a copy of the loaded dataset to the processed directory.

    Args:
        dataframe: Dataset to save.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("Cannot save an empty DataFrame.")

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PROCESSED_DATA_DIR / "loaded_data.csv"

    dataframe.to_csv(output_path, index=False)

    print(f"Dataset copy saved to: {output_path}")


if __name__ == "__main__":
    dataframe = load_data()
    print(f"Dataset loaded successfully: {dataframe.shape}")
    save_raw_copy(dataframe)
