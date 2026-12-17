
"""Dataset-specific schema and validation metadata."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DatasetSchema:
    target_column: str
    numeric_features: list[str]
    categorical_features: list[str]
    binary_features: list[str] = field(default_factory=list)
    target_classes: list[Any] = field(default_factory=list)

    # Document expected units; do not infer units from values.
    units: dict[str, str] = field(default_factory=dict)

    # Plausibility limits, not automatic cleaning boundaries.
    valid_ranges: dict[str, tuple[float, float]] = field(
        default_factory=dict
    )

    # Permitted values for categorical/binary columns.
    allowed_values: dict[str, list[Any]] = field(default_factory=dict)

    @property
    def feature_columns(self) -> list[str]:
        return self.numeric_features + self.categorical_features

    @property
    def required_columns(self) -> list[str]:
        return self.feature_columns + [self.target_column]


HEART_SCHEMA = DatasetSchema(
    target_column="HeartDisease",
    numeric_features=[
        "Age", "RestingBP", "Cholesterol",
        "FastingBS", "MaxHR", "Oldpeak",
    ],
    categorical_features=[
        "Sex", "ChestPainType", "RestingECG",
        "ExerciseAngina", "ST_Slope",
    ],
    binary_features=["FastingBS", "HeartDisease"],
    target_classes=[0, 1],
    units={
        "Age": "years",
        "RestingBP": "mmHg",
        "Cholesterol": "mg/dL",
        "MaxHR": "beats/minute",
        "Oldpeak": "dataset-defined; verify source documentation",
        "FastingBS": "binary indicator; verify source definition",
    },
    valid_ranges={
        "Age": (0, 120),
        "RestingBP": (0, 300),
        "Cholesterol": (0, 1000),
        "FastingBS": (0, 1),
        "MaxHR": (0, 300),
        "Oldpeak": (-20, 20),
    },
    allowed_values={
        "Sex": ["M", "F"],
        "ChestPainType": ["TA", "ATA", "NAP", "ASY"],
        "RestingECG": ["Normal", "ST", "LVH"],
        "ExerciseAngina": ["Y", "N"],
        "ST_Slope": ["Up", "Flat", "Down"],
        "FastingBS": [0, 1],
        "HeartDisease": [0, 1],
    },
)
