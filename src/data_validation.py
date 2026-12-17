
from pathlib import Path
import re

import pandas as pd


class DataRepresentationHandler:
    def __init__(
        self,
        dataframe: pd.DataFrame,
        target_column="HeartDisease",
    ):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")

        if dataframe.columns.duplicated().any():
            raise ValueError("Dataset contains duplicate column names.")

        self.df = dataframe.copy()
        self.target_column = target_column
        self.audit_log = []

    # --------------------------------------------------
    # 1. VALIDATION
    # --------------------------------------------------

    def _validate_columns(self, columns):
        if isinstance(columns, str):
            columns = [columns]

        missing = set(columns) - set(self.df.columns)

        if missing:
            raise KeyError(f"Unknown columns: {missing}")

        return list(columns)

    # --------------------------------------------------
    # 2. INSPECT DATA TYPES
    # --------------------------------------------------

    def inspect_data_types(self):
        """Return column names, data types and missing counts."""

        return pd.DataFrame({
            "column": self.df.columns,
            "data_type": [
                str(dtype) for dtype in self.df.dtypes
            ],
            "missing_count": self.df.isna().sum().values,
            "unique_values": self.df.nunique(
                dropna=True
            ).values,
        })

    # --------------------------------------------------
    # 3. STANDARDIZE COLUMN NAMES
    # --------------------------------------------------

    def standardize_column_names(self):
        """
        Convert column names to lowercase snake_case.

        Example:
        HeartDisease -> heart_disease
        ChestPainType -> chest_pain_type
        """

        original_columns = self.df.columns.tolist()

        new_columns = []

        for column in original_columns:
            name = str(column).strip()

            # Separate CamelCase words.
            name = re.sub(
                r"([a-z0-9])([A-Z])",
                r"\1_\2",
                name,
            )

            name = re.sub(r"[^a-zA-Z0-9]+", "_", name)
            name = name.strip("_").lower()

            new_columns.append(name)

        if len(new_columns) != len(set(new_columns)):
            raise ValueError(
                "Column standardization would create "
                "duplicate column names."
            )

        self.df.columns = new_columns

        changes = [
            f"{old} -> {new}"
            for old, new in zip(
                original_columns, new_columns
            )
            if old != new
        ]

        if changes:
            self._record_operation(
                operation="standardize_column_names",
                column="all columns",
                details="; ".join(changes),
                values_modified=len(changes),
            )

        return self.df

    # --------------------------------------------------
    # 4. CONVERT NUMERIC COLUMNS
    # --------------------------------------------------

    def convert_numeric_columns(self, columns):
        """
        Convert selected columns to numeric.

        Unrecognized values become NaN.
        The resulting missing values are recorded.
        """

        columns = self._validate_columns(columns)

        for col in columns:
            original = self.df[col].copy()
            before_missing = int(original.isna().sum())

            converted = pd.to_numeric(
                original,
                errors="coerce",
            )

            invalid_values = int(
                (original.notna() & converted.isna()).sum()
            )

            self.df[col] = converted

            self._record_operation(
                operation="convert_numeric",
                column=col,
                details="Converted to numeric",
                values_modified=invalid_values,
                missing_before=before_missing,
                missing_after=int(converted.isna().sum()),
                status=(
                    "success" if invalid_values == 0
                    else "success_with_invalid_values"
                ),
            )

        return self.df

    # --------------------------------------------------
    # 5. CONVERT INTEGER COLUMNS
    # --------------------------------------------------

    def convert_integer_columns(self, columns):
        """
        Convert columns to nullable integer types.

        Non-numeric and non-integral values become missing.
        """

        columns = self._validate_columns(columns)

        for col in columns:
            original = self.df[col].copy()
            numeric = pd.to_numeric(
                original,
                errors="coerce",
            )

            valid_integer = (
                numeric.isna() |
                (numeric % 1 == 0)
            )

            invalid_count = int(
                (numeric.notna() & ~valid_integer).sum()
            )

            numeric = numeric.where(valid_integer)

            self.df[col] = numeric.astype("Int64")

            self._record_operation(
                operation="convert_integer",
                column=col,
                details="Converted to nullable Int64",
                values_modified=invalid_count,
                missing_before=int(original.isna().sum()),
                missing_after=int(self.df[col].isna().sum()),
                status=(
                    "success" if invalid_count == 0
                    else "success_with_invalid_values"
                ),
            )

        return self.df

    # --------------------------------------------------
    # 6. STANDARDIZE CATEGORICAL VALUES
    # --------------------------------------------------

    def standardize_categorical_values(
        self,
        columns,
        case="preserve",
    ):
        """
        Remove leading/trailing whitespace and optionally
        standardize text casing.

        case options:
        preserve, lower, upper, title
        """

        columns = self._validate_columns(columns)

        if case not in ("preserve", "lower", "upper", "title"):
            raise ValueError(
                "case must be preserve, lower, upper or title."
            )

        for col in columns:
            original = self.df[col].copy()

            # Preserve missing values.
            cleaned = original.astype("string").str.strip()

            if case == "lower":
                cleaned = cleaned.str.lower()
            elif case == "upper":
                cleaned = cleaned.str.upper()
            elif case == "title":
                cleaned = cleaned.str.title()

            # Restore the original missing-value representation.
            self.df[col] = cleaned

            changed = int(
                (original.astype("string") != cleaned)
                .fillna(False)
                .sum()
            )

            self._record_operation(
                operation="standardize_categories",
                column=col,
                details=f"Whitespace and case: {case}",
                values_modified=changed,
            )

        return self.df

    # --------------------------------------------------
    # 7. MAP CATEGORY VALUES
    # --------------------------------------------------

    def map_categories(self, mappings):
        """
        Replace explicitly specified category values.

        Example:
        {
            "Sex": {"Male": "M", "Female": "F"}
        }
        """

        for col, mapping in mappings.items():
            self._validate_columns([col])

            if not isinstance(mapping, dict):
                raise TypeError(
                    f"Mapping for {col} must be a dictionary."
                )

            original = self.df[col].copy()
            self.df[col] = self.df[col].replace(mapping)

            changed = int(
                (original.astype("string") !=
                 self.df[col].astype("string"))
                .fillna(False)
                .sum()
            )

            self._record_operation(
                operation="map_categories",
                column=col,
                details=str(mapping),
                values_modified=changed,
            )

        return self.df

    # --------------------------------------------------
    # 8. VALIDATE BINARY COLUMNS
    # --------------------------------------------------

    def validate_binary_columns(self, columns):
        """
        Identify values outside the allowed binary set.
        Does not modify the dataset.
        """

        columns = self._validate_columns(columns)
        results = []

        for col in columns:
            invalid_mask = ~self.df[col].isin([0, 1])
            invalid_mask &= self.df[col].notna()

            invalid_values = (
                self.df.loc[invalid_mask, col]
                .value_counts(dropna=False)
                .to_dict()
            )

            results.append({
                "column": col,
                "invalid_count": int(invalid_mask.sum()),
                "invalid_values": invalid_values,
                "valid": not invalid_mask.any(),
            })

        return pd.DataFrame(results)

    # --------------------------------------------------
    # 9. VALIDATE CATEGORICAL COLUMNS
    # --------------------------------------------------

    def validate_categories(self, expected_categories):
        """
        Compare observed categories against expected values.

        Returns unexpected and missing expected categories.
        """

        results = []

        for col, expected in expected_categories.items():
            self._validate_columns([col])

            expected = set(expected)
            observed = set(
                self.df[col].dropna().unique()
            )

            unexpected = observed - expected
            absent = expected - observed

            results.append({
                "column": col,
                "unexpected_categories": sorted(
                    unexpected, key=str
                ),
                "missing_expected_categories": sorted(
                    absent, key=str
                ),
                "valid": len(unexpected) == 0,
            })

        return pd.DataFrame(results)

    # --------------------------------------------------
    # 10. VALIDATE SCHEMA
    # --------------------------------------------------

    def validate_schema(self, expected_columns):
        """
        Compare actual dataset columns with expected columns.
        """

        expected = list(expected_columns)
        actual = self.df.columns.tolist()

        missing = [
            col for col in expected if col not in actual
        ]

        unexpected = [
            col for col in actual if col not in expected
        ]

        return {
            "valid": not missing and not unexpected,
            "missing_columns": missing,
            "unexpected_columns": unexpected,
            "column_order_matches": actual == expected,
        }

    # --------------------------------------------------
    # 11. REPRESENTATION SUMMARY
    # --------------------------------------------------

    def representation_summary(self):
        """Summarize the current dataset representation."""

        return pd.DataFrame({
            "column": self.df.columns,
            "data_type": [
                str(dtype) for dtype in self.df.dtypes
            ],
            "missing_count": self.df.isna().sum().values,
            "unique_values": self.df.nunique(
                dropna=True
            ).values,
        })

    # --------------------------------------------------
    # 12. AUDIT LOGGING
    # --------------------------------------------------

    def _record_operation(
        self,
        operation,
        column,
        details,
        values_modified=0,
        missing_before=None,
        missing_after=None,
        status="success",
    ):
        self.audit_log.append({
            "operation": operation,
            "column": column,
            "details": details,
            "values_modified": values_modified,
            "missing_before": missing_before,
            "missing_after": missing_after,
            "status": status,
        })

    # --------------------------------------------------
    # 13. CONFIGURABLE REPRESENTATION HANDLING
    # --------------------------------------------------

    def handle_representation(self, config):
        """
        Apply explicitly configured transformations.

        Supported operations:
        - numeric
        - integer
        - categorical
        - mapping

        Example configuration:

        {
            "numeric": ["Age", "RestingBP"],
            "integer": ["Age", "RestingBP"],
            "categorical": {
                "Sex": "preserve",
                "ChestPainType": "preserve"
            },
            "mapping": {
                "Sex": {"Male": "M", "Female": "F"}
            }
        }
        """

        original_df = self.df.copy()
        original_log_length = len(self.audit_log)

        try:
            numeric = config.get("numeric", [])
            integer = config.get("integer", [])
            categorical = config.get("categorical", {})
            mappings = config.get("mapping", {})

            if numeric:
                self.convert_numeric_columns(numeric)

            if integer:
                self.convert_integer_columns(integer)

            for col, case in categorical.items():
                self.standardize_categorical_values(
                    [col], case=case
                )

            if mappings:
                self.map_categories(mappings)

            return self.df

        except Exception:
            self.df = original_df
            self.audit_log = self.audit_log[
                :original_log_length
            ]
            raise

    # --------------------------------------------------
    # 14. REPORTING
    # --------------------------------------------------

    def get_audit_report(self):
        return pd.DataFrame(self.audit_log)

    def save_audit_report(self, filepath):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.get_audit_report().to_csv(
            path,
            index=False,
        )

    def save_cleaned_data(self, filepath):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.df.to_csv(
            path,
            index=False,
        )

    def get_data(self):
        return self.df.copy()
