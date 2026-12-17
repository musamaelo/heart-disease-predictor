
"""Central orchestration for the data-quality framework."""

from pathlib import Path

import pandas as pd

from src.dataset_schema import DatasetSchema
from src.missing_values import MissingValueHandler
from src.duplicates import DuplicateHandler
from src.outliers import OutlierHandler
from src.data_validation import DataRepresentationHandler
from src.distribution import DistributionAnalyzer
from src.class_balance import ClassBalanceAnalyzer


class DataQualityWorkflow:
    def __init__(
        self,
        dataframe: pd.DataFrame,
        schema: DatasetSchema,
    ):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Cannot assess an empty dataset.")

        self.data = dataframe.copy()
        self.schema = schema
        self.reports = {}

        # Each handler receives its own copy so that diagnostics
        # do not accidentally change the workflow's original data.
        self.missing_handler = MissingValueHandler(self.data.copy())
        self.duplicate_handler = DuplicateHandler(self.data.copy())
        self.outlier_handler = OutlierHandler(self.data.copy())
        self.representation_handler = DataRepresentationHandler(
            self.data.copy()
        )

        self.distribution_analyzer = DistributionAnalyzer(
            self.data.copy()
        )
        self.balance_analyzer = ClassBalanceAnalyzer(
            self.data.copy(),
            self.schema.target_column,
        )

    def _call_report(self, handler, method_names):
        """Call the first available report method on a handler."""
        for method_name in method_names:
            method = getattr(handler, method_name, None)

            if callable(method):
                return method()

        raise AttributeError(
            f"{handler.__class__.__name__} does not have any of "
            f"these report methods: {method_names}"
        )

    def check_missing_values(self):
        report = self._call_report(
            self.missing_handler,
            [
                "get_missingness_report",
                "missing_summary",
            ],
        )

        self.reports["missing_values"] = report
        return report

    def check_duplicates(self):
        report = self._call_report(
            self.duplicate_handler,
            [
                "duplicate_summary",
            ],
        )

        self.reports["duplicates"] = report
        return report

    def check_outliers(self):
        report = self._call_report(
            self.outlier_handler,
            [
                "outlier_summary",
                "get_outlier_report",
                "summary",
            ],
        )

        self.reports["outliers"] = report
        return report

    def check_representation(self):
        """Inspect column types and basic data representation."""

        rows = []

        for column in self.data.columns:
            series = self.data[column]

            rows.append({
            "column": column,
            "data_type": str(series.dtype),
            "missing_count": int(series.isna().sum()),
            "unique_count": int(series.nunique(dropna=True)),
            "sample_values": series.dropna().unique()[:5].tolist(),
            })

        report = pd.DataFrame(rows)

        self.reports["representation"] = report
        return report

    def check_schema(self):
        expected = set(self.schema.required_columns)
        actual = set(self.data.columns)

        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)

        report = pd.DataFrame([
            {
                "check": "required columns",
                "status": "passed" if not missing else "failed",
                "details": missing,
            },
            {
                "check": "unexpected columns",
                "status": "passed" if not unexpected else "review",
                "details": unexpected,
            },
        ])

        self.reports["schema"] = report
        return report

    def check_ranges(self):
        rows = []

        for column, bounds in self.schema.valid_ranges.items():
            if column not in self.data.columns:
                rows.append({
                    "column": column,
                    "invalid_count": None,
                    "status": "column missing",
                })
                continue

            lower, upper = bounds
            values = pd.to_numeric(
                self.data[column],
                errors="coerce",
            )

            invalid = (
                values.notna()
                & ((values < lower) | (values > upper))
            )

            rows.append({
                "column": column,
                "lower_bound": lower,
                "upper_bound": upper,
                "invalid_count": int(invalid.sum()),
                "status": (
                    "review values"
                    if invalid.any()
                    else "passed"
                ),
            })

        report = pd.DataFrame(rows)
        self.reports["ranges"] = report
        return report

    def check_allowed_values(self):
        rows = []

        for column, allowed in self.schema.allowed_values.items():
            if column not in self.data.columns:
                rows.append({
                    "column": column,
                    "unexpected_count": None,
                    "unexpected_values": [],
                    "status": "column missing",
                })
                continue

            unexpected = self.data.loc[
                self.data[column].notna()
                & ~self.data[column].isin(allowed),
                column,
            ]

            rows.append({
                "column": column,
                "unexpected_count": int(len(unexpected)),
                "unexpected_values": unexpected.unique().tolist(),
                "status": (
                    "review values"
                    if not unexpected.empty
                    else "passed"
                ),
            })

        report = pd.DataFrame(rows)
        self.reports["allowed_values"] = report
        return report

    def check_units(self):
        rows = []

        for column in self.schema.numeric_features:
            unit = self.schema.units.get(column)

            rows.append({
                "column": column,
                "expected_unit": unit,
                "status": (
                    "documented"
                    if unit
                    else "unit metadata missing"
                ),
            })

        report = pd.DataFrame(rows)
        self.reports["units"] = report
        return report

    def check_distributions(self):
        columns = [
            col for col in self.schema.numeric_features
            if col in self.data.columns
        ]

        report = self.distribution_analyzer.summary(columns)
        self.reports["distributions"] = report
        return report

    def check_skewness(self, threshold: float = 1.0):
        columns = [
            col for col in self.schema.numeric_features
            if col in self.data.columns
        ]

        report = self.distribution_analyzer.skewness_report(
            columns=columns,
            threshold=threshold,
        )

        self.reports["skewness"] = report
        return report

    def check_class_balance(self, threshold: float = 1.5):
        report = self.balance_analyzer.report(
            imbalance_threshold=threshold
        )

        self.reports["class_balance"] = report
        return report

    def run_all(self):
        """Run all data-quality diagnostics."""
        self.check_schema()
        self.check_missing_values()
        self.check_duplicates()
        self.check_outliers()
        self.check_representation()
        self.check_ranges()
        self.check_allowed_values()
        self.check_units()
        self.check_distributions()
        self.check_skewness()
        self.check_class_balance()

        return self.reports

    def save_reports(self, output_dir="reports/data_quality"):
        """Save all collected reports to disk."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        for name, report in self.reports.items():
            file_path = output_path / f"{name}"

            if isinstance(report, pd.DataFrame):
                report.to_csv(
                    file_path.with_suffix(".csv"),
                    index=True,
                )

            elif isinstance(report, dict):
                pd.Series(
                    report,
                    dtype=object,
                ).to_json(
                    file_path.with_suffix(".json"),
                    indent=4,
                    default_handler=str,
                )

        print(f"Quality reports saved to: {output_path.resolve()}")
