
"""Numeric distribution diagnostics."""

import pandas as pd
import matplotlib.pyplot as plt


class DistributionAnalyzer:
    def __init__(self, dataframe: pd.DataFrame):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")

        self.data = dataframe.copy()
        self.audit_log = []

    def _numeric_columns(self, columns=None):
        if columns is None:
            return self.data.select_dtypes(include="number").columns.tolist()

        missing = [col for col in columns if col not in self.data.columns]
        if missing:
            raise ValueError(f"Columns not found: {missing}")

        non_numeric = [
            col for col in columns
            if not pd.api.types.is_numeric_dtype(self.data[col])
        ]
        if non_numeric:
            raise TypeError(f"Columns must be numeric: {non_numeric}")

        return list(columns)

    def summary(self, columns=None) -> pd.DataFrame:
        selected = self._numeric_columns(columns)

        if not selected:
            return pd.DataFrame()

        result = self.data[selected].describe().T
        result["skewness"] = self.data[selected].skew()
        result["missing_count"] = self.data[selected].isna().sum()
        result["zero_count"] = self.data[selected].eq(0).sum()
        result["unique_count"] = self.data[selected].nunique()

        return result

    def skewness_report(
        self,
        columns=None,
        threshold: float = 1.0,
    ) -> pd.DataFrame:
        if threshold < 0:
            raise ValueError("threshold must be zero or greater.")

        selected = self._numeric_columns(columns)
        skewness = self.data[selected].skew()

        report = pd.DataFrame({
            "skewness": skewness,
            "absolute_skewness": skewness.abs(),
        })

        report["assessment"] = report["absolute_skewness"].apply(
            lambda value: (
                "high skewness"
                if value > threshold
                else "within threshold"
            )
        )

        return report.sort_values(
            "absolute_skewness",
            ascending=False,
        )

    def plot_distributions(self, columns=None, bins: int = 30):
        if bins < 1:
            raise ValueError("bins must be at least 1.")

        selected = self._numeric_columns(columns)

        if not selected:
            raise ValueError("No numeric columns available to plot.")

        for column in selected:
            values = self.data[column].dropna()

            if values.empty:
                continue

            plt.figure(figsize=(7, 4))
            plt.hist(values, bins=bins, edgecolor="black")
            plt.title(f"Distribution of {column}")
            plt.xlabel(column)
            plt.ylabel("Frequency")
            plt.tight_layout()
            plt.show()

    def compare_distributions(
        self,
        other: pd.DataFrame,
        columns=None,
    ) -> pd.DataFrame:
        """Compare descriptive statistics with another dataset."""
        if not isinstance(other, pd.DataFrame):
            raise TypeError("other must be a pandas DataFrame.")

        selected = self._numeric_columns(columns)
        missing = [col for col in selected if col not in other.columns]

        if missing:
            raise ValueError(
                f"Columns missing from comparison dataset: {missing}"
            )

        non_numeric = [
            col for col in selected
            if not pd.api.types.is_numeric_dtype(other[col])
        ]
        if non_numeric:
            raise TypeError(
                f"Comparison columns must be numeric: {non_numeric}"
            )

        rows = []
        for column in selected:
            rows.append({
                "column": column,
                "original_mean": self.data[column].mean(),
                "comparison_mean": other[column].mean(),
                "original_std": self.data[column].std(),
                "comparison_std": other[column].std(),
                "original_skewness": self.data[column].skew(),
                "comparison_skewness": other[column].skew(),
            })

        return pd.DataFrame(rows).set_index("column")
