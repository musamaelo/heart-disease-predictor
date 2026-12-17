
"""Target class distribution diagnostics."""

import pandas as pd
import matplotlib.pyplot as plt


class ClassBalanceAnalyzer:
    def __init__(
        self,
        dataframe: pd.DataFrame,
        target_column: str,
    ):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")

        if target_column not in dataframe.columns:
            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        self.data = dataframe.copy()
        self.target_column = target_column

    def report(self, imbalance_threshold: float = 1.5) -> dict:
        if imbalance_threshold < 1:
            raise ValueError("imbalance_threshold must be at least 1.")

        target = self.data[self.target_column]
        counts = target.value_counts(dropna=False)
        total = len(target)

        if total == 0:
            raise ValueError("Cannot assess class balance on empty data.")

        non_missing_counts = target.value_counts(dropna=True)
        if non_missing_counts.empty:
            raise ValueError("Target contains no non-missing classes.")

        proportions = non_missing_counts / non_missing_counts.sum()
        largest = int(non_missing_counts.max())
        smallest = int(non_missing_counts.min())
        ratio = largest / smallest if smallest else float("inf")

        return {
            "target_column": self.target_column,
            "total_rows": total,
            "missing_target_count": int(target.isna().sum()),
            "class_counts": counts.to_dict(),
            "class_percentages": (
                (proportions * 100).round(2).to_dict()
            ),
            "imbalance_ratio": round(ratio, 3),
            "threshold": imbalance_threshold,
            "assessment": (
                "potential class imbalance"
                if ratio >= imbalance_threshold
                else "no substantial imbalance detected"
            ),
        }

    def compare(self, other: pd.DataFrame) -> pd.DataFrame:
        """Compare target proportions, for example train vs test."""
        if self.target_column not in other.columns:
            raise ValueError(
                f"Target column '{self.target_column}' "
                "not found in comparison data."
            )

        original = self.data[self.target_column].value_counts(
            normalize=True, dropna=False
        )
        comparison = other[self.target_column].value_counts(
            normalize=True, dropna=False
        )

        result = pd.concat(
            [original.rename("original"), comparison.rename("comparison")],
            axis=1,
        ).fillna(0)

        result.index.name = self.target_column
        return result.mul(100).round(2)

    def plot(self):
        counts = self.data[self.target_column].value_counts(
            dropna=False
        )

        if counts.empty:
            raise ValueError("Target column contains no values to plot.")

        ax = counts.plot(
            kind="bar",
            figsize=(7, 4),
            edgecolor="black",
        )
        ax.set_title(f"Class distribution: {self.target_column}")
        ax.set_xlabel("Class")
        ax.set_ylabel("Number of records")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.show()
