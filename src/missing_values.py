
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt



class MissingValueHandler:
    def __init__(self, dataframe: pd.DataFrame):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")

        self.df = dataframe.copy()
        self.audit_log = []

    def _record_operation(
        self,
        column,
        strategy,
        missing_before,
        missing_after,
        values_filled=0,
        rows_removed=0,
        status="success",
    ):
        self.audit_log.append({
            "column": column,
            "strategy": strategy,
            "missing_before": missing_before,
            "missing_after": missing_after,
            "values_filled": values_filled,
            "rows_removed": rows_removed,
            "status": status,
        })

    def standardize_missing(self, placeholders=None):
        """Convert configured placeholder values to NaN."""
        if placeholders is None:
            placeholders = ["", " ", "NA", "N/A", "null", "NULL"]

        self.df = self.df.replace(placeholders, np.nan)
        return self.df

    def missing_summary(self):
        """Return missing counts and percentages."""
        summary = pd.DataFrame({
            "missing_count": self.df.isna().sum(),
            "missing_percentage": self.df.isna().mean() * 100,
        })

        return summary.sort_values(
            "missing_percentage",
            ascending=False
        )

    def missing_columns(self):
        """Return columns containing missing values."""
        return self.df.columns[self.df.isna().any()].tolist()

    def plot_missingness(self):
        """Plot missing-value counts."""

        missing = self.df.isna().sum()
        missing = missing[missing > 0]

        if missing.empty:
            print("No missing values found.")
            return

        missing.sort_values().plot(kind="barh")
        plt.xlabel("Number of missing values")
        plt.ylabel("Columns")
        plt.title("Missing Values by Column")
        plt.tight_layout()
        plt.show()

    def drop_missing_rows(self, subset=None):
        """Drop rows containing missing values."""
        before = len(self.df)
        self.df = self.df.dropna(subset=subset)
        removed = before - len(self.df)

        self._record_operation(
            column=", ".join(subset) if subset else "all columns",
            strategy="drop_rows",
            missing_before=before,
            missing_after=len(self.df),
            rows_removed=removed,
        )

        return self.df

    def drop_missing_columns(self, threshold=0.5):
        """Drop columns whose missing fraction exceeds threshold."""
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")

        missing_fraction = self.df.isna().mean()
        columns_to_drop = missing_fraction[
            missing_fraction > threshold
        ].index.tolist()

        for col in columns_to_drop:
            before = int(self.df[col].isna().sum())

            self._record_operation(
                column=col,
                strategy="drop_column",
                missing_before=before,
                missing_after=0,
            )

        self.df = self.df.drop(columns=columns_to_drop)
        return self.df

    def mean_imputation(self, columns):
        for col in columns:
            self.df[col] = self.df[col].fillna(self.df[col].mean())
        return self.df

    def median_imputation(self, columns):
        for col in columns:
            self.df[col] = self.df[col].fillna(self.df[col].median())
        return self.df

    def mode_imputation(self, columns):
        for col in columns:
            modes = self.df[col].mode(dropna=True)

            if not modes.empty:
                self.df[col] = self.df[col].fillna(modes.iloc[0])

        return self.df

    def constant_imputation(self, columns, value):
        for col in columns:
            self.df[col] = self.df[col].fillna(value)
        return self.df

    def directional_imputation(self, columns, method="ffill"):
        if method not in ("ffill", "bfill"):
            raise ValueError("method must be 'ffill' or 'bfill'.")

        for col in columns:
            self.df[col] = self.df[col].fillna(method=method)

        return self.df

    def knn_imputation(self, columns, n_neighbors=5):
        """Scale numeric columns, apply KNN, then restore original scale."""
        if not columns:
            raise ValueError("Provide at least one column for KNN.")

        if n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1.")

        missing_columns = set(columns) - set(self.df.columns)
        if missing_columns:
            raise KeyError(f"Unknown columns: {missing_columns}")

        non_numeric = [
            col for col in columns
            if not pd.api.types.is_numeric_dtype(self.df[col])
        ]
        if non_numeric:
            raise TypeError(
                f"KNN requires numeric columns: {non_numeric}"
            )

        all_missing = [
            col for col in columns
            if self.df[col].isna().all()
        ]
        if all_missing:
            raise ValueError(
                f"KNN cannot impute entirely missing columns: {all_missing}"
            )

        original = self.df[columns].copy()
        scaler = StandardScaler()

        scaled = pd.DataFrame(
            scaler.fit_transform(original),
            columns=columns,
            index=original.index,
        )

        imputer = KNNImputer(n_neighbors=n_neighbors)
        imputed = imputer.fit_transform(scaled)

        if imputed.shape[1] != len(columns):
            raise ValueError(
                "KNN changed the number of columns. "
                "Check for entirely missing features."
            )

        restored = scaler.inverse_transform(imputed)

        # Assign only after successful transformation.
        self.df.loc[:, columns] = restored

        return self.df

    def add_missingness_indicators(self, columns=None):
        """Add binary indicators before imputation."""
        if columns is None:
            columns = self.missing_columns()

        for col in columns:
            if col not in self.df.columns:
                raise KeyError(f"Unknown column: {col}")

            indicator = f"{col}_was_missing"

            if indicator not in self.df.columns:
                self.df[indicator] = self.df[col].isna().astype(int)

        return self.df

    def handle_missing(self, strategies, add_indicators=False):
        """
        Apply configured missing-value strategies.

        Supported:
        mean, median, mode, constant, ffill, bfill, drop

        KNN configuration:
        "__knn__": {
            "strategy": "knn",
            "columns": [...],
            "n_neighbors": 5
        }
        """
        # Work on a copy so an unsuccessful operation cannot
        # leave the original dataframe partially changed.
        original_df = self.df
        self.df = original_df.copy()

        try:
            indicator_columns = [
                col for col, strategy in strategies.items()
                if col != "__knn__" and col in self.df.columns
                and self.df[col].isna().any()
            ]

            knn_config = strategies.get("__knn__")
            if knn_config is not None:
                if not isinstance(knn_config, dict):
                    raise TypeError("'__knn__' must contain a dictionary.")

                if knn_config.get("strategy") != "knn":
                    raise ValueError(
                        "The '__knn__' strategy must be 'knn'."
                    )

                knn_columns = knn_config.get("columns", [])
                indicator_columns.extend(
                    col for col in knn_columns
                    if col in self.df.columns
                    and self.df[col].isna().any()
                )

            if add_indicators:
                self.add_missingness_indicators(
                    list(dict.fromkeys(indicator_columns))
                )

            for col, strategy in strategies.items():
                if col == "__knn__":
                    columns = strategy.get("columns", [])
                    n_neighbors = strategy.get("n_neighbors", 5)

                    before = {
                        c: int(self.df[c].isna().sum())
                        for c in columns
                    }

                    # knn_imputation assigns only after it succeeds.
                    self.knn_imputation(columns, n_neighbors)

                    for c in columns:
                        after = int(self.df[c].isna().sum())
                        self._record_operation(
                            column=c,
                            strategy="knn",
                            missing_before=before[c],
                            missing_after=after,
                            values_filled=max(0, before[c] - after),
                        )

                    continue

                if col not in self.df.columns:
                    raise KeyError(f"Unknown column: {col}")

                before = int(self.df[col].isna().sum())
                rows_before = len(self.df)

                if strategy == "mean":
                    self.mean_imputation([col])
                elif strategy == "median":
                    self.median_imputation([col])
                elif strategy == "mode":
                    self.mode_imputation([col])
                elif strategy == "constant":
                    raise ValueError(
                        f"Use a dictionary for constant strategy on '{col}'."
                    )
                elif isinstance(strategy, dict):
                    if strategy.get("strategy") != "constant":
                        raise ValueError(
                            f"Unsupported configuration for '{col}'."
                        )
                    self.constant_imputation(
                        [col], strategy.get("value")
                    )
                elif strategy in ("ffill", "bfill"):
                    self.directional_imputation([col], strategy)
                elif strategy == "drop":
                    self.df = self.df.dropna(subset=[col])
                else:
                    raise ValueError(
                        f"Unsupported strategy '{strategy}' for '{col}'."
                    )

                after = int(self.df[col].isna().sum())
                rows_removed = rows_before - len(self.df)

                values_filled = (
                    0 if strategy == "drop"
                    else max(0, before - after)
                )

                status = (
                    "success" if after == 0 or before == after
                    else "incomplete"
                )

                self._record_operation(
                    column=col,
                    strategy=strategy if isinstance(strategy, str)
                    else strategy.get("strategy"),
                    missing_before=before,
                    missing_after=after,
                    values_filled=values_filled,
                    rows_removed=rows_removed,
                    status=status,
                )

            return self.df

        except Exception:
            # Restore original data if any strategy fails.
            self.df = original_df
            raise

    def get_audit_report(self):
        return pd.DataFrame(self.audit_log)

    def get_missingness_report(self):
        return self.missing_summary()

    def save_audit_report(self, filepath):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.get_audit_report().to_csv(path, index=False)

    def save_cleaned_data(self, filepath):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(path, index=False)

    def get_data(self):
        return self.df.copy()
