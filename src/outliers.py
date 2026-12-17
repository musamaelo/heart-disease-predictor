
from pathlib import Path

import numpy as np
import pandas as pd


class OutlierHandler:
    def __init__(self, dataframe: pd.DataFrame):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")

        self.df = dataframe.copy()
        self.audit_log = []

    # --------------------------------------------------
    # 1. VALIDATION
    # --------------------------------------------------

    def _validate_columns(self, columns):
        if columns is None:
            columns = self.df.select_dtypes(
                include=np.number
            ).columns.tolist()

        if isinstance(columns, str):
            columns = [columns]

        missing = set(columns) - set(self.df.columns)

        if missing:
            raise KeyError(f"Unknown columns: {missing}")

        non_numeric = [
            col for col in columns
            if not pd.api.types.is_numeric_dtype(self.df[col])
        ]

        if non_numeric:
            raise TypeError(
                f"Outlier detection requires numeric columns: "
                f"{non_numeric}"
            )

        return list(columns)

    # --------------------------------------------------
    # 2. OUTLIER DETECTION: IQR
    # --------------------------------------------------

    def detect_iqr(self, columns=None, multiplier=1.5):
        """
        Detect outliers using the IQR method.

        Returns a dictionary containing:
        - Lower bound
        - Upper bound
        - Outlier mask
        - Outlier count
        """

        if multiplier <= 0:
            raise ValueError("multiplier must be positive.")

        columns = self._validate_columns(columns)
        results = {}

        for col in columns:
            series = self.df[col].dropna()

            if series.empty:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1

            lower = q1 - multiplier * iqr
            upper = q3 + multiplier * iqr

            mask = (
                (self.df[col] < lower) |
                (self.df[col] > upper)
            ).fillna(False)

            results[col] = {
                "lower_bound": lower,
                "upper_bound": upper,
                "outlier_mask": mask,
                "outlier_count": int(mask.sum()),
            }

        return results

    # --------------------------------------------------
    # 3. OUTLIER DETECTION: Z-SCORE
    # --------------------------------------------------

    def detect_zscore(self, columns=None, threshold=3):
        """
        Detect outliers using the absolute Z-score.
        """

        if threshold <= 0:
            raise ValueError("threshold must be positive.")

        columns = self._validate_columns(columns)
        results = {}

        for col in columns:
            series = self.df[col]
            mean = series.mean()
            std = series.std(ddof=0)

            if pd.isna(std) or std == 0:
                z_scores = pd.Series(
                    0.0, index=self.df.index
                )
            else:
                z_scores = (series - mean) / std

            mask = (z_scores.abs() > threshold).fillna(False)

            results[col] = {
                "threshold": threshold,
                "outlier_mask": mask,
                "outlier_count": int(mask.sum()),
            }

        return results

    # --------------------------------------------------
    # 4. OUTLIER SUMMARY
    # --------------------------------------------------

    def outlier_summary(self, method="iqr", columns=None,
                        multiplier=1.5, threshold=3):
        """
        Return outlier counts and percentages per column.
        """

        if method == "iqr":
            results = self.detect_iqr(
                columns, multiplier
            )
        elif method == "zscore":
            results = self.detect_zscore(
                columns, threshold
            )
        else:
            raise ValueError(
                "method must be 'iqr' or 'zscore'."
            )

        summary = []

        for col, result in results.items():
            count = result["outlier_count"]
            total = self.df[col].notna().sum()

            summary.append({
                "column": col,
                "outlier_count": count,
                "total_valid_values": int(total),
                "outlier_percentage": (
                    count / total * 100 if total else 0
                ),
            })

        return pd.DataFrame(summary)

    # --------------------------------------------------
    # 5. VISUALIZATION
    # --------------------------------------------------

    def plot_outliers(self, columns=None):
        """Display boxplots for selected numeric columns."""

        import matplotlib.pyplot as plt

        columns = self._validate_columns(columns)

        for col in columns:
            self.df.boxplot(column=col)
            plt.title(f"Outlier Analysis: {col}")
            plt.ylabel(col)
            plt.tight_layout()
            plt.show()

    # --------------------------------------------------
    # 6. AUDIT LOG
    # --------------------------------------------------

    def _record_operation(
        self,
        column,
        method,
        strategy,
        outliers_before,
        outliers_after,
        rows_removed=0,
        values_modified=0,
        status="success",
    ):
        self.audit_log.append({
            "column": column,
            "method": method,
            "strategy": strategy,
            "outliers_before": outliers_before,
            "outliers_after": outliers_after,
            "rows_removed": rows_removed,
            "values_modified": values_modified,
            "status": status,
        })

    # --------------------------------------------------
    # 7. CAP OUTLIERS USING IQR
    # --------------------------------------------------

    def cap_iqr(self, columns=None, multiplier=1.5):
        """
        Replace values outside IQR bounds with the
        corresponding lower or upper bound.
        """

        results = self.detect_iqr(columns, multiplier)

        for col, result in results.items():
            before = result["outlier_count"]
            lower = result["lower_bound"]
            upper = result["upper_bound"]

            original = self.df[col].copy()

            self.df[col] = self.df[col].clip(
                lower=lower,
                upper=upper
            )

            after_result = self.detect_iqr(
                [col], multiplier
            )
            after = after_result[col]["outlier_count"]

            modified = int(
                (original.notna() &
                 (original != self.df[col])).sum()
            )

            self._record_operation(
                column=col,
                method="iqr",
                strategy="cap_iqr",
                outliers_before=before,
                outliers_after=after,
                values_modified=modified,
            )

        return self.df

    # --------------------------------------------------
    # 8. CAP OUTLIERS USING PERCENTILES
    # --------------------------------------------------

    def cap_percentile(self, columns=None,
                       lower_percentile=0.01,
                       upper_percentile=0.99):
        """
        Cap values at selected percentile boundaries.
        """

        if not (
            0 <= lower_percentile < upper_percentile <= 1
        ):
            raise ValueError(
                "Invalid percentile boundaries."
            )

        columns = self._validate_columns(columns)

        for col in columns:
            series = self.df[col].dropna()

            if series.empty:
                continue

            lower = series.quantile(lower_percentile)
            upper = series.quantile(upper_percentile)

            before = int(
                ((self.df[col] < lower) |
                 (self.df[col] > upper)).sum()
            )

            original = self.df[col].copy()

            self.df[col] = self.df[col].clip(
                lower=lower,
                upper=upper
            )

            after = int(
                ((self.df[col] < lower) |
                 (self.df[col] > upper)).sum()
            )

            modified = int(
                (original.notna() &
                 (original != self.df[col])).sum()
            )

            self._record_operation(
                column=col,
                method="percentile",
                strategy="cap_percentile",
                outliers_before=before,
                outliers_after=after,
                values_modified=modified,
            )

        return self.df

    # --------------------------------------------------
    # 9. REMOVE OUTLIER ROWS
    # --------------------------------------------------

    def remove_outliers(self, columns=None,
                        method="iqr", multiplier=1.5,
                        threshold=3):
        """
        Remove rows containing an outlier in any
        selected column.
        """

        if method == "iqr":
            results = self.detect_iqr(
                columns, multiplier
            )
        elif method == "zscore":
            results = self.detect_zscore(
                columns, threshold
            )
        else:
            raise ValueError(
                "method must be 'iqr' or 'zscore'."
            )

        combined_mask = pd.Series(
            False, index=self.df.index
        )

        for result in results.values():
            combined_mask |= result["outlier_mask"]

        rows_removed = int(combined_mask.sum())

        for col, result in results.items():
            self._record_operation(
                column=col,
                method=method,
                strategy="remove_rows",
                outliers_before=result["outlier_count"],
                outliers_after=0,
                rows_removed=rows_removed,
            )

        self.df = self.df.loc[~combined_mask].copy()

        return self.df

    # --------------------------------------------------
    # 10. CONFIGURABLE OUTLIER HANDLING
    # --------------------------------------------------

    def handle_outliers(self, strategies):
        """
        Apply configured outlier treatment.

        Supported strategies:
        - cap_iqr
        - cap_percentile
        - remove_iqr
        - remove_zscore

        Example:
        {
            "Age": "cap_iqr",
            "Cholesterol": "cap_percentile",
            "RestingBP": "remove_iqr"
        }

        For percentile configuration:
        {
            "Cholesterol": {
                "strategy": "cap_percentile",
                "lower": 0.01,
                "upper": 0.99
            }
        }
        """

        original_df = self.df
        original_log_length = len(self.audit_log)

        self.df = original_df.copy()

        try:
            for col, config in strategies.items():
                if col not in self.df.columns:
                    raise KeyError(f"Unknown column: {col}")

                if isinstance(config, str):
                    strategy = config
                    options = {}
                elif isinstance(config, dict):
                    strategy = config.get("strategy")
                    options = config
                else:
                    raise TypeError(
                        f"Invalid configuration for {col}."
                    )

                if strategy == "cap_iqr":
                    self.cap_iqr(
                        [col],
                        multiplier=options.get(
                            "multiplier", 1.5
                        )
                    )

                elif strategy == "cap_percentile":
                    self.cap_percentile(
                        [col],
                        lower_percentile=options.get(
                            "lower", 0.01
                        ),
                        upper_percentile=options.get(
                            "upper", 0.99
                        )
                    )

                elif strategy == "remove_iqr":
                    self.remove_outliers(
                        [col],
                        method="iqr",
                        multiplier=options.get(
                            "multiplier", 1.5
                        )
                    )

                elif strategy == "remove_zscore":
                    self.remove_outliers(
                        [col],
                        method="zscore",
                        threshold=options.get(
                            "threshold", 3
                        )
                    )

                else:
                    raise ValueError(
                        f"Unsupported strategy '{strategy}'."
                    )

            return self.df

        except Exception:
            self.df = original_df
            self.audit_log = self.audit_log[
                :original_log_length
            ]
            raise

    # --------------------------------------------------
    # 11. REPORTING
    # --------------------------------------------------

    def get_audit_report(self):
        return pd.DataFrame(self.audit_log)

    def save_audit_report(self, filepath):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.get_audit_report().to_csv(
            path, index=False
        )

    def save_cleaned_data(self, filepath):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.df.to_csv(path, index=False)

    def get_data(self):
        return self.df.copy()
