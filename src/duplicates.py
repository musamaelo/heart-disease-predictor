
from pathlib import Path

import pandas as pd


class DuplicateHandler:
    def __init__(
        self,
        dataframe: pd.DataFrame,
        target_column="HeartDisease",
    ):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")

        if target_column not in dataframe.columns:
            raise KeyError(
                f"Target column '{target_column}' not found."
            )

        self.df = dataframe.copy()
        self.target_column = target_column
        self.audit_log = []

    # --------------------------------------------------
    # 1. VALIDATION
    # --------------------------------------------------

    def _validate_columns(self, columns):
        if columns is None:
            columns = [
                col for col in self.df.columns
                if col != self.target_column
            ]

        if isinstance(columns, str):
            columns = [columns]

        missing = set(columns) - set(self.df.columns)

        if missing:
            raise KeyError(f"Unknown columns: {missing}")

        return list(columns)

    # --------------------------------------------------
    # 2. EXACT DUPLICATE DETECTION
    # --------------------------------------------------

    def find_exact_duplicates(self, keep=False):
        """
        Find rows identical across every column.

        keep=False:
            Mark every member of a duplicate group.

        keep='first':
            Mark duplicate occurrences after the first.
        """

        if keep not in (False, "first", "last"):
            raise ValueError(
                "keep must be False, 'first', or 'last'."
            )

        mask = self.df.duplicated(keep=keep)

        return self.df.loc[mask].copy()

    # --------------------------------------------------
    # 3. FEATURE DUPLICATE DETECTION
    # --------------------------------------------------

    def find_feature_duplicates(
        self,
        columns=None,
        keep=False,
    ):
        """
        Find rows with identical predictor values.

        The target column is excluded by default.
        """

        columns = self._validate_columns(columns)

        if not columns:
            raise ValueError(
                "At least one feature column is required."
            )

        if keep not in (False, "first", "last"):
            raise ValueError(
                "keep must be False, 'first', or 'last'."
            )

        mask = self.df.duplicated(
            subset=columns,
            keep=keep,
        )

        return self.df.loc[mask].copy()

    # --------------------------------------------------
    # 4. CONFLICTING TARGET DETECTION
    # --------------------------------------------------

    def find_conflicting_duplicates(self, columns=None):
        """
        Find identical feature combinations with
        different target labels.
        """

        columns = self._validate_columns(columns)

        if not columns:
            raise ValueError(
                "At least one feature column is required."
            )

        # Count distinct target labels for each feature group.
        target_counts = (
            self.df.groupby(
                columns,
                dropna=False
            )[self.target_column]
            .transform("nunique")
        )

        conflict_mask = target_counts > 1

        return self.df.loc[conflict_mask].copy()

    # --------------------------------------------------
    # 5. DUPLICATE SUMMARY
    # --------------------------------------------------

    def duplicate_summary(self, columns=None):
        """
        Summarize exact, feature and conflicting duplicates.
        """

        columns = self._validate_columns(columns)

        exact_count = int(
            self.df.duplicated(keep="first").sum()
        )

        feature_mask = self.df.duplicated(
            subset=columns,
            keep="first",
        )

        feature_count = int(feature_mask.sum())

        conflicts = self.find_conflicting_duplicates(
            columns
        )

        if conflicts.empty:
            conflicting_groups = 0
        else:
            conflicting_groups = len(
                conflicts[columns].drop_duplicates()
            )

        summary = pd.DataFrame({
            "category": [
                "Exact duplicate rows",
                "Feature duplicate rows",
                "Conflicting feature groups",
                "Rows in conflicting groups",
            ],
            "count": [
                exact_count,
                feature_count,
                conflicting_groups,
                len(conflicts),
            ],
        })

        return summary

    # --------------------------------------------------
    # 6. AUDIT LOGGING
    # --------------------------------------------------

    def _record_operation(
        self,
        operation,
        duplicate_type,
        rows_before,
        rows_after,
        rows_removed=0,
        status="success",
    ):
        self.audit_log.append({
            "operation": operation,
            "duplicate_type": duplicate_type,
            "rows_before": rows_before,
            "rows_after": rows_after,
            "rows_removed": rows_removed,
            "status": status,
        })

    # --------------------------------------------------
    # 7. REMOVE EXACT DUPLICATES
    # --------------------------------------------------

    def remove_exact_duplicates(self):
        """
        Remove exact duplicate rows, retaining the first.
        """

        rows_before = len(self.df)

        self.df = self.df.drop_duplicates(
            keep="first"
        ).copy()

        rows_after = len(self.df)
        removed = rows_before - rows_after

        self._record_operation(
            operation="remove_exact_duplicates",
            duplicate_type="exact",
            rows_before=rows_before,
            rows_after=rows_after,
            rows_removed=removed,
        )

        return self.df

    # --------------------------------------------------
    # 8. REMOVE NON-CONFLICTING FEATURE DUPLICATES
    # --------------------------------------------------

    def remove_feature_duplicates(self, columns=None):
        """
        Remove repeated feature combinations only when
        their target labels are consistent.

        Conflicting feature groups are preserved.
        """

        columns = self._validate_columns(columns)

        if not columns:
            raise ValueError(
                "At least one feature column is required."
            )

        rows_before = len(self.df)

        target_counts = (
            self.df.groupby(
                columns,
                dropna=False
            )[self.target_column]
            .transform("nunique")
        )

        conflicting_mask = target_counts > 1

        duplicate_mask = self.df.duplicated(
            subset=columns,
            keep="first",
        )

        # Remove only duplicates belonging to groups
        # with consistent target labels.
        removable_mask = (
            duplicate_mask & ~conflicting_mask
        )

        rows_removed = int(removable_mask.sum())

        self.df = self.df.loc[
            ~removable_mask
        ].copy()

        rows_after = len(self.df)

        self._record_operation(
            operation="remove_feature_duplicates",
            duplicate_type="non_conflicting_features",
            rows_before=rows_before,
            rows_after=rows_after,
            rows_removed=rows_removed,
        )

        return self.df

    # --------------------------------------------------
    # 9. CONFIGURABLE DUPLICATE HANDLING
    # --------------------------------------------------

    def handle_duplicates(
        self,
        remove_exact=False,
        remove_features=False,
        columns=None,
    ):
        """
        Apply explicitly requested duplicate treatments.

        Both operations are disabled by default.
        """

        original_df = self.df.copy()
        original_log_length = len(self.audit_log)

        try:
            if remove_exact:
                self.remove_exact_duplicates()

            if remove_features:
                self.remove_feature_duplicates(columns)

            return self.df

        except Exception:
            self.df = original_df
            self.audit_log = self.audit_log[
                :original_log_length
            ]
            raise

    # --------------------------------------------------
    # 10. REPORTING
    # --------------------------------------------------

    def get_audit_report(self):
        return pd.DataFrame(self.audit_log)

    def save_audit_report(self, filepath):
        path = Path(filepath)
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.get_audit_report().to_csv(
            path,
            index=False,
        )

    def save_cleaned_data(self, filepath):
        path = Path(filepath)
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.df.to_csv(
            path,
            index=False,
        )

    def get_data(self):
        return self.df.copy()
