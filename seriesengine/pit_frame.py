from __future__ import annotations

import pandas as pd
from datetime import datetime, timezone


class PITDataFrame(pd.DataFrame):
    """
    DataFrame subclass that adds to_pit_series() for converting sparse
    release-event data into a daily point-in-time series.

    Expected columns from SeriesEngineV2 methods include:
        release_date (str/date): When the value was released/known
        actual_value (float): The primary value column
        growth, prior_value, rolling_mean, rolling_std, z_score, etc.

    Usage:
        df = engine.get_release_events(series_id, start_date)
        pit = df.to_pit_series(value_col="actual_value", fill=True)
    """

    _metadata = ["_pit_date_col"]

    def __init__(self, *args, **kwargs):
        self._pit_date_col = kwargs.pop("pit_date_col", "release_date")
        super().__init__(*args, **kwargs)

    @property
    def _constructor(self):
        def _construct(*args, **kwargs):
            return PITDataFrame(*args, **kwargs, pit_date_col=self._pit_date_col)
        return _construct

    def to_pit_series(
        self,
        value_col: str | None = None,
        fill: bool = True,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """
        Convert this sparse release-event DataFrame into a daily point-in-time series.

        Parameters:
            value_col: The column to expand into a daily series.
                If None, auto-detects from known columns:
                'growth', 'actual_value', 'z_score', 'rolling_mean',
                'rolling_std', 'percentile_rank'.
            fill: If True, forward-fill between release dates.
                If False, leave NaN on days without a release event.
            start_date: Start of the daily timeline (inferred from data if None).
            end_date: End of the daily timeline (today if None).

        Returns:
            DataFrame with columns: date, <value_col>
        """
        if self.empty:
            return pd.DataFrame()

        date_col = self._pit_date_col

        # Ensure date_col is datetime
        df = self.copy()
        df[date_col] = pd.to_datetime(df[date_col]).dt.normalize()
        if date_col not in df.columns:
            raise ValueError(f"Column '{date_col}' not found in DataFrame")

        # Auto-detect value column if not provided
        if value_col is None:
            value_col = self._detect_value_col(df)
            if value_col is None:
                raise ValueError(
                    "Could not auto-detect value column. "
                    "Available columns: " + ", ".join(df.columns)
                )

        if value_col not in df.columns:
            raise ValueError(f"Column '{value_col}' not found in DataFrame")

        # Ensure numeric
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")

        # Build daily timeline
        start_dt = (
            pd.to_datetime(start_date).normalize()
            if start_date
            else df[date_col].min().normalize()
        )
        end_dt = (
            pd.to_datetime(end_date).normalize()
            if end_date
            else pd.Timestamp.now(tz=timezone.utc).replace(tzinfo=None).normalize()
        )

        timeline = pd.DataFrame({date_col: pd.date_range(start=start_dt, end=end_dt, freq="D")})

        # Merge: each day gets the value from the latest release on or before that day
        df_sorted = df.sort_values(date_col)
        pit = pd.merge_asof(
            timeline,
            df_sorted[[date_col, value_col]],
            on=date_col,
            direction="backward",
        )

        if not fill:
            # Only keep values on actual release dates; everything else NaN
            release_dates = df[date_col].drop_duplicates().sort_values()
            pit.loc[~pit[date_col].isin(release_dates), value_col] = None

        # Format output
        pit[date_col] = pit[date_col].dt.strftime("%Y-%m-%d")
        pit = pit.rename(columns={date_col: "date"})

        return pit[["date", value_col]]

    @staticmethod
    def _detect_value_col(df: pd.DataFrame) -> str | None:
        """Auto-detect the primary value column."""
        priority = ["growth", "actual_value", "z_score", "rolling_mean", "rolling_std", "percentile_rank"]
        for col in priority:
            if col in df.columns:
                return col
        return None