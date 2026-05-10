from __future__ import annotations
from datetime import datetime, timezone
import sys
from pathlib import Path

# Add project root to path for imports
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import pandas as pd
from typing import Dict
from providers.base_provider import BaseProvider


class SeriesEngine:
    """
    Engine for single-series time series operations.
    
    Responsible for:
    - get_release_events()     # core
    - get_daily_series()       # forward-fill
    - get_growth()             # vintage-consistent growth
    - get_revision_stats()     # revision magnitude, direction, std dev
    - get_descriptive_stats()  # rolling std dev, z-score, percentile rank
    """
    
    def __init__(self, provider: BaseProvider | None = None):
        self.provider = provider

    def _provider_or_raise(self, provider: BaseProvider | None = None) -> BaseProvider:
        p = provider or self.provider
        if p is None:
            raise ValueError("No provider supplied. Pass provider argument or initialize SeriesEngine(provider=...).")
        return p

    def get_release_events(
        self,
        series_id: str,
        start_date: str,
        first_release_only: bool = True,
        labels: dict | None = None,
        provider: BaseProvider | None = None,
    ) -> pd.DataFrame:
        """
        Get release events (when data was released) for a series.
        
        Parameters:
            series_id: The data series identifier
            start_date: Start date for filtering events
            first_release_only: If True, only return first releases (not revisions)
            labels: Optional label overrides
            provider: Data provider instance
            
        Returns:
            DataFrame with columns: series_id, release_date, reference_period, actual_value, revision_number
        """
        p = self._provider_or_raise(provider)
        labels = labels or {}

        df = p.fetch_vintages(series_id, start_date).sort_values(["date", "realtime_start"])

        # Standardize types
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["realtime_start"] = pd.to_datetime(df["realtime_start"]).dt.normalize()
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

        # Getting revision numbers
        df["revision_number"] = df.groupby("date").cumcount() + 1
        start_dt = pd.to_datetime(start_date).normalize()
        df_event = df[df["realtime_start"] >= start_dt].copy()

        # Filtering for only first release
        if first_release_only:
            df_event = df_event[df_event["revision_number"] == 1]

        # Renaming columns
        df_event = df_event.rename(columns={"realtime_start": "release_date", "date": "reference_period", "value": "actual_value"})

        # Relabeling columns if provided
        actual_label = labels.get(series_id, series_id)
        df_event["series_id"] = actual_label

        df_event = df_event[["series_id", "release_date", "reference_period", "actual_value", "revision_number"]]

        return df_event

    def get_daily_series(
        self,
        series_id: str,
        start_date: str,
        label: str | None = None,
        provider: BaseProvider | None = None,
    ) -> pd.DataFrame:
        """
        Get daily forward-filled series.
        
        Parameters:
            series_id: The data series identifier
            start_date: Start date for the series
            label: Optional label override
            provider: Data provider instance
            
        Returns:
            DataFrame with columns: series_id, date, reference_period, value
        """
        p = self._provider_or_raise(provider)
        df = p.fetch_vintages(series_id, start_date)

        # Standardize types
        df["realtime_start"] = pd.to_datetime(df["realtime_start"]).dt.normalize()
        df["realtime_end"] = pd.to_datetime(df["realtime_end"]).dt.normalize()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

        # Creating timeline
        timeline = pd.date_range(start=start_date, end=datetime.now(timezone.utc).strftime("%Y-%m-%d"), freq="D")
        col_name = label if label else series_id
        rows = []

        # Forward-fill logic: for each day, get the latest valid value
        for as_of in timeline:
            mask = (df["realtime_start"] <= as_of) & (df["realtime_end"] >= as_of)
            valid = df[mask]
            if not valid.empty:
                latest = valid.sort_values("date", ascending=False).iloc[0]
                rows.append({
                    "series_id": col_name,
                    "date": as_of,
                    "reference_period": latest["date"],
                    "value": latest["value"]
                })
            else:
                rows.append({
                    "series_id": col_name,
                    "date": as_of,
                    "reference_period": None,
                    "value": None
                })

        df_daily = pd.DataFrame(rows)

        # Formatting date columns
        df_daily["date"] = df_daily["date"].dt.strftime("%Y-%m-%d")
        df_daily["reference_period"] = pd.to_datetime(df_daily["reference_period"]).dt.strftime("%Y-%m-%d")

        return df_daily[["series_id", "date", "reference_period", "value"]]

    def get_growth(
        self,
        series_id: str,
        start_date: str,
        method: str = "pct_change",
        annualise: bool = False,
        first_release_only: bool = True,
        provider: BaseProvider | None = None,
    ) -> pd.DataFrame:
        """
        Calculate vintage-consistent growth rates.
        
        Parameters:
            series_id: The data series identifier
            start_date: Start date for analysis
            method: 'pct_change' or 'diff'
            annualise: Whether to annualize the growth rate
            first_release_only: Use only first release data
            provider: Data provider instance
            
        Returns:
            DataFrame with growth calculations
        """
        p = self._provider_or_raise(provider)

        # Get release events
        df_events = self.get_release_events(series_id, start_date, first_release_only, provider=p)
        
        if df_events.empty:
            return pd.DataFrame()

        # Get full history for prior-period lookups
        df_hist = p.fetch_vintages(series_id, "1999-12-31")

        # Standardize history
        df_hist["date"] = pd.to_datetime(df_hist["date"]).dt.normalize()
        df_hist["realtime_start"] = pd.to_datetime(df_hist["realtime_start"]).dt.normalize()
        df_hist["realtime_end"] = pd.to_datetime(df_hist["realtime_end"]).dt.normalize()

        # Get frequency metadata
        meta = p.fetch_metadata(series_id)
        offset = pd.DateOffset(years=1) if method == "yoy" else meta["offset"]

        rows = []
        for _, event in df_events.iterrows():
            rel_date = pd.to_datetime(event["release_date"])
            curr_ref = pd.to_datetime(event["reference_period"])
            prior_ref = curr_ref - offset

            # Find the value as of the release date
            mask = (df_hist["date"] == prior_ref) & \
                   (df_hist["realtime_start"] <= rel_date) & \
                   (df_hist["realtime_end"] >= rel_date)

            prior_candidates = df_hist[mask]
            if prior_candidates.empty:
                continue

            prior_row = prior_candidates.sort_values("realtime_start").iloc[-1]
            prior_val = prior_row["value"]
            curr_val = event["actual_value"]

            # Compute growth
            if method == "diff":
                stat = curr_val - prior_val
            else:
                stat = (curr_val / prior_val) - 1
                if annualise:
                    stat = ((1 + stat) ** meta["periods_per_year"]) - 1

            rows.append({
                "series_id": event["series_id"],
                "release_date": rel_date,
                "reference_period": curr_ref,
                "actual_value": curr_val,
                "prior_value": prior_val,
                "growth": stat,
                "revision_number": event["revision_number"]
            })

        result = pd.DataFrame(rows)

        # Formatting
        if not result.empty:
            for col in ["release_date", "reference_period"]:
                result[col] = result[col].dt.strftime("%Y-%m-%d")

        return result

    def get_revision_stats(
        self,
        series_id: str,
        start_date: str,
        provider: BaseProvider | None = None,
    ) -> pd.DataFrame:
        """
        Calculate revision statistics (magnitude, direction, std dev).
        
        Parameters:
            series_id: The data series identifier
            start_date: Start date for analysis
            provider: Data provider instance
            
        Returns:
            DataFrame with revision statistics per reference period
        """
        p = self._provider_or_raise(provider)
        
        df = p.fetch_vintages(series_id, start_date)
        
        # Standardize types
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["realtime_start"] = pd.to_datetime(df["realtime_start"]).dt.normalize()
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        
        # Get revision numbers
        df["revision_number"] = df.groupby("date").cumcount() + 1
        
        # Filter to periods with revisions (more than 1 revision)
        revisions = df.groupby("date").filter(lambda x: len(x) > 1)
        
        if revisions.empty:
            return pd.DataFrame()
        
        # Calculate stats per reference period
        stats = []
        for ref_date, group in revisions.groupby("date"):
            values = group.sort_values("realtime_start")["value"]
            first_val = values.iloc[0]
            latest_val = values.iloc[-1]
            
            # Magnitude: absolute change from first to latest
            magnitude = latest_val - first_val
            
            # Direction: 1 if upward, -1 if downward, 0 if unchanged
            direction = 1 if magnitude > 0 else (-1 if magnitude < 0 else 0)
            
            # Std dev of revisions
            std_dev = values.std() if len(values) > 1 else 0
            
            stats.append({
                "series_id": series_id,
                "reference_period": ref_date,
                "revision_count": len(values),
                "first_value": first_val,
                "latest_value": latest_val,
                "revision_magnitude": magnitude,
                "revision_direction": direction,
                "revision_std_dev": std_dev
            })
        
        result = pd.DataFrame(stats)
        
        if not result.empty:
            result["reference_period"] = pd.to_datetime(result["reference_period"]).dt.strftime("%Y-%m-%d")
        
        return result

    def get_descriptive_stats(
        self,
        series_id: str,
        start_date: str,
        window: int = 30,
        provider: BaseProvider | None = None,
    ) -> pd.DataFrame:
        """
        Calculate rolling statistics (std dev, z-score, percentile rank).
        
        Parameters:
            series_id: The data series identifier
            start_date: Start date for analysis
            window: Rolling window size (default 30 days)
            provider: Data provider instance
            
        Returns:
            DataFrame with rolling descriptive statistics
        """
        # Get daily series
        daily_df = self.get_daily_series(series_id, start_date, provider=provider)
        
        if daily_df.empty or "value" not in daily_df.columns:
            return pd.DataFrame()
        
        # Convert to datetime for calculations
        daily_df["date"] = pd.to_datetime(daily_df["date"])
        
        # Drop NaN values for calculations
        values = daily_df["value"].dropna()
        
        if len(values) < 2:
            return daily_df
        
        # Calculate rolling stats
        rolling_std = values.rolling(window=window, min_periods=1).std()
        rolling_mean = values.rolling(window=window, min_periods=1).mean()
        
        # Z-score: (value - rolling_mean) / rolling_std
        daily_df["z_score"] = (daily_df["value"] - rolling_mean) / rolling_std
        
        # Percentile rank: percent of values below current value
        daily_df["percentile_rank"] = values.rank(pct=True) * 100
        
        # Rolling standard deviation
        daily_df["rolling_std"] = rolling_std
        
        # Format date back to string
        daily_df["date"] = daily_df["date"].dt.strftime("%Y-%m-%d")

        return daily_df


if __name__ == "__main__":
    from providers.fred_provider import FredProvider

    fred_key = "79bd13604bbe0db51d65ce6dfdca87fb"
    provider = FredProvider(fred_key)
    engine = SeriesEngine(provider=provider)

    series_id = "A191RL1Q225SBEA"  # Real GDP
    start_date = "2024-01-01"

    print("=" * 60)
    print("1. get_release_events()")
    print("=" * 60)
    df = engine.get_release_events(series_id, start_date, first_release_only=True)
    print(df.to_string())
    print()

    print("=" * 60)
    print("2. get_daily_series()")
    print("=" * 60)
    df = engine.get_daily_series(series_id, start_date)
    print(df.head(10).to_string())
    print(f"... ({len(df)} total rows)")
    print()

    print("=" * 60)
    print("3. get_growth()")
    print("=" * 60)
    df = engine.get_growth(series_id, start_date, method="pct_change", annualise=False)
    print(df.to_string())
    print()

    print("=" * 60)
    print("4. get_revision_stats()")
    print("=" * 60)
    df = engine.get_revision_stats(series_id, start_date)
    print(df.to_string())
    print()

    print("=" * 60)
    print("5. get_descriptive_stats()")
    print("=" * 60)
    df = engine.get_descriptive_stats(series_id, start_date, window=30)
    print(df.head(10).to_string())
    print(f"... ({len(df)} total rows)")
