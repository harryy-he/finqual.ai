from __future__ import annotations
from datetime import timezone
import sys
from pathlib import Path

# Add project root to path for imports
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import pandas as pd
from providers.base_provider import BaseProvider
from seriesengine.pit_frame import PITDataFrame


class SeriesEngine:
    """
    V2 Series Engine: All methods refactored to use get_release_events as the backbone.
    
    Key improvement over V1:
    - get_daily_series() builds from release events (all revisions) rather than raw vintages
    - get_growth() uses a single get_release_events() call with buffered start_date,
      split into current events and full history for prior-period lookups
    - get_revisions() computes revision stats from grouped release events (all revisions)
    - get_stats() uses buffered release events/growth for warmup period
    
    All methods return PITDataFrame, enabling .to_pit_series() for daily PIT conversion.
    
    The buffering pattern: internally buffer the start_date by 15 years to ensure
    sufficient history for rolling calculations, then filter results back to the
    user's requested range at the end.
    """
    
    # Buffer window for history calculations (growth lookbacks, rolling windows, etc.)
    _HISTORY_BUFFER_YEARS = 15

    def __init__(self, provider: BaseProvider | None = None):
        self.provider = provider

    def _provider_or_raise(self, provider: BaseProvider | None = None) -> BaseProvider:
        p = provider or self.provider
        if p is None:
            raise ValueError("No provider supplied. Pass provider argument or initialize SeriesEngineV2(provider=...).")
        return p

    def _buffered_start(self, start_date: str) -> str:
        """
        Buffer the start_date backward to ensure sufficient history for calculations.
        """
        start_dt = pd.to_datetime(start_date).normalize()
        buffered = (start_dt - pd.DateOffset(years=self._HISTORY_BUFFER_YEARS))
        return buffered.strftime("%Y-%m-%d")

    def get_release_events(
        self,
        series_id: str,
        start_date: str,
        as_of_date: str | None = None,
        first_release_only: bool = True,
        labels: dict | None = None,
        provider: BaseProvider | None = None,
    ) -> PITDataFrame:
        """
        Get release events (when data was released) for a series.
        
        This is the core backbone method for V2. All other methods in this class
        delegate to this method rather than fetching raw vintages independently.
        
        Parameters:
            series_id: The data series identifier
            start_date: Start date for filtering events
            as_of_date: Optional as-of date to freeze the vintage universe
            first_release_only: If True, only return first releases (not revisions)
            labels: Optional label overrides
            provider: Data provider instance
            
        Returns:
            PITDataFrame with columns: series_id, release_date, reference_period, actual_value, revision_number
        """
        p = self._provider_or_raise(provider)
        labels = labels or {}

        df = p.fetch_vintages(series_id, start_date).sort_values(["date", "realtime_start"])

        # Standardize types
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["realtime_start"] = pd.to_datetime(df["realtime_start"]).dt.normalize()
        df["realtime_end"] = pd.to_datetime(df["realtime_end"]).dt.normalize()
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

        # Point-in-time filtering: as_of_date determines which vintages were current
        if as_of_date:
            as_of_dt = pd.to_datetime(as_of_date).normalize()
            df = df[
                (pd.to_datetime(df["realtime_start"]) < as_of_dt)
                & (pd.to_datetime(df["realtime_end"]) >= as_of_dt)
            ].copy()

        # Getting revision numbers
        df["revision_number"] = df.groupby("date").cumcount() + 1
        start_dt = pd.to_datetime(start_date).normalize()
        df_event = df[df["realtime_start"] >= start_dt].copy()

        # Filtering for only first release
        if first_release_only:
            df_event = df_event[df_event["revision_number"] == 1]

        # Renaming columns
        df_event = df_event.rename(
            columns={
                "realtime_start": "release_date",
                "date": "reference_period",
                "value": "actual_value"
            }
        )

        # Relabeling columns if provided
        actual_label = labels.get(series_id, series_id)
        df_event["series_id"] = actual_label

        # Format dates as strings
        df_event["release_date"] = df_event["release_date"].dt.strftime("%Y-%m-%d")
        df_event["reference_period"] = pd.to_datetime(df_event["reference_period"]).dt.strftime("%Y-%m-%d")

        return PITDataFrame(
            df_event[["series_id", "release_date", "reference_period", "actual_value", "revision_number"]].reset_index(drop=True),
            pit_date_col="release_date",
        )

    # TODO: can take in multiple series_id
    def get_daily_series(
        self,
        series_id: str,
        start_date: str,
        as_of_date: str | None = None,
        label: str | None = None,
        provider: BaseProvider | None = None,
    ) -> PITDataFrame:
        """
        Build a daily point-in-time series from release events.
        
        V2 change: uses get_release_events() (all revisions) as the data source,
        building each daily observation from the latest known release event.
        
        Parameters:
            series_id: The data series identifier
            start_date: Start date for the daily series
            as_of_date: Optional as-of date to freeze the vintage universe
            label: Optional display label
            provider: Data provider instance
            
        Returns:
            PITDataFrame with columns: series_id, date, reference_period, value
        """
        p = self._provider_or_raise(provider)
        
        # Get all release events (all revisions) with buffered history
        buffered_start = self._buffered_start(start_date)
        df_events = self.get_release_events(
            series_id=series_id,
            start_date=buffered_start,
            as_of_date=as_of_date,
            first_release_only=False,
            provider=p,
        )
        
        if df_events.empty:
            return PITDataFrame(pit_date_col="date")
        
        # Standardise types for merge_asof
        df_events["release_date"] = pd.to_datetime(df_events["release_date"]).dt.normalize()
        df_events["reference_period"] = pd.to_datetime(df_events["reference_period"]).dt.normalize()
        df_events["actual_value"] = pd.to_numeric(df_events["actual_value"], errors="coerce")
        
        # Create the daily timeline
        end_dt = pd.Timestamp.now(tz=timezone.utc).replace(tzinfo=None).normalize()
        start_dt = pd.to_datetime(start_date).normalize()
        
        timeline = pd.DataFrame({
            "date_idx": pd.date_range(start=start_dt, end=end_dt, freq="D")
        })
        
        # For each calendar day, find the latest vintage where release_date <= calendar_date
        # Sorting by release_date for merge_asof
        df_events_sorted = df_events.sort_values("release_date")
        
        daily = pd.merge_asof(
            timeline,
            df_events_sorted,
            left_on="date_idx",
            right_on="release_date",
            direction="backward",
        )
        
        # Format output
        col_name = label if label else series_id
        daily["series_id"] = col_name
        
        daily = daily.rename(columns={
            "date_idx": "date",
            "actual_value": "value"
        })
        
        # Format dates as strings
        daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
        daily["reference_period"] = pd.to_datetime(daily["reference_period"]).dt.strftime("%Y-%m-%d")
        
        daily = daily[["series_id", "date", "reference_period", "value"]].reset_index(drop=True)
        
        return PITDataFrame(daily, pit_date_col="date")

    def get_growth(
        self,
        series_id: str,
        start_date: str,
        as_of_date: str | None = None,
        method: str = "pct_change",
        annualise: bool = False,
        first_release_only: bool = True,
        provider: BaseProvider | None = None,
    ) -> PITDataFrame:
        """
        Calculate vintage-consistent growth rates using release events.
        
        V2 change: single get_release_events() call with buffered start_date,
        then split into current events and full history for prior-period lookups.
        This avoids a second API call.
        
        Parameters:
            series_id: The data series identifier
            start_date: Start date for analysis
            as_of_date: Optional as-of date to freeze the vintage universe
            method: 'pct_change' or 'diff'
            annualise: Whether to annualize the growth rate
            first_release_only: Use only first release data
            provider: Data provider instance
            
        Returns:
            PITDataFrame with growth calculations
        """
        p = self._provider_or_raise(provider)
        requested_start = pd.to_datetime(start_date).normalize()
        
        # Single call: fetch all revisions with buffered start for prior-period lookups
        buffered_start = self._buffered_start(start_date)
        df_all = self.get_release_events(
            series_id=series_id,
            start_date=buffered_start,
            as_of_date=as_of_date,
            first_release_only=False,  # We need all revisions for point-in-time lookups
            provider=p,
        )
        
        if df_all.empty:
            return PITDataFrame(pit_date_col="release_date")
        
        # Standardise types
        df_all["release_date"] = pd.to_datetime(df_all["release_date"]).dt.normalize()
        df_all["reference_period"] = pd.to_datetime(df_all["reference_period"]).dt.normalize()
        df_all["actual_value"] = pd.to_numeric(df_all["actual_value"], errors="coerce")
        
        # Split: current events (user's requested range, filtered by first_release_only)
        if first_release_only:
            df_events = df_all[
                (df_all["release_date"] >= requested_start)
                & (df_all["revision_number"] == 1)
            ].copy()
        else:
            df_events = df_all[df_all["release_date"] >= requested_start].copy()
        
        # The full history for prior-period lookups is the entire buffered dataset
        df_full_history = df_all
        
        if df_events.empty:
            return PITDataFrame(pit_date_col="release_date")
        
        # Get frequency metadata
        meta = p.fetch_metadata(series_id)
        offset = pd.DateOffset(years=1) if method == "yoy" else meta["offset"]
        
        rows = []
        for _, event in df_events.iterrows():
            rel_date = event["release_date"]
            curr_ref = event["reference_period"]
            prior_ref = curr_ref - offset
            
            # Find the prior value as of this release date using the full history
            # The prior value must have been known by this release date.
            # When as_of_date is provided, get_release_events already filtered on
            # realtime_end, so we only need to check release_date <= rel_date.
            mask = (
                (df_full_history["reference_period"] == prior_ref)
                & (df_full_history["release_date"] <= rel_date)
            )
            
            prior_candidates = df_full_history[mask]
            if prior_candidates.empty:
                continue
            
            # Take the latest known value for the prior period as of this release date
            prior_row = prior_candidates.sort_values("release_date").iloc[-1]
            prior_val = prior_row["actual_value"]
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
        
        return PITDataFrame(result, pit_date_col="release_date")

    def get_revisions(
        self,
        series_id: str,
        start_date: str,
        as_of_date: str | None = None,
        provider: BaseProvider | None = None,
    ) -> PITDataFrame:
        """
        Calculate revision statistics from release events.
        
        V2 change: uses get_release_events() (all revisions) as the data source
        instead of fetching raw vintages directly. Uses a buffered start_date
        so all revisions for each reference period are captured, then filters
        the result to only include periods whose first release is on or after
        the user's requested start_date.
        
        Parameters:
            series_id: The data series identifier
            start_date: Start date for analysis
            as_of_date: Optional as-of date to freeze the vintage universe.
                Unlike get_release_events(), here as_of_date only filters
                realtime_start < as_of_date (vintages that existed as of that date),
                without the realtime_end >= as_of_date constraint.
            provider: Data provider instance
            
        Returns:
            PITDataFrame with revision statistics per reference period
        """
        p = self._provider_or_raise(provider)
        requested_start = pd.to_datetime(start_date).normalize()
        
        # Get all release events (all revisions) with buffered start so we
        # capture ALL revisions for each reference period, including those
        # released before the user's requested start_date.
        buffered_start = self._buffered_start(start_date)
        df_events = self.get_release_events(
            series_id=series_id,
            start_date=buffered_start,
            first_release_only=False,
            provider=p,
        )
        
        # As-of filtering: only realtime_start < as_of_date, not realtime_end >= as_of_date,
        # because we want all historical vintages that existed as of that date,
        # not just those still current (which is what get_release_events does).
        if as_of_date:
            as_of_dt = pd.to_datetime(as_of_date).normalize()
            df_events = df_events[pd.to_datetime(df_events["release_date"]) < as_of_dt].copy()
        
        if df_events.empty:
            return PITDataFrame(pit_date_col="first_release_date")
        
        # Standardise types
        df_events["release_date"] = pd.to_datetime(df_events["release_date"]).dt.normalize()
        df_events["reference_period"] = pd.to_datetime(df_events["reference_period"]).dt.normalize()
        df_events["actual_value"] = pd.to_numeric(df_events["actual_value"], errors="coerce")
        
        # Calculate stats per reference period
        stats = []
        for ref_date, group in df_events.groupby("reference_period"):
            group = group.sort_values("release_date")
            values = group["actual_value"]
            
            first_val = values.iloc[0]
            latest_val = values.iloc[-1]
            
            first_date = group["release_date"].iloc[0]
            latest_date = group["release_date"].iloc[-1]
            
            # Raw change
            magnitude = latest_val - first_val
            
            # Relative change
            magnitude_pct = (latest_val / first_val - 1) if first_val != 0 else 0
            
            # Peak-to-Trough Volatility
            revision_range = values.max() - values.min()
            
            # Std dev of revisions
            std_dev = values.std() if len(values) > 1 else 0
            
            stats.append({
                "series_id": series_id,
                "reference_period": ref_date,
                "first_release_date": first_date,
                "last_revision_date": latest_date,
                "revision_count": len(values),
                "first_value": first_val,
                "latest_value": latest_val,
                "revision_magnitude": magnitude,
                "revision_pct": magnitude_pct,
                "revision_direction": 1 if magnitude > 0 else (-1 if magnitude < 0 else 0),
                "revision_volatility": revision_range,
                "std_dev": std_dev,
            })
        
        result = pd.DataFrame(stats)
        
        if result.empty:
            return PITDataFrame(pit_date_col="first_release_date")
        
        # Filter to only reference periods whose first release is >= user's requested start
        result = result[pd.to_datetime(result["first_release_date"]) >= requested_start].copy()
        
        if result.empty:
            return PITDataFrame(pit_date_col="first_release_date")
        
        # Z-score of revision magnitudes
        mags = result["revision_magnitude"]
        mag_mean = mags.mean()
        mag_std = mags.std()
        result["revision_z_score"] = (mags - mag_mean) / mag_std if mag_std != 0 else 0.0
        
        # Format dates
        result["reference_period"] = pd.to_datetime(result["reference_period"]).dt.strftime("%Y-%m-%d")
        result["first_release_date"] = pd.to_datetime(result["first_release_date"]).dt.strftime("%Y-%m-%d")
        result["last_revision_date"] = pd.to_datetime(result["last_revision_date"]).dt.strftime("%Y-%m-%d")

        result = result.reset_index(drop=True)
        
        return PITDataFrame(result, pit_date_col="first_release_date")

    def get_stats(
        self,
        series_id: str,
        start_date: str,
        as_of_date: str | None = None,
        window: int = 12,
        method: str = "growth",
        provider: BaseProvider | None = None,
    ) -> PITDataFrame:
        """
        Calculate rolling statistics based on release events.
        
        V2 change: uses the buffered start_date pattern consistently through
        get_release_events() / get_growth().
        
        Parameters:
            series_id: The data series identifier
            start_date: Start date for analysis
            as_of_date: Optional as-of date to freeze the vintage universe
            window: Rolling window size (in observations)
            method: "growth" or "level"
            provider: Data provider instance
            
        Returns:
            PITDataFrame with rolling statistics
        """
        p = self._provider_or_raise(provider)
        requested_start = pd.to_datetime(start_date).normalize()
        
        # Use buffered start for warmup period
        buffered_start = self._buffered_start(start_date)
        
        # 1. Choose the data source (always first releases for statistics)
        if method == "growth":
            df = self.get_growth(
                series_id, buffered_start, as_of_date=as_of_date,
                first_release_only=True, provider=p
            )
            target_col = "growth"
        else:
            df = self.get_release_events(
                series_id, buffered_start, as_of_date=as_of_date,
                first_release_only=True, provider=p
            )
            target_col = "actual_value"
        
        if df.empty:
            return PITDataFrame(pit_date_col="release_date")
        
        # Ensure numeric
        df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
        
        # 2. Calculate Rolling Metrics
        vals = df[target_col]
        rolling_mean = vals.rolling(window=window, min_periods=min(window, 2)).mean()
        rolling_std = vals.rolling(window=window, min_periods=min(window, 2)).std()
        
        # 3. Add Analytics
        df["rolling_mean"] = rolling_mean
        df["rolling_std"] = rolling_std
        df["z_score"] = (df[target_col] - rolling_mean) / rolling_std
        df["percentile_rank"] = vals.rank(pct=True) * 100
        
        # 4. Filter to user's requested start date
        df["release_date_dt"] = pd.to_datetime(df["release_date"])
        df = df[df["release_date_dt"] >= requested_start].copy()
        
        # 5. Final column order and formatting
        cols = [
            "series_id", "release_date", "reference_period", target_col,
            "rolling_mean", "rolling_std", "z_score", "percentile_rank"
        ]
        
        df["release_date"] = pd.to_datetime(df["release_date"]).dt.strftime("%Y-%m-%d")
        df["reference_period"] = pd.to_datetime(df["reference_period"]).dt.strftime("%Y-%m-%d")
        
        return PITDataFrame(df[cols].reset_index(drop=True), pit_date_col="release_date")


if __name__ == "__main__":
    from providers.fred_provider import FredProvider

    fred_key = "79bd13604bbe0db51d65ce6dfdca87fb"
    provider = FredProvider(fred_key)
    engine = SeriesEngineV2(provider=provider)

    series_id = "A191RL1Q225SBEA"  # Real GDP
    start_date = "2024-01-01"

    print("=" * 60)
    print("V2 Series Engine - All methods return PITDataFrame")
    print("=" * 60)

    # Test .to_pit_series() on each method
    print("\n1. get_release_events() -> .to_pit_series()")
    print("-" * 40)
    df_release = engine.get_release_events(series_id, start_date)
    pit_release = engine.get_release_events(series_id, start_date).to_pit_series()
    print(pit_release.head(10).to_string(index=False))
    print(f"... ({len(pit_release)} rows)")

    print("\n2. get_daily_series() -> .to_pit_series()")
    print("-" * 40)
    df_daily = engine.get_daily_series(series_id, start_date)
    pit_daily = engine.get_daily_series(series_id, start_date).to_pit_series(value_col="value")
    print(pit_daily.head(10).to_string(index=False))
    print(f"... ({len(pit_daily)} rows)")

    print("\n3. get_growth() -> .to_pit_series()")
    print("-" * 40)
    df_growth = engine.get_growth(series_id, start_date)
    pit_growth = engine.get_growth(series_id, start_date).to_pit_series()
    print(pit_growth.head(10).to_string(index=False))
    print(f"... ({len(pit_growth)} rows)")

    print("\n4. get_revisions() -> .to_pit_series() (z_score)")
    print("-" * 40)
    df_revis = engine.get_revisions(series_id, start_date)
    pit_revis = engine.get_revisions(series_id, start_date).to_pit_series(value_col="revision_z_score")
    print(pit_revis.head(10).to_string(index=False))
    print(f"... ({len(pit_revis)} rows)")

    print("\n5. get_stats() -> .to_pit_series() (z_score)")
    print("-" * 40)
    df_stats = engine.get_stats(series_id, start_date).to_pit_series(value_col="z_score")
    pit_stats = engine.get_stats(series_id, start_date).to_pit_series(value_col="z_score")
    print(pit_stats.head(10).to_string(index=False))
    print(f"... ({len(pit_stats)} rows)")