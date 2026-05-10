from __future__ import annotations
from datetime import datetime, timezone
import sys
from pathlib import Path

# Add project root to path for imports
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import pandas as pd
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
        as_of_date: str | None = None,  # New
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

        if as_of_date:
            as_of_dt = pd.to_datetime(as_of_date).normalize()
            df = df[pd.to_datetime(df["realtime_start"]) < as_of_dt].copy()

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
        as_of_date: str | None = None,
        label: str | None = None,
        provider: BaseProvider | None = None,
    ) -> pd.DataFrame:

        p = self._provider_or_raise(provider)
        df = p.fetch_vintages(series_id, start_date)

        if as_of_date:
            as_of_dt = pd.to_datetime(as_of_date).normalize()
            df = df[pd.to_datetime(df["realtime_start"]) < as_of_dt].copy()

        # 1. Standardize types (Ensure naive datetimes for joining)
        df["realtime_start"] = pd.to_datetime(df["realtime_start"]).dt.normalize()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

        # merge_asof requires the 'right' dataframe to be sorted by the join key
        df = df.sort_values("realtime_start")

        # 2. Create the timeline
        end_dt = pd.Timestamp.now(tz=timezone.utc).replace(tzinfo=None).normalize()
        start_dt = pd.to_datetime(start_date).normalize()

        timeline = pd.DataFrame({
            "date_idx": pd.date_range(start=start_dt, end=end_dt, freq="D")
        })

        # 3. Vectorized Point-in-Time Join
        # This finds the latest vintage where realtime_start <= calendar_date
        daily = pd.merge_asof(
            timeline,
            df,
            left_on="date_idx",
            right_on="realtime_start",
            direction="backward"
        )

        # 4. Formatting to match your specific output requirements
        col_name = label if label else series_id
        daily["series_id"] = col_name

        # Rename columns
        daily = daily.rename(columns={
            "date_idx": "date",
            "date": "reference_period"
        })

        # Formatting dates
        daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
        daily["reference_period"] = pd.to_datetime(daily["reference_period"]).dt.strftime("%Y-%m-%d")

        # Final column selection
        daily = daily[["series_id", "date", "reference_period", "value"]]

        return daily

    def get_growth(
        self,
        series_id: str,
        start_date: str,
        as_of_date: str | None = None,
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
        df_events = self.get_release_events(series_id, start_date, as_of_date, first_release_only, provider=p)
        
        if df_events.empty:
            return pd.DataFrame()

        # Get full history for prior-period lookups
        df_hist = p.fetch_vintages(series_id, "1999-12-31")

        if as_of_date:
            as_of_dt = pd.to_datetime(as_of_date).normalize()
            df_hist = df_hist[pd.to_datetime(df_hist["realtime_start"]) < as_of_dt].copy()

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

    def get_revisions(
        self,
        series_id: str,
        start_date: str,
        as_of_date: str | None = None,
        provider: BaseProvider | None = None,
    ) -> pd.DataFrame:
        """
        Calculate revision statistics (magnitude, direction, std dev).
        
        Parameters:
            series_id: The data series identifier
            start_date: Start date for analysis
            as_of_date: As of date
            provider: Data provider instance
            
        Returns:
            DataFrame with revision statistics per reference period
        """
        p = self._provider_or_raise(provider)
        
        df = p.fetch_vintages(series_id, start_date)

        if as_of_date:
            as_of_dt = pd.to_datetime(as_of_date).normalize()
            # Only keep records that were known BEFORE the as_of_date
            df = df[pd.to_datetime(df["realtime_start"]) < as_of_dt].copy()
        
        # Standardize types
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["realtime_start"] = pd.to_datetime(df["realtime_start"]).dt.normalize()
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        
        # Get revision numbers
        df["revision_number"] = df.groupby("date").cumcount() + 1
        
        # Filter to periods with revisions (more than 1 revision)
        revisions = df.groupby("date").filter(lambda x: len(x) > 0)
        
        if revisions.empty:
            return pd.DataFrame()
        
        # Calculate stats per reference period
        stats = []
        for ref_date, group in revisions.groupby("date"):
            values = group.sort_values("realtime_start")["value"]

            first_val = values.iloc[0]
            latest_val = values.iloc[-1]

            dates = group.sort_values("realtime_start")["realtime_start"]
            first_date = dates.iloc[0]
            latest_date = dates.iloc[-1]

            # Raw change
            magnitude = latest_val - first_val

            # Relative change (often more useful for features)
            magnitude_pct = (latest_val / first_val - 1) if first_val != 0 else 0

            # Peak-to-Trough Volatility (Did the number bounce around?)
            revision_range = values.max() - values.min()
            
            # Std dev of revisions
            std_dev = values.std() if len(values) > 1 else 0

            stats.append({
                "series_id": series_id,
                "reference_period": ref_date,
                "first_release_date": first_date,
                "last_revision_date": latest_date,  # THE POINT-IN-TIME KEY
                "revision_count": len(values),
                "first_value": first_val,
                "latest_value": latest_val,
                "revision_magnitude": magnitude,
                "revision_pct": magnitude_pct,
                "revision_direction": 1 if magnitude > 0 else (-1 if magnitude < 0 else 0),
                "revision_volatility": revision_range,  # Useful for detecting "noisy" data
                "std_dev": std_dev
            })
        
        result = pd.DataFrame(stats)
        
        if not result.empty:
            # Z-score
            mags = result["revision_magnitude"]
            result["revision_z_score"] = (mags - mags.mean()) / mags.std()

            # Formatting date
            result["reference_period"] = pd.to_datetime(result["reference_period"]).dt.strftime("%Y-%m-%d")
            result["first_release_date"] = pd.to_datetime(result["first_release_date"]).dt.strftime("%Y-%m-%d")
            result["last_revision_date"] = pd.to_datetime(result["last_revision_date"]).dt.strftime("%Y-%m-%d")
        
        return result

    def get_stats(
        self,
        series_id: str,
        start_date: str,
        as_of_date: str | None = None,
        window: int = 12,  # Represents observations (e.g., 12 months, 4 quarters)
        method: str = "growth",  # "growth" or "level"
        provider: BaseProvider | None = None,
    ) -> pd.DataFrame:
        """
        Calculate rolling statistics based on release events (sparse data).
        """
        requested_start = pd.to_datetime(start_date).normalize()
        warmup_start = (requested_start - pd.DateOffset(years=15)).strftime("%Y-%m-%d")

        # 1. Choose the data source, Note that this is for FIRST RELEASES
        if method == "growth":
            # Returns [release_date, reference_period, growth, actual_value, ...]
            df = self.get_growth(series_id, warmup_start, provider=provider)
            target_col = "growth"

        else:
            # Returns [release_date, reference_period, actual_value, ...]
            df = self.get_release_events(series_id, warmup_start, as_of_date, provider=provider)
            target_col = "actual_value"

        if df.empty:
            return pd.DataFrame()

        # Ensure we are working with numeric values
        vals = df[target_col]

        # 2. Calculate Rolling Metrics
        # These look back across the last 'N' actual data releases
        rolling_mean = vals.rolling(window=window, min_periods=min(window, 2)).mean()
        rolling_std = vals.rolling(window=window, min_periods=min(window, 2)).std()

        # 3. Add Analytics
        df["rolling_mean"] = rolling_mean
        df["rolling_std"] = rolling_std

        # Z-Score: (Current Value - Mean of last N releases) / Std of last N releases
        df["z_score"] = (df[target_col] - rolling_mean) / rolling_std

        # Percentile Rank (Expanding or Rolling)
        # Expanding gives the rank relative to all history seen so far
        df["percentile_rank"] = vals.rank(pct=True) * 100

        df["release_date_dt"] = pd.to_datetime(df["release_date"])
        df = df[df["release_date_dt"] >= requested_start].copy()

        # 4. Final Column Order
        cols = [
            "series_id", "release_date", "reference_period", target_col,
            "rolling_mean", "rolling_std", "z_score", "percentile_rank"
        ]

        df["release_date"] = pd.to_datetime(df["release_date"]).dt.strftime("%Y-%m-%d")
        df["reference_period"] = pd.to_datetime(df["reference_period"]).dt.strftime("%Y-%m-%d")

        return df[cols]


if __name__ == "__main__":
    from providers.fred_provider import FredProvider

    fred_key = "79bd13604bbe0db51d65ce6dfdca87fb"
    provider = FredProvider(fred_key)
    engine = SeriesEngine(provider=provider)

    series_idd = "A191RL1Q225SBEA"  # Real GDP
    start_dates = "2024-01-01"

    print("=" * 60)
    print("1. get_release_events()")
    print("=" * 60)
    df = engine.get_release_events(series_idd, start_dates, first_release_only=False)

    print("=" * 60)
    print("2. get_daily_series()")
    print("=" * 60)
    df_daily = engine.get_daily_series(series_idd, start_dates)

    print("=" * 60)
    print("3. get_growth()")
    print("=" * 60)
    df_growth = engine.get_growth(series_idd, start_dates, method="pct_change", annualise=False)

    print("=" * 60)
    print("4. get_revision_stats()")
    print("=" * 60)
    df_revis = engine.get_revisions(series_idd, start_dates, "2025-12-31")

    print("=" * 60)
    print("5. get_descriptive_stats()")
    print("=" * 60)
    df_stats = engine.get_stats(series_idd, start_dates, window=12)
