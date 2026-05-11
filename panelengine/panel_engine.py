from __future__ import annotations
from datetime import datetime, timezone
from abc import ABC, abstractmethod

import pandas as pd
from typing import Dict

from providers.fred_provider import FredProvider
from providers.edgar_provider import EdgarProvider
from seriesengine.series_engine_v2 import SeriesEngineV2 as SeriesEngine
from providers.base_provider import BaseProvider


class PanelEngineBase(ABC):
    """
    Engine for multi-series panel operations.

    Responsible for:
    - get_panel()              # aligned daily panel
    - get_correlations()       # cross-series correlations
    - get_panel_stats()        # panel-level descriptives
    """

    @abstractmethod
    def get_panel(
        self,
        series_ids: list[str],
        start_date: str,
        labels: dict | None = None,
    ) -> pd.DataFrame:
        """
        Create an aligned daily panel from multiple series.

        Parameters:
            series_ids: List of series identifiers
            start_date: Start date for the panel
            labels: Optional label overrides

        Returns:
            DataFrame with aligned daily values across series
        """
        pass

    @abstractmethod
    def get_correlations(
        self,
        panel: pd.DataFrame,
        method: str = "pearson",
    ) -> pd.DataFrame:
        """
        Calculate cross-series correlations.

        Parameters:
            panel: DataFrame with panel data
            method: Correlation method ('pearson', 'spearman', 'kendall')

        Returns:
            Correlation matrix
        """
        pass

    @abstractmethod
    def get_panel_stats(
        self,
        panel: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Calculate panel-level descriptive statistics.

        Parameters:
            panel: DataFrame with panel data

        Returns:
            DataFrame with panel statistics
        """
        pass


class PanelEngine(PanelEngineBase):
    def __init__(self, fred_api_key: str | None = None):
        # Initialize the Engine
        self.engine = SeriesEngine()

        # Initialize providers dict (empty, user adds what they need)
        self._providers: Dict[str, BaseProvider] = {}
        
        # Register default providers only if credentials provided
        if fred_api_key:
            self._providers["fred"] = FredProvider(fred_api_key)
        
        # SEC provider doesn't need API key
        self._providers["sec"] = EdgarProvider()

    def register_provider(self, key: str, provider: BaseProvider) -> None:
        """
        Register a provider instance for later use.
        
        Parameters:
            key (str): Unique identifier for the provider (e.g., 'bloomberg', 'yfinance')
            provider (BaseProvider): Provider instance implementing BaseProvider
        """
        self._providers[key.lower()] = provider

    def get_provider(self, key: str) -> BaseProvider:
        """Get a registered provider instance by key."""
        return self.resolve_provider(key)

    def resolve_provider(self, provider_key: str) -> BaseProvider:
        """Map string key to provider instance."""
        provider = self._providers.get(provider_key.lower())
        if not provider:
            raise ValueError(f"Provider '{provider_key}' not recognized. "
                             f"Available: {list(self._providers.keys())}")
        return provider
    
    # Keep private alias for backward compatibility
    _resolve_provider = resolve_provider

    def get_release_history(
        self,
        series_id: str,
        start_date: str,
        provider: str = "fred",
        first_release_only: bool = True,
        labels: dict | None = None,
    ) -> pd.DataFrame:
        """
        Get release events (when data was released) for a series.
        Delegates to SeriesEngine.get_release_events().
        
        Parameters:
            series_id: The data series identifier
            start_date: Start date for filtering events
            provider: Provider key string ('fred', 'sec', etc.)
            first_release_only: If True, only return first releases (not revisions)
            labels: Optional label overrides
            
        Returns:
            DataFrame with columns: series_id, release_date, reference_period, actual_value, revision_number
        """
        p = self._resolve_provider(provider)
        return self.engine.get_release_events(
            series_id=series_id,
            start_date=start_date,
            first_release_only=first_release_only,
            labels=labels,
            provider=p
        )

    def get_growth_metrics(
        self,
        series_id: str,
        start_date: str,
        provider: str = "fred",  # User passes string here
        method: str = "pct_change",
        annualise: bool = False,
        first_release_only: bool = True,
        labels: dict | None = None,
        history_start_date: str = "1999-12-31",
    ) -> pd.DataFrame:
        """
        Calculates vintage-consistent growth rates by resolving the provider
        string and orchestrating the SeriesEngine.
        
        Parameters:
            series_id: The data series identifier
            start_date: Start date for the analysis period
            provider: Provider key string ('fred', 'sec', etc.)
            method: 'pct_change' or 'diff'
            annualise: Whether to annualize the growth rate
            first_release_only: Use only first release data
            labels: Column label overrides
            history_start_date: Start date for historical lookups (default: 1999-12-31).
                               Override only if you need a different range.
        """
        p = self._resolve_provider(provider)
        labels = labels or {}

        # 1. Get the events (The 'Actuals' for the periods)
        # Using the engine logic to handle vintage sorting and standardization
        df_events = self.engine.get_release_events(
            series_id=series_id,
            start_date=start_date,
            first_release_only=first_release_only,
            provider=p
        )

        if df_events.empty:
            return pd.DataFrame()

        # 2. Get full history for prior-period lookups
        # We need the full history to find the value of T-1 as it stood at time
        # Default: 1999-12-31 to ensure we get prior period values
        df_hist = p.fetch_vintages(series_id, history_start_date)

        # Standardize history for the join
        df_hist["date"] = pd.to_datetime(df_hist["date"]).dt.normalize()
        df_hist["realtime_start"] = pd.to_datetime(df_hist["realtime_start"]).dt.normalize()
        df_hist["realtime_end"] = pd.to_datetime(df_hist["realtime_end"]).dt.normalize()

        # 3. Frequency Metadata
        meta = p.fetch_metadata(series_id)
        offset = pd.DateOffset(years=1) if method == "yoy" else meta["offset"]

        rows = []
        for _, event in df_events.iterrows():
            rel_date = pd.to_datetime(event["release_date"])
            curr_ref = pd.to_datetime(event["reference_period"])
            prior_ref = curr_ref - offset

            # The Vintage-Consistent Search:
            # Find the state of the world for the PRIOR period on the date of the CURRENT release
            mask = (df_hist["date"] == prior_ref) & \
                   (df_hist["realtime_start"] <= rel_date) & \
                   (df_hist["realtime_end"] >= rel_date)

            prior_candidates = df_hist[mask]
            if prior_candidates.empty:
                continue

            # Take the latest revision available on that release day
            prior_row = prior_candidates.sort_values("realtime_start").iloc[-1]
            prior_val = prior_row["value"]
            curr_val = event["actual_value"]

            # Compute Growth
            if method == "diff":
                stat = curr_val - prior_val
            else:
                stat = (curr_val / prior_val) - 1
                if annualise:
                    stat = ((1 + stat) ** meta["periods_per_year"]) - 1

            rows.append({
                "series_id": labels.get(series_id, series_id),
                "release_date": rel_date,
                "reference_period": curr_ref,
                "actual_value": curr_val,
                "prior_reference_period": prior_ref,
                "prior_value": prior_val,
                "growth": stat,
                "revision_number": event["revision_number"]
            })

        result = pd.DataFrame(rows)

        # Final formatting
        if not result.empty:
            for col in ["release_date", "reference_period", "prior_reference_period"]:
                result[col] = result[col].dt.strftime("%Y-%m-%d")

        return result

    def to_daily_pit(self, df: pd.DataFrame, start_date: str | None = None) -> pd.DataFrame:
        """
        Expands an event-based DataFrame into a continuous daily timeline.
        Designed to be used directly or via .pipe()
        
        Parameters:
            df: DataFrame with 'release_date' column
            start_date: Optional start date, infers from data if not provided
            
        Returns:
            DataFrame with daily timeline and latest values as of each date
        """
        if df.empty:
            return df

        # 1. Setup Timeline boundaries (both UTC timezone)
        if start_date:
            start_dt = pd.to_datetime(start_date).tz_localize(timezone.utc).normalize()
        else:
            start_dt = pd.to_datetime(df['release_date']).min().tz_localize(timezone.utc).normalize()
        
        end_dt = pd.to_datetime(datetime.now(timezone.utc)).normalize()
        
        timeline = pd.DataFrame({'date': pd.date_range(start=start_dt, end=end_dt, freq='D')})

        # 2. Prepare event data (ensure sorted for merge_asof)
        events = df.copy()
        # Convert release_date column to datetime
        release_col = events['release_date']
        if isinstance(release_col, str):
            release_col = pd.to_datetime(release_col)
        
        # Check if already tz-aware
        if release_col.dt.tz is not None:
            # Already has timezone - convert to UTC
            events['release_date'] = release_col.dt.tz_convert(timezone.utc).dt.normalize()
        else:
            # Naive - localize to UTC
            events['release_date'] = release_col.dt.tz_localize(timezone.utc).dt.normalize()
        
        events = events.sort_values('release_date')

        # 3. Vectorized Point-in-Time Join
        daily_df = pd.merge_asof(
            timeline,
            events,
            left_on='date',
            right_on='release_date',
            direction='backward'
        )

        # Formatting
        daily_df['date'] = daily_df['date'].dt.strftime('%Y-%m-%d')
        if 'release_date' in daily_df.columns:
            daily_df['release_date'] = daily_df['release_date'].dt.strftime('%Y-%m-%d')

        return daily_df

    def get_panel(
        self,
        series_ids: list[str],
        start_date: str,
        labels: dict | None = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("get_panel is not yet implemented.")

    def get_correlations(
        self,
        panel: pd.DataFrame,
        method: str = "pearson",
    ) -> pd.DataFrame:
        raise NotImplementedError("get_correlations is not yet implemented.")

    def get_panel_stats(
        self,
        panel: pd.DataFrame,
    ) -> pd.DataFrame:
        raise NotImplementedError("get_panel_stats is not yet implemented.")


if __name__ == "__main__":
    fred_key = "79bd13604bbe0db51d65ce6dfdca87fb"
    # Initialize the panel engine with necessary credentials
    engine = PanelEngine(fred_api_key=fred_key)

    # 1. Direct Provider Access (for raw metadata)
    df_gdp_meta = engine.resolve_provider("fred").fetch_metadata(series_id="A191RL1Q225SBEA")

    # 2. Testing Release Events (Long Format with Forecasts)
    df_gdp_surprise = engine.get_growth_metrics(
        series_id="A191RL1Q225SBEA",
        provider="fred",
        start_date="2025-01-01",
        first_release_only=True,
        labels={
            "A191RL1Q225SBEA": "GDP",
            "STLENI": "STLENI",
            "GDPNOW": "GDPNOW"
        }
    )

    # 3. Testing Vintage-Consistent Growth Metrics
    df_gdp_growth = engine.get_growth_metrics(
        provider="fred",
        series_id="A191RL1Q225SBEA",
        start_date="2025-01-01",
        method="pct_change",
        annualise=False,
        labels={"A191RL1Q225SBEA": "GDP"}
    )

    df = df_gdp_growth.pipe(engine.to_daily_pit)