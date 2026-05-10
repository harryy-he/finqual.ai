from __future__ import annotations

import pandas as pd
from typing import Dict

from fred_provider import FredProvider
from edgar_provider import EdgarProvider
from timeseries_engine import TimeSeriesEngine
from base_provider import BaseProvider


class DataClient:
    def __init__(self, fred_api_key: str | None = None):
        # Initialize the Engine
        self.engine = TimeSeriesEngine()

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
        return self._resolve_provider(key)

    def _resolve_provider(self, provider_key: str) -> BaseProvider:
        """Internal helper to map string keys to provider instances."""
        provider = self._providers.get(provider_key.lower())
        if not provider:
            raise ValueError(f"Provider '{provider_key}' not recognized. "
                             f"Available: {list(self._providers.keys())}")
        return provider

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
        string and orchestrating the TimeSeriesEngine.
        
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


if __name__ == "__main__":
    fred_key = "79bd13604bbe0db51d65ce6dfdca87fb"
    edgar_user_agent = "Your Name (your@email.com)"
    # Initialize the client with necessary credentials
    client = DataClient(fred_api_key=fred_key)

    # 1. Direct Provider Access (for raw metadata)
    # We still allow direct access to the provider instance for low-level calls
    df_gdp_meta = client._resolve_provider("fred").get_series_metadata(series_id="A191RL1Q225SBEA")
    df_gdp_releases = client._resolve_provider("fred").get_release_events(series_id="A191RL1Q225SBEA")

    # 2. Testing Release Events (Long Format with Forecasts)
    # Note: provider is passed as a string "fred", not the object client.fred
    df_gdp_surprise = client.get_growth_metrics(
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
    # This uses the new statistical logic to calculate YoY/MoM without revision bias
    df_gdp_growth = client.get_growth_metrics(
        provider="fred",
        series_id="A191RL1Q225SBEA",
        start_date="2025-01-01",
        method="pct_change",  # GDP is usually pct_change or annualized
        annualise=True,
        labels={"A191RL1Q225SBEA": "GDP"}
    )

    # 4. Testing Bulk Daily Indexing (Long Format)
    # Returns a stacked dataframe of Point-in-Time values

