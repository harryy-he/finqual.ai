from __future__ import annotations

import pandas as pd

from edgar_provider import EdgarProvider
from fred_provider import FredProvider
from timeseries_engine import TimeSeriesEngine


class DataClient:
    def __init__(self, fred_api_key: str, edgar_user_agent: str):
        self.fred = FredProvider(fred_api_key)
        self.edgar = EdgarProvider(edgar_user_agent)
        self.engine = TimeSeriesEngine()

    def get_macro_signal(self, ticker: str, series_id: str, start_date: str = "2025-01-01") -> pd.DataFrame:
        """
        Uses the engine with injected providers.
        Currently joins macro series with itself placeholder for market series.
        """
        daily_macro = self.engine.get_daily_index(series_id=series_id, start_date=start_date, provider=self.fred)

        # Market provider is not implemented yet in this codebase.
        # Keep contract stable by returning macro frame plus ticker context.
        out = daily_macro.copy()
        out["ticker"] = ticker
        return out


if __name__ == "__main__":
    fred_key = "79bd13604bbe0db51d65ce6dfdca87fb"
    edgar_user_agent = "Your Name (your@email.com)"
    client = DataClient(fred_api_key=fred_key, edgar_user_agent=edgar_user_agent)

    # Same FRED test coverage as old_fred_api.py
    df_gdp_meta = client.fred.get_series_metadata(series_id="A191RL1Q225SBEA")

    df_gdp_surprise = client.engine.get_release_events(
        provider=client.fred,
        series_id="A191RL1Q225SBEA",
        forecast_ids=["STLENI", "GDPNOW"],
        start_date="2025-01-01",
        first_release_only=True,
        labels={"A191RL1Q225SBEA": "GDP", "STLENI": "STLENI", "GDPNOW": "GDPNOW"},
    )

    df_gdp_growth = client.engine.get_growth_metrics(
        provider=client.fred,
        series_id="A191RL1Q225SBEA",
        start_date="2025-01-01",
        first_release_only=True,
        labels={"A191RL1Q225SBEA": "GDP"},
    )

    df_series_long = client.engine.get_bulk_daily_series(
        provider=client.fred,
        series_ids=["A191RL1Q225SBEA", "STLENI"],
        start_date="2025-01-01",
        labels={"A191RL1Q225SBEA": "GDP"},
    )
