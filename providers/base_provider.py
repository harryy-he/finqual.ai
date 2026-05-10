from __future__ import annotations
from abc import ABC, abstractmethod
import pandas as pd


class BaseProvider(ABC):
    """
    Abstract base class for financial data providers.

    Any implementation (Fred, Edgar, Bloomberg) must satisfy this interface
    to be compatible with the TimeSeriesEngine.
    """

    @abstractmethod
    def fetch_vintages(self, series_id: str, start_date: str) -> pd.DataFrame:
        """
        Retrieve Point-in-Time (PIT) historical observations for a series.

        Parameters:
            series_id (str): Unique identifier for the data series (e.g., 'GDP', 'AAPL:NetIncome').
            start_date (str): ISO date (YYYY-MM-DD) to begin the data fetch.

        Returns:
            pd.DataFrame: A standardized DataFrame containing:
                - 'date' (datetime64): The reference/observation period (e.g., Quarter End).
                - 'realtime_start' (datetime64): When the value first became publicly known.
                - 'realtime_end' (datetime64): When this specific value was superseded or
                  became invalid (default to pd.Timestamp.max if currently live).
                - 'value' (float64): The actual numeric observation.
        """
        ...

    @abstractmethod
    def fetch_metadata(self, series_id: str) -> dict:
        """
        Retrieve structural metadata required for time-series calculations.

        Parameters:
            series_id (str): Unique identifier for the data series.

        Returns:
            dict: Standardized dictionary containing:
                - 'name' (str): Human-readable title of the series.
                - 'units' (str): The scale of the data (e.g., 'Millions of USD').
                - 'offset' (pd.DateOffset): The frequency gap between observations
                  (e.g., pd.DateOffset(months=3) for quarterly).
                - 'periods_per_year' (int): Annualization factor (e.g., 4 for quarterly).
        """
        ...
