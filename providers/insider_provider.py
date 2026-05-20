from __future__ import annotations

from abc import ABC, abstractmethod
import pandas as pd

from data_sources.edgar.insider.insider import InsiderDataset


class InsiderProvider(ABC):
    """
    Abstract base class for insider trading data providers.

    Designed to plug into a TimeSeriesEngine-style pipeline while preserving
    point-in-time (PIT) integrity where applicable (filing/report dates).
    """

    @abstractmethod
    def fetch_vintages(self, series_id: str, start_date: str) -> pd.DataFrame:
        """
        Retrieve raw insider transaction-level data from a given start date.

        This is the core PIT-safe ingestion method.

        Expected output schema (minimum required):

            - 'Date' (datetime64): Transaction execution date (or trade date)
            - 'filingDate' (datetime64): SEC filing date (when information became public)
            - 'reportDate' (datetime64): Reported/period reference date (if available)
            - 'Shares' (float): Number of shares traded
            - 'TransactionPrice' (float): Execution price
            - 'Direction' (int): +1 buy, -1 sell
            - 'TransactionCode' (str): Type of transaction (e.g., P, S, etc.)

        Optional fields:
            - CSuite (bool)
            - Officer (bool)
            - Director (bool)
            - Any additional role flags

        Returns:
            pd.DataFrame: Raw insider transaction dataset (NOT aggregated).
        """
        ...

    @abstractmethod
    def fetch_insider_metadata(self) -> dict:
        """
        Retrieve structural metadata for insider data.

        Returns:
            dict containing:
                - 'source' (str): Data source name (e.g., 'SEC', 'Bloomberg', etc.)
                - 'timezone' (str): Default timezone for timestamps
                - 'frequency' (str): Typical event frequency ('daily', 'intraday', etc.)
                - 'fields' (list[str]): Available columns in dataset
        """
        ...