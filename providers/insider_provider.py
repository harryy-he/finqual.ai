from __future__ import annotations

import time
import pandas as pd

from data_sources.edgar.insider.insider import InsiderDataset


class InsiderProvider:
    """
    SEC EDGAR Form 4 insider trading data provider.

    Designed to plug into a TimeSeriesEngine-style pipeline while preserving
    point-in-time (PIT) integrity where applicable (filing/report dates).
    """

    def __init__(self, ticker: str, use_cache: bool = True):
        """
        Initialize the insider provider.

        Parameters
        ----------
        ticker : str
            Stock ticker (e.g., "AAPL").
        use_cache : bool
            Whether to cache filings metadata (default True).
        """
        self.ticker = ticker.upper()
        self.use_cache = use_cache
        self._cache = {}  # Cache for fetched data
        self._last_request_time = 0
        self._min_request_interval = 0.5  # SEC rate limit: 10 requests/sec

        # Initialize client with retry logic
        self.client = self._create_client()

    def _create_client(self) -> InsiderDataset:
        """
        Create InsiderDataset with retry logic for rate limits.
        """
        max_retries = 3
        for attempt in range(max_retries):
            try:
                return InsiderDataset(self.ticker)
            except Exception as e:
                if attempt < max_retries - 1 and "429" in str(e):
                    wait_time = (attempt + 1) * 2
                    print(f"[retry] Rate limited, waiting {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise

    def _rate_limit(self):
        """Apply SEC rate limiting between requests."""
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < self._min_request_interval:
            time.sleep(self._min_request_interval - elapsed)
        self._last_request_time = time.time()

    def fetch_vintages(self, series_id: str, start_date: str) -> pd.DataFrame:
        """
        Retrieve raw insider transaction-level data from a given start date.

        This is the core PIT-safe ingestion method.

        Parameters
        ----------
        series_id : str
            Ignored (kept for interface compatibility). Use ticker from init.
        start_date : str
            ISO date to filter on filingDate >= start_date.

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
        # Check cache first
        cache_key = f"vintages_{start_date}"
        if self.use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        # Apply rate limiting
        self._rate_limit()

        # series_id is ignored - we use the ticker from init
        df = self.client.get_insider_form_period(start_date)
        df["Direction"] = df["AcquisitionDisposal"].map({"A": 1, "D": -1})

        # Cache result
        if self.use_cache:
            self._cache[cache_key] = df

        return df

    def fetch_insider_metadata(self) -> dict:
        """
        Retrieve structural metadata for insider data.

        Returns
        -------
        dict
            Structural metadata including:
            - 'source' (str): Data source name ('SEC')
            - 'timezone' (str): Default timezone for timestamps
            - 'frequency' (str): Typical event frequency ('daily')
            - 'fields' (list[str]): Available columns in dataset
            - 'cik' (str): Company CIK
            - 'ticker' (str): Company ticker
        """
        df = self.client.df_insiders

        fields = []
        if not df.empty:
            # Try to get a sample form to determine fields
            try:
                sample = self.client.get_insider_form(df["accessionNumber"].iloc[0])
                fields = list(sample.columns)
            except Exception:
                fields = ["Date", "filingDate", "reportDate", "Shares", "TransactionPrice",
                        "Direction", "TransactionCode", "CSuite", "Officer", "Director"]

        return {
            "source": "SEC",
            "timezone": "America/New_York",
            "frequency": "daily",
            "fields": fields,
            "cik": self.client.cik,
            "ticker": self.client.ticker,
        }