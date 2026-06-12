from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path for imports
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import pandas as pd

from providers.edgar_provider import EdgarProvider
from seriesengine.series_engine import SeriesEngine


class FundamentalsEngine(SeriesEngine):
    """
    Subclass of SeriesEngine for SEC Edgar fundamentals data.
    
    Adds ticker support and uses EdgarDataset methods for
    get_income, get_balance_sheet, get_cashflow.
    """

    def __init__(self, ticker: str, provider: EdgarProvider | None = None):
        self.ticker = ticker.upper()
        self._provider = provider or EdgarProvider(self.ticker)
        # Access the underlying EdgarDataset client
        self._client = self._provider.client
        super().__init__(provider=self._provider)

    def get_income(
        self,
        period_type: str = "quarterly",
        start_date: str | None = None,
        as_of_date: str | None = None,
    ) -> pd.DataFrame:
        """
        Get income statement data.
        
        Parameters:
            period_type: 'quarterly', 'annual', or list
            start_date: Optional start date to filter periods
            as_of_date: Optional date to freeze vintage
            
        Returns:
            DataFrame with income statement columns
        """
        df = self._client.get_income(period_type, as_of_date)
        
        if start_date is not None and not df.empty:
            start_dt = pd.to_datetime(start_date)
            # Filter columns (periods are columns in transposed data)
            cols = [c for c in df.columns if pd.to_datetime(c) >= start_dt]
            df = df[cols]
        
        return df

    def get_balance_sheet(
        self,
        period_type: str = "instant",
        start_date: str | None = None,
        as_of_date: str | None = None,
    ) -> pd.DataFrame:
        """
        Get balance sheet data.
        
        Parameters:
            period_type: 'instant' for balance sheet (point in time)
            start_date: Optional start date to filter periods
            as_of_date: Optional date to freeze vintage
            
        Returns:
            DataFrame with balance sheet columns
        """
        df = self._client.get_balance(period_type, as_of_date)
        
        if start_date is not None and not df.empty:
            start_dt = pd.to_datetime(start_date)
            cols = [c for c in df.columns if pd.to_datetime(c) >= start_dt]
            df = df[cols]
        
        return df

    def get_cashflow(
        self,
        period_type: str = "quarterly",
        start_date: str | None = None,
        as_of_date: str | None = None,
    ) -> pd.DataFrame:
        """
        Get cash flow data.
        
        Parameters:
            period_type: 'quarterly', 'annual', or list
            start_date: Optional start date to filter periods
            as_of_date: Optional date to freeze vintage
            
        Returns:
            DataFrame with cash flow columns
        """
        df = self._client.get_cashflow(period_type, as_of_date)
        
        if start_date is not None and not df.empty:
            start_dt = pd.to_datetime(start_date)
            cols = [c for c in df.columns if pd.to_datetime(c) >= start_dt]
            df = df[cols]
        
        return df

    def get_statement(
        self,
        metric: str,
        start_date: str,
        as_of_date: str | None = None,
    ) -> pd.DataFrame:
        """
        Get a fundamentals statement for a given metric.
        
        Parameters:
            metric: YF-style metric name (e.g., 'Total Revenue', 'Net Income')
            start_date: Start date for filtering
            as_of_date: Optional as-of date to freeze the vintage
            
        Returns:
            DataFrame with fundamentals data
        """
        return self.get_release_events(metric, start_date, as_of_date=as_of_date)


if __name__ == "__main__":
    engine = FundamentalsEngine(ticker="AMZN")
    start_date = "2024-01-01"

    print("=" * 60)
    print("Fundamentals Engine Tests")
    print("=" * 60)

    print("\n1. get_income() - no filter")
    print("-" * 40)
    df_income = engine.get_income("quarterly")
    print(f"Columns: {df_income.columns[:5].tolist()} ... ({len(df_income.columns)} total)")

    print("\n2. get_income() - with start_date filter")
    print("-" * 40)
    df_income = engine.get_income("quarterly", start_date=start_date)
    print(f"Columns: {df_income.columns.tolist()}")

    print("\n3. get_balance_sheet() - no filter")
    print("-" * 40)
    df_bs = engine.get_balance_sheet("instant")
    print(f"Columns: {df_bs.columns[:5].tolist()} ... ({len(df_bs.columns)} total)")

    print("\n4. get_balance_sheet() - with start_date filter")
    print("-" * 40)
    df_bs = engine.get_balance_sheet("instant", start_date=start_date)
    print(f"Columns: {df_bs.columns.tolist()}")

    print("\n5. get_cashflow() - no filter")
    print("-" * 40)
    df_cf = engine.get_cashflow("quarterly")
    print(f"Columns: {df_cf.columns[:5].tolist()} ... ({len(df_cf.columns)} total)")

    print("\n6. get_cashflow() - with start_date filter")
    print("-" * 40)
    df_cf = engine.get_cashflow("quarterly", start_date=start_date)
    print(f"Columns: {df_cf.columns.tolist()}")