from __future__ import annotations

import pandas as pd

from providers.edgar_provider import EdgarProvider
from seriesengine.series_engine import SeriesEngine


class FundamentalsEngine(SeriesEngine):
    """
    Subclass of SeriesEngine for SEC Edgar fundamentals data.
    
    Adds ticker support and overrides fetch_vintages/fetch_metadata to work with
    the EdgarProvider's series_id format (YF-style metric names).
    """

    def __init__(self, ticker: str, provider: EdgarProvider | None = None):
        self.ticker = ticker.upper()
        self._provider = provider or EdgarProvider(self.ticker)
        super().__init__(provider=self._provider)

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

    def get_income_statement(
        self,
        start_date: str,
        as_of_date: str | None = None,
    ) -> pd.DataFrame:
        """
        Get full income statement with multiple metrics.
        """
        metrics = [
            'Total Revenue', 'Cost Of Revenue', 'Gross Profit',
            'Selling General And Administration', 'Research And Development',
            'Operating Income', 'Interest Expense', 'Net Income',
        ]
        
        results = []
        for metric in metrics:
            df = self.get_release_events(metric, start_date, as_of_date=as_of_date)
            if not df.empty:
                df['metric'] = metric
                results.append(df)
        
        if not results:
            return pd.DataFrame()
        
        return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    engine = FundamentalsEngine(ticker="AMZN")

    metric = "Total Revenue"
    start_date = "2024-01-01"

    print("=" * 60)
    print("Fundamentals Engine Tests")
    print("=" * 60)

    print("\n1. get_statement()")
    print("-" * 40)
    df = engine.get_statement(metric, start_date)
    print(df.head(10).to_string(index=False))
    print(f"... ({len(df)} rows)")

    print("\n2. get_income_statement()")
    print("-" * 40)
    df_income = engine.get_income_statement(start_date)
    print(df_income.head(10).to_string(index=False))
    print(f"... ({len(df_income)} rows)")