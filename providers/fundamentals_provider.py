from __future__ import annotations

import pandas as pd
import requests

from providers.base_provider import BaseProvider
from data_sources.edgar.fundamentals.edgardataset_v2 import EdgarDataset


class FundamentalsProvider(BaseProvider):
    """
    SEC EDGAR provider implementing the BaseProvider interface.
    
    Provides point-in-time financial data from SEC Company Facts API,
    enabling vintage-consistent analysis of financial statements.
    """

    def __init__(self, identifier: str):

        self.identifier = identifier
        self.client = EdgarDataset(identifier)

    def fetch_vintages(self, series_id: str, start_date: str) -> pd.DataFrame:
        """
        Retrieve Point-in-Time (PIT) historical observations for a series.
        
        Parameters:
            series_id (str): Unique identifier in format 'CIK:concept:unit' or 
                          'TICKER:concept:unit' (e.g., 'AAPL:NetIncomeLoss:USD')
            start_date (str): ISO date (YYYY-MM-DD) to begin the data fetch.

        Returns:
            pd.DataFrame: A standardized DataFrame containing:
                - 'date' (datetime64): The reference/observation period (end date of period)
                - 'realtime_start' (datetime64): When the value first became publicly known (filed date)
                - 'realtime_end' (datetime64): When this specific value was superseded
                - 'value' (float64): The actual numeric observation.
        """

        # Convert to DataFrame
        df = self.client.apply_standardisation("quarterly", series_id)
        
        if df.empty:
            return pd.DataFrame(columns=['date', 'realtime_start', 'realtime_end', 'value'])
        
        # Standardize columns per BaseProvider contract
        df['date'] = pd.to_datetime(df['end']).dt.normalize()
        df['realtime_start'] = pd.to_datetime(df['filed']).dt.normalize()
        
        # realtime_end: use next filing date or max
        if 'accn' in df.columns:
            # This is simplified - proper implementation would look up next revision
            df['realtime_end'] = pd.Timestamp.max.normalize()
        else:
            df['realtime_end'] = pd.Timestamp.max.normalize()
        
        df['value'] = pd.to_numeric(df['val'], errors='coerce')
        
        # Filter by start_date
        start_dt = pd.to_datetime(start_date).normalize()
        df = df[df['date'] >= start_dt]
        
        return df[['date', 'realtime_start', 'realtime_end', 'value']]

    def fetch_metadata(self, series_id: str) -> dict:
        """
        Retrieve structural metadata required for time-series calculations.
        
        For SEC data, we infer frequency from the data itself.
        Supports both 'TICKER:CONCEPT:UNIT' and YF-style metric names.
        """
        # Check if old format or YF-style
        parts = series_id.split(':')
        
        if len(parts) >= 3:
            # Old format: TICKER:CONCEPT:UNIT
            ticker, concept, unit = parts[0], parts[1], parts[2]
            cik = self._resolve_ticker_to_cik(ticker)
            
            url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            facts = data.get('facts', {})
            label = concept
            description = ""
            
            for taxonomy in ['us-gaap', 'dei', 'ifrs']:
                if taxonomy in facts and concept in facts[taxonomy]:
                    concept_data = facts[taxonomy][concept]
                    label = concept_data.get('label', concept)
                    description = concept_data.get('description', '')
                    break
        else:
            # YF-style metric name
            label = series_id
            unit = "USD"
            cik = None
            description = ""
        
        # Estimate frequency from data
        df = self.fetch_vintages(series_id, "1900-01-01")
        
        if df.empty:
            offset = pd.DateOffset(months=3)
            periods_per_year = 4
        else:
            df_sorted = df.sort_values('date')
            dates = df_sorted['date'].drop_duplicates()
            if len(dates) > 1:
                diffs = dates.diff().dropna().dt.days
                avg_days = diffs.mean()
                
                if avg_days <= 32:
                    offset = pd.DateOffset(months=1)
                    periods_per_year = 12
                elif avg_days <= 95:
                    offset = pd.DateOffset(months=3)
                    periods_per_year = 4
                elif avg_days <= 180:
                    offset = pd.DateOffset(months=6)
                    periods_per_year = 2
                else:
                    offset = pd.DateOffset(years=1)
                    periods_per_year = 1
            else:
                offset = pd.DateOffset(months=3)
                periods_per_year = 4
        
        return {
            'name': label,
            'units': unit,
            'offset': offset,
            'periods_per_year': periods_per_year,
            'description': description,
            'cik': cik,
            'taxonomy': 'us-gaap'
        }


if __name__ == '__main__':

    df = FundamentalsProvider("AMZN").fetch_vintages("Total Revenue", "2025-12-31")