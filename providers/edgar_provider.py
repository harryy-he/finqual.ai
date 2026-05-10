from __future__ import annotations
from abc import ABC, abstractmethod

import pandas as pd
import requests

from providers.base_provider import BaseProvider


class EdgarProvider(BaseProvider):
    """
    SEC EDGAR provider implementing the BaseProvider interface.
    
    Provides point-in-time financial data from SEC Company Facts API,
    enabling vintage-consistent analysis of financial statements.
    """

    def __init__(self, user_agent: str | None = None):
        self.user_agent = user_agent or "Your Name (your@email.com)"
        self.headers = {
            "Accept": "application/json, text/plain, */*",
            "User-Agent": self.user_agent,
        }
        self._cik_cache: dict = {}

    def _resolve_ticker_to_cik(self, identifier: str) -> str:
        """
        Resolve stock ticker or CIK to 10-digit padded CIK.
        """
        identifier = str(identifier).casefold().lstrip('0')
        
        # Check cache first
        if identifier in self._cik_cache:
            return self._cik_cache[identifier]
        
        # Try ticker.txt
        url = "https://www.sec.gov/include/ticker.txt"
        response = requests.get(url, headers=self.headers, timeout=10)
        response.raise_for_status()
        
        import io
        df = pd.read_csv(
            io.StringIO(response.text), 
            sep='\t', 
            names=['ticker', 'cik'], 
            dtype=str
        )
        
        mask = (df['ticker'].str.casefold() == identifier) | (df['cik'] == identifier)
        match = df[mask]
        
        if match.empty:
            # Try company_tickers_exchange.json as fallback
            url = "https://www.sec.gov/files/company_tickers_exchange.json"
            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            df = pd.DataFrame(data['data'], columns=data['fields'])
            df['cik'] = df['cik'].astype(str)
            
            mask = (df['ticker'].str.casefold() == identifier) | (df['cik'] == identifier)
            match = df[mask]
        
        if match.empty:
            raise ValueError(f"No CIK found for {identifier} in SEC records.")
        
        cik = str(match.iloc[0]['cik']).zfill(10)
        self._cik_cache[identifier] = cik
        return cik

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
        # Parse series_id: format is TICKER:CONCEPT:UNIT
        parts = series_id.split(':')
        if len(parts) < 3:
            raise ValueError(
                "series_id must be in format 'TICKER:CONCEPT:UNIT' "
                "(e.g., 'AAPL:NetIncomeLoss:USD')"
            )
        
        ticker, concept, unit = parts[0], parts[1], parts[2]
        
        # Resolve CIK
        cik = self._resolve_ticker_to_cik(ticker)
        
        # Fetch company facts
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        response = requests.get(url, headers=self.headers, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # Find the concept and unit
        facts = data.get('facts', {})
        
        # Try different taxonomies
        for taxonomy in ['us-gaap', 'dei', 'ifrs']:
            if taxonomy not in facts:
                continue
            if concept not in facts[taxonomy]:
                continue
            
            concept_data = facts[taxonomy][concept]
            units = concept_data.get('units', {})
            
            if unit not in units:
                # Try to find any matching unit
                if not units:
                    continue
                unit = list(units.keys())[0]
            
            datapoints = units.get(unit, [])
            break
        else:
            raise ValueError(f"Concept '{concept}' with unit '{unit}' not found for {ticker}")
        
        # Convert to DataFrame
        df = pd.DataFrame(datapoints)
        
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
        """
        parts = series_id.split(':')
        if len(parts) < 3:
            raise ValueError("series_id must be in format 'TICKER:CONCEPT:UNIT'")
        
        ticker, concept, unit = parts[0], parts[1], parts[2]
        cik = self._resolve_ticker_to_cik(ticker)
        
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        response = requests.get(url, headers=self.headers, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # Find the concept
        facts = data.get('facts', {})
        label = concept
        description = ""
        
        for taxonomy in ['us-gaap', 'dei', 'ifrs']:
            if taxonomy in facts and concept in facts[taxonomy]:
                concept_data = facts[taxonomy][concept]
                label = concept_data.get('label', concept)
                description = concept_data.get('description', '')
                break
        
        # Estimate frequency from data
        df = self.fetch_vintages(series_id, "1900-01-01")
        
        if df.empty:
            offset = pd.DateOffset(months=3)  # Default to quarterly
            periods_per_year = 4
        else:
            # Calculate average days between observations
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
            'taxonomy': 'us-gaap'  # Simplified
        }