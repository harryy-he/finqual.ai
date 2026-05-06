import pandas as pd
import requests
import io

class SecApi:
    """
    Interface for interacting with SEC EDGAR endpoints and standardized financial data.

    This class wraps SEC Company Facts, Submissions, and mapping utilities.
    It automatically extracts:
    - CIK metadata (CIK, ticker, name, exchange)
    - CompanyFacts financials
    - Taxonomy type (US-GAAP or IFRS)
    - Currency
    - DEI values
    - Sector
    - Latest 10-K year

    """
    def __init__(self, identifier: str):
        """
        Initialize SEC client and retrieve all company-level metadata and facts.

        Parameters
        ----------
        identifier : str or int
            Stock ticker (e.g., "AAPL") or raw CIK (e.g., "0000320193").
        """
        self.headers = {
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Origin": "https://www.nasdaq.com",
            "Referer": "https://www.nasdaq.com",
            "User-Agent": "Your Name (your@email.com)",
            'Accept-Encoding': 'gzip, deflate',
        }
        self.identifier = identifier
        self.identity = self._resolve_company_identity()

    def _resolve_company_identity(self) -> dict:
        """
        Resolves ticker/CIK using the master ticker file which includes
        historical and inactive entries.
        """
        # This file is tab-delimited and contains historical mappings
        url = "https://www.sec.gov/include/ticker.txt"

        response = requests.get(url, headers=self.headers)
        response.raise_for_status()

        # The file has no header, it's just: ticker <tab> cik
        df = pd.read_csv(
            io.StringIO(response.text),
            sep='\t',
            names=['ticker', 'cik'],
            dtype={'ticker': str, 'cik': str}
        )

        # Search logic
        mask = (df['ticker'].str.casefold() == str(self.identifier).casefold()) | \
               (df['cik'] == str(self.identifier).lstrip('0'))

        result = df[mask]

        if result.empty:
            raise ValueError(f"No CIK found for {self.identifier} in historical records.")

        # Format output
        match = result.iloc[0].to_dict()
        match['cik'] = match['cik'].zfill(10)

        # Note: ticker.txt ONLY contains ticker and CIK.
        # Names and Exchanges are usually only in the 'active' files.
        return match

    def get_submissions(self) -> pd.DataFrame:
        """
        Retrieves the full submission history for the entity and
        returns it as a flattened pandas DataFrame.
        """
        cik = self.identity['cik']
        url = f"https://data.sec.gov/submissions/CIK{cik}.json"

        response = requests.get(url, headers=self.headers)
        response.raise_for_status()
        data = response.json()

        # The 'filings' key contains a 'recent' dictionary where values are lists
        # e.g., {"accessionNumber": ["..."], "filingDate": ["..."]}
        recent_filings = data.get('filings', {}).get('recent', {})

        if not recent_filings:
            return pd.DataFrame()

        # Pandas can handle this dictionary-of-lists format directly
        df = pd.DataFrame(recent_filings)

        # Convert date strings to datetime objects for easier analysis
        date_cols = ['filingDate', 'reportDate', 'acceptanceDateTime']
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])

        # Clean up: Sort by newest first
        df = df.sort_values('filingDate', ascending=False)

        return df

    def get_facts(self) -> pd.DataFrame:
        """
        Retrieves all company facts (financial data points) and flattens
        them into a single, analysis-ready pandas DataFrame.
        """
        cik = self.identity['cik']
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

        response = requests.get(url, headers=self.headers)
        response.raise_for_status()
        data = response.json()

        all_facts = []

        # 1. Drill through the taxonomies (e.g., 'us-gaap', 'dei', 'ifrs')
        for taxonomy, concepts in data.get('facts', {}).items():
            # 2. Drill through the concepts (e.g., 'Assets', 'NetIncomeLoss')
            for concept_name, concept_data in concepts.items():
                units = concept_data.get('units', {})

                # 3. Drill through the units (e.g., 'USD', 'shares')
                for unit_name, datapoints in units.items():
                    # datapoints is a list of dicts: [{'val': 100, 'end': '2023-01-01', ...}]
                    df_temp = pd.DataFrame(datapoints)

                    # Add metadata columns so we know what this row represents
                    df_temp['taxonomy'] = taxonomy
                    df_temp['concept'] = concept_name
                    df_temp['unit'] = unit_name
                    df_temp['label'] = concept_data.get('label', '')
                    df_temp['description'] = concept_data.get('description', '')

                    all_facts.append(df_temp)

        if not all_facts:
            return pd.DataFrame()

        # 4. Combine everything into one master DataFrame
        df_full = pd.concat(all_facts, ignore_index=True)

        # 5. Clean up types and sorting
        if 'end' in df_full.columns:
            df_full['end'] = pd.to_datetime(df_full['end'])
        if 'filed' in df_full.columns:
            df_full['filed'] = pd.to_datetime(df_full['filed'])

        date_cols = ['end', 'start', 'filed']
        for col in date_cols:
            if col in df_full.columns:
                df_full[col] = pd.to_datetime(df_full[col]).dt.strftime('%Y-%m-%d')

        df_full["fy"] = pd.to_numeric(df_full["fy"], errors='coerce').astype('Int64')
        df_full["val"] = pd.to_numeric(df_full["val"], errors='coerce').astype(float)

        return df_full

if __name__ == '__main__':

    test = SecApi("789019")
    identity = test.identity
    submissions = test.get_submissions()
    facts = test.get_facts()