import pandas as pd
import requests
import io

class EdgarClient:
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
        Resolves ticker/CIK using primary and secondary SEC mapping files.
        """
        identifier = str(self.identifier).casefold().lstrip('0')

        # 1. Try the standard ticker.txt (Historical/Broad)
        result = self._search_ticker_txt(identifier)

        # 2. Fallback to company_tickers_exchange.json (Active/Detailed)
        if result is None:
            result = self._search_company_exchange_json(identifier)

        if not result:
            raise ValueError(f"No CIK found for {self.identifier} in SEC records.")

        # Always ensure 10-digit padding
        result['cik'] = str(result['cik']).zfill(10)
        return result

    def _search_ticker_txt(self, identifier: str):
        url = "https://www.sec.gov/include/ticker.txt"
        response = requests.get(url, headers=self.headers)

        df = pd.read_csv(io.StringIO(response.text), sep='\t',names=['ticker', 'cik'], dtype=str)

        mask = (df['ticker'].str.casefold() == identifier) | (df['cik'] == identifier)
        match = df[mask]

        return match.iloc[0].to_dict() if not match.empty else None

    def _search_company_exchange_json(self, identifier: str):
        url = "https://www.sec.gov/files/company_tickers_exchange.json"
        response = requests.get(url, headers=self.headers)
        data = response.json()

        # This JSON structure is: {"fields": [...], "data": [[...], [...]]}
        df = pd.DataFrame(data['data'], columns=data['fields'])
        df['cik'] = df['cik'].astype(str)

        mask = (df['ticker'].str.casefold() == identifier) | (df['cik'] == identifier)
        match = df[mask]

        return match.iloc[0].to_dict() if not match.empty else None

    def get_submissions(self, clean: bool = False) -> pd.DataFrame:
        """
        Retrieves the complete submission history for the entity by traversing
        the primary submission file and all archived historical files.
        
        Parameters:
            clean (bool): If True, applies standard date cleaning and returns clean data.
                         If False, returns raw data for specialized processing.
        """
        cik = str(self.identity['cik']).zfill(10)
        base_url = "https://data.sec.gov/submissions/"
        primary_url = f"{base_url}CIK{cik}.json"

        response = requests.get(primary_url, headers=self.headers)
        response.raise_for_status()
        data = response.json()

        # 1. Start with the 'recent' filings in the main file
        all_filings_list = []
        recent_data = data.get('filings', {}).get('recent', {})
        if recent_data:
            all_filings_list.append(pd.DataFrame(recent_data))

        # 2. Check for archived files in the 'files' key
        archived_files = data.get('filings', {}).get('files', [])

        for file_info in archived_files:
            file_name = file_info.get('name')
            if not file_name:
                continue

            archive_url = f"{base_url}{file_name}"

            try:
                archive_res = requests.get(archive_url, headers=self.headers)
                archive_res.raise_for_status()
                archive_data = archive_res.json()

                if archive_data:
                    all_filings_list.append(pd.DataFrame(archive_data))
            except Exception as e:
                print(f"Warning: Could not retrieve archive {file_name}: {e}")

        if not all_filings_list:
            return pd.DataFrame()

        # 3. Combine all chunks
        df = pd.concat(all_filings_list, ignore_index=True)

        # 4. Standard Processing
        date_cols = ['filingDate', 'reportDate', 'acceptanceDateTime']
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')

        # Sort by newest first and drop any duplicates
        df = df.sort_values('filingDate', ascending=False).drop_duplicates(subset=['accessionNumber'])

        # 5. Apply cleaning if requested
        if clean:
            df = self._clean_filings(df)

        return df

    def _clean_filings(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply standard cleaning to submissions DataFrame."""
        if df.empty:
            return df
        
        df = df.copy()
        date_cols = ['filingDate', 'reportDate', 'acceptanceDateTime']
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col]).dt.strftime('%Y-%m-%d')
        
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

    test = EdgarClient("789019")
    identity = test.identity
    submissions = test.get_submissions()
    facts = test.get_facts()