"""
Insider dataset class for SEC Form 4 (insider transactions).

Wraps EdgarClient to provide Form 4 filing metadata and transaction parsing.
"""

from __future__ import annotations

import pandas as pd
from ratelimit import limits, sleep_and_retry

from edgar.client.edgarclient import EdgarClient
from edgar.insider.insider_parser import retrieve_form_4

# Default headers for SEC requests
SEC_HEADERS = {
    "User-Agent": "Your Name (your@email.com)",
    "Accept-Encoding": "gzip, deflate",
    "Accept": "application/json,text/html,*/*",
}


class InsiderDataset:
    """
    Interface for interacting with SEC EDGAR Form 4 (insider transactions).
    """

    def __init__(self, identifier: str):
        """
        Initialize the insider dataset client.

        Parameters
        ----------
        identifier : str
            Stock ticker (e.g., "AAPL") or CIK (e.g., "0000320193").
        """
        self.client = EdgarClient(identifier)
        self.cik = self.client.identity["cik"]
        self.ticker = self.client.identity.get("ticker", identifier)
        self.headers = SEC_HEADERS

        # Cache raw filings for reference_period merging
        self._df_filings = self.client.get_submissions()
        self.df_insiders = self.get_insider_filings()

    def get_insider_filings(self) -> pd.DataFrame:
        """
        Return the metadata DataFrame of Form 4 (insider transaction) filings.

        Returns
        -------
        pandas.DataFrame
            Form 4 filings with computed XML URLs.
        """
        df = self._df_filings[self._df_filings["form"] == "4"].copy()

        if df.empty:
            return pd.DataFrame()

        # Build XML URL - use CIK as-is (already padded), remove dashes from accession
        # primaryDocument may include subfolder (e.g., "xslF345X06/form4.xml")
        df["URL"] = (
            "https://www.sec.gov/Archives/edgar/data/"
            + self.cik
            + "/"
            + df["accessionNumber"].str.replace("-", "", regex=False)
            + "/"
            + df["primaryDocument"].fillna("").astype(str).str.split("/").str[-1]
        )

        return df

    @sleep_and_retry
    @limits(calls=10, period=1)
    def get_insider_form(self, accession_number: str) -> pd.DataFrame:
        """
        Retrieve and normalize a single Form 4 filing by accession number.

        Parameters
        ----------
        df_filings : pandas.DataFrame
            DataFrame from get_insider() with URLs.
        accession_number : str
            The accession number to process.

        Returns
        -------
        pandas.DataFrame
            Parsed Form 4 transactions.
        """
        row = self.df_insiders[self.df_insiders["accessionNumber"] == accession_number]
        if row.empty:
            raise ValueError(f"Accession {accession_number} not found.")

        url = row["URL"].iloc[0]
        filing_date = row["filingDate"].iloc[0]
        report_date = row["reportDate"].iloc[0]

        df_form4 = retrieve_form_4(url, self.headers)
        df_form4["filingDate"] = filing_date
        df_form4["reportDate"] = report_date
        df_form4["accessionNumber"] = accession_number

        return df_form4

    def apply_cleaning(self, df: pd.DataFrame):
        """
        Cleans up an insider form into datetime, numerical shares etc
        """
        df = df.copy()

        # --- Cleaning

        df["Shares"] = pd.to_numeric(df["Shares"], errors="coerce")
        df["TransactionPrice"] = pd.to_numeric(df["TransactionPrice"], errors="coerce")
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df[df["Shares"].notna() & df["Date"].notna()]

        # df["Direction"] = df["AcquisitionDisposal"].map({
        #     "Acquisition": 1,
        #     "Disposal": -1
        # })
        #
        # df["Direction"] = df["Direction"].fillna(0)

        return df

    def get_insider_form_period(self, start_date: str) -> pd.DataFrame:
        """
        Return all insider transactions from Form 4 filings
        where filingDate >= start_date.
        """

        df = self.df_insiders.copy()

        if df.empty:
            return pd.DataFrame()

        # Ensure datetime
        df["filingDate"] = pd.to_datetime(df["filingDate"], errors="coerce")

        start_date = pd.to_datetime(start_date)

        # Filter filings first (IMPORTANT for performance)
        df = df[df["filingDate"] >= start_date]

        if df.empty:
            return pd.DataFrame()

        results = []

        for acc in df["accessionNumber"].unique():
            try:
                df_raw = self.get_insider_form(acc)
                df_clean = self.apply_cleaning(df_raw)
                results.append(df_clean)
            except Exception as e:
                print(f"[skip] {acc}: {type(e).__name__}: {e}")

        return pd.concat(results,ignore_index=True) if results else pd.DataFrame()

    def insider_flow_by_date(self, start_date, role_filter = None, transaction_filter = None) -> pd.DataFrame:
        """
        Compute net insider buying/selling per transaction Date.
        """

        df = self.get_insider_form_period(start_date).copy()

        # --- Filtering

        if transaction_filter is not None:
            if isinstance(transaction_filter, str):
                transaction_filter = [transaction_filter]

            df = df[df["TransactionCode"].isin(transaction_filter)]

        if role_filter is not None:
            df = df[df[role_filter] == True]

        # --- Computing

        df["signed_shares"] = df["Shares"] * df["Direction"]
        df["value"] = df["Shares"] * df["TransactionPrice"]
        df["signed_value"] = df["value"] * df["Direction"]

        df["buy_shares"] = df["Shares"].where(df["Direction"] > 0, 0)
        df["sell_shares"] = df["Shares"].where(df["Direction"] < 0, 0)

        df_agg = df.groupby("Date", as_index=False).agg(
            buys=("buy_shares", "sum"),
            sells=("sell_shares", "sum"),
            net_shares=("signed_shares", "sum"),
            net_value=("signed_value", "sum"),
            n_transactions=("Shares", "count"),
            csuite_activity=("CSuite", "sum"),
            officer_activity=("Officer", "sum"),
            director_activity=("Director", "sum"),
            filingDate=("filingDate", "first"),     # realtimeStart
            reportDate=("reportDate", "first"),     # date
        )

        return df_agg.sort_values("Date")


if __name__ == "__main__":
    # Test with AAPL
    insider = InsiderDataset("AAPL")
    print("CIK:", insider.cik)

    # Get Form 4 filings
    df_filings = insider.get_insider_filings()
    print(f"\nFound {len(df_filings)} Form 4 filings")
    print(df_filings.head())

    # Get latest transactions
    if not df_filings.empty:
        # Use first accession number from get_insider()
        accession = df_filings["accessionNumber"].iloc[0]
        print(f"\nProcessing accession: {accession}")
        df_trans = insider.get_insider_form(accession)
        print(f"Found {len(df_trans)} transactions")
        print(df_trans.head())

    df_concat = insider.get_insider_form_period("2024-12-31")

    transaction_filter = ["Open market purchase", "Open market sale"]
    role_filter = "CSuite"

    df_test = insider.insider_flow_by_date("2024-12-31", role_filter, transaction_filter)