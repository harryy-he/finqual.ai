"""
Institutional dataset class for SEC Form 13F-HR (institutional holdings).

Wraps EdgarClient to provide Form 13F filing metadata and holdings parsing.
"""

from __future__ import annotations

import pandas as pd
import requests
from ratelimit import limits, sleep_and_retry

from data_sources.edgar.client.edgarclient import EdgarClient
from data_sources.edgar.institutional.institutional_parser import (
    retrieve_form_13f,
    retrieve_form_13f_metadata,
)
from data_sources.openfigi.openfigi import OpenFIGIClient


# Output column order
_OUTPUT_COLUMNS = (
    "Ticker",
    "CUSIP",
    "Issuer",
    "TitleOfClass",
    "AssetType",
    "Shares",
    "Value_USD",
    "filingDate",
    "reportDate",
    "accessionNumber",
)


def aggregate_holdings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate holdings by issuer + asset-type and compute portfolio weights.

    Parameters
    ----------
    df : pd.DataFrame
        Holdings DataFrame from retrieve_form_13f.

    Returns
    -------
    pandas.DataFrame
        Aggregated holdings with TotalShares, TotalValue_USD, PortfolioWeight,
        filingDate, reportDate (most recent), sorted by total value descending.
    """
    if df.empty:
        return pd.DataFrame(columns=list(_OUTPUT_COLUMNS) + ["TotalShares", "TotalValue_USD", "PortfolioWeight"])

    # Ensure filingDate/reportDate are datetime for proper aggregation
    df = df.copy()
    if "filingDate" in df.columns:
        df["filingDate"] = pd.to_datetime(df["filingDate"], errors="coerce")
    if "reportDate" in df.columns:
        df["reportDate"] = pd.to_datetime(df["reportDate"], errors="coerce")

    df_agg = (
        df.groupby(["CUSIP", "Issuer", "TitleOfClass", "AssetType"])
        .agg(
            TotalShares=("Shares", "sum"),
            TotalValue_USD=("Value_USD", "sum"),
            filingDate=("filingDate", "max"),
            reportDate=("reportDate", "max"),
        )
        .reset_index()
    )

    # Compute portfolio weight
    total_value = df_agg["TotalValue_USD"].sum()
    df_agg["PortfolioWeight"] = df_agg["TotalValue_USD"] / total_value if total_value > 0 else 0.0

    # Sort by value descending
    df_agg = df_agg.sort_values("TotalValue_USD", ascending=False)

    # Format dates back to string
    df_agg["filingDate"] = df_agg["filingDate"].dt.strftime("%Y-%m-%d")
    df_agg["reportDate"] = df_agg["reportDate"].dt.strftime("%Y-%m-%d")

    return df_agg


# Default headers for SEC requests
SEC_HEADERS = {
    "User-Agent": "Your Name (your@email.com)",
    "Accept-Encoding": "gzip, deflate",
    "Accept": "application/json,text/html,*/*",
}


class InstitutionalDataset:
    """
    Interface for interacting with SEC EDGAR Form 13F-HR (institutional holdings).
    """

    def __init__(self, cik_code: str):
        """
        Initialize the institutional holdings dataset client.

        Parameters
        ----------
        identifier : str
            Stock ticker (e.g., "AAPL") or CIK (e.g., "0000320193").
        """
        self.client = EdgarClient("AAPL")
        self.client.identity['cik'] = int(cik_code)
        self.cik = str(int(cik_code)).zfill(10)
        self.headers = SEC_HEADERS

        # OpenFIGI client for CUSIP → ticker mapping
        self._openfigi = OpenFIGIClient()

        # Cache raw filings for reference_period merging
        self._df_filings = self.client.get_submissions()
        self.df_13f_filings = self.get_13f_filings()

    def get_13f_filings(self) -> pd.DataFrame:
        """
        Return the metadata DataFrame of Form 13F-HR (institutional holdings) filings.

        Returns
        -------
        pandas.DataFrame
            Form 13F filings with computed XML URLs.
        """
        # Form 13F can be filed as: 13-F, 13F-HR, 13F, 13F-HR/A
        df = self._df_filings[
            self._df_filings["form"].isin(["13-F", "13F-HR", "13F", "13F-HR/A"])
        ].copy()

        if df.empty:
            return pd.DataFrame()

        # Build XML URL - use CIK as-is (already padded), remove dashes from accession
        # Form 13F XML is in a subfolder, we need to find the infoTable XML
        df["URL"] = (
            "https://www.sec.gov/Archives/edgar/data/"
            + self.cik
            + "/"
            + df["accessionNumber"].str.replace("-", "", regex=False)
        )

        return df

    @sleep_and_retry
    @limits(calls=10, period=1)
    def get_13f_form(self, accession_number: str) -> pd.DataFrame:
        """
        Retrieve and normalize a single Form 13F filing by accession number.

        Parameters
        ----------
        accession_number : str
            The accession number to process.

        Returns
        -------
        pandas.DataFrame
            Parsed Form 13F holdings.
        """
        row = self.df_13f_filings[self.df_13f_filings["accessionNumber"] == accession_number]
        if row.empty:
            raise ValueError(f"Accession {accession_number} not found.")

        base_url = row["URL"].iloc[0]
        filing_date = row["filingDate"].iloc[0]
        report_date = row["reportDate"].iloc[0]

        # First, fetch the index.json to find the infoTable XML
        index_url = base_url + "/index.json"
        response = requests.get(index_url, headers=self.headers, timeout=30)
        response.raise_for_status()

        files = response.json()["directory"]["item"]

        # Pick the holdings XML (anything except primary_doc.xml)
        xml_files = [
            f["name"]
            for f in files
            if f["name"].lower().endswith(".xml") and f["name"].lower() != "primary_doc.xml"
        ]

        if not xml_files:
            raise ValueError(f"No holdings XML found for accession {accession_number}")

        info_xml_url = base_url + f"/{xml_files[0]}"
        df_13f = retrieve_form_13f(info_xml_url, self.headers)

        # Add filing metadata
        df_13f["filingDate"] = filing_date
        df_13f["reportDate"] = report_date
        df_13f["accessionNumber"] = accession_number

        return df_13f

    @sleep_and_retry
    @limits(calls=10, period=1)
    def get_13f_metadata(self, accession_number: str) -> pd.DataFrame:
        """
        Retrieve and normalize a single Form 13F filing by accession number.

        Parameters
        ----------
        accession_number : str
            The accession number to process.

        Returns
        -------
        pandas.DataFrame
            Parsed Form 13F holdings.
        """
        row = self.df_13f_filings[self.df_13f_filings["accessionNumber"] == accession_number]
        if row.empty:
            raise ValueError(f"Accession {accession_number} not found.")

        base_url = row["URL"].iloc[0]

        # First, fetch the index.json to find the infoTable XML
        index_url = base_url + "/index.json"
        response = requests.get(index_url, headers=self.headers, timeout=30)
        response.raise_for_status()

        files = response.json()["directory"]["item"]

        # Pick the holdings XML (anything except primary_doc.xml)
        xml_files = [
            f["name"]
            for f in files
            if f["name"].lower().endswith(".xml") and f["name"].lower() == "primary_doc.xml"
        ]

        if not xml_files:
            raise ValueError(f"No holdings XML found for accession {accession_number}")

        info_xml_url = base_url + f"/{xml_files[0]}"
        dict_13f = retrieve_form_13f_metadata(info_xml_url, self.headers)

        return dict_13f

    def get_amendment_type(self, accession_number: str):
        """
        Returns None, RESTATEMENT or NEW HOLDINGS
        """
        return self.get_13f_metadata(accession_number)["AmendmentType"]

    def get_holdings_history(self, start_date: str) -> pd.DataFrame:
        """
        Return all holdings from Form 13F filings where filingDate >= start_date.

        Parameters
        ----------
        start_date : str
            Start date in ISO format (YYYY-MM-DD).

        Returns
        -------
        pandas.DataFrame
            Combined holdings from all filings from start_date onwards.
        """
        df = self.df_13f_filings.copy()

        if df.empty:
            return pd.DataFrame()

        # Ensure datetime
        df["filingDate"] = pd.to_datetime(df["filingDate"], errors="coerce")

        start_date = pd.to_datetime(start_date)

        # Filter filings by start_date
        df = df[df["filingDate"] >= start_date]

        if df.empty:
            return pd.DataFrame()

        # Sort by filing date ascending for chronological order
        df = df.sort_values("filingDate", ascending=True)

        results = []

        for acc in df["accessionNumber"].unique():
            try:
                df_raw = self.get_13f_form(acc)
                results.append(df_raw)
            except Exception as e:
                print(f"[skip] {acc}: {type(e).__name__}: {e}")

        df_hist = pd.concat(results, ignore_index=True) if results else pd.DataFrame()

        # --- Amendment aware portfolio snapshots

        snapshots = []

        for report_date, grp_report in df_hist.groupby("reportDate"):

            grp_report = grp_report.copy()
            grp_report["filingDate"] = pd.to_datetime(grp_report["filingDate"])

            filing_dates = (grp_report["filingDate"].drop_duplicates().sort_values())

            for version_num, filing_date in enumerate(filing_dates, start=1):

                # subset up to current filing
                df_version_raw = grp_report[grp_report["filingDate"] <= filing_date].copy()

                # --------------------------------------------
                # detect amendment type for latest filing
                # --------------------------------------------
                latest_acc = grp_report.loc[grp_report["filingDate"] == filing_date, "accessionNumber"].iloc[0]

                amendment_type = self.get_amendment_type(latest_acc)

                # normalize
                if amendment_type is None:
                    amendment_type = "NEW_HOLDINGS"

                # --------------------------------------------
                # apply correct reconstruction logic
                # --------------------------------------------

                if amendment_type == "RESTATEMENT":
                    df_version_raw = grp_report[grp_report["filingDate"] == filing_date].copy()

                elif amendment_type == "NEW_HOLDINGS":
                    df_version_raw = df_version_raw

                else:
                    df_version_raw = df_version_raw

                # aggregate holdings
                df_version = aggregate_holdings(df_version_raw)

                # metadata
                df_version["reportDate"] = report_date
                df_version["filingDate"] = filing_date
                df_version["version"] = version_num
                df_version["amendmentType"] = amendment_type

                snapshots.append(df_version)

        df_hist = pd.concat(snapshots, ignore_index=True).sort_values(by=["reportDate", "version", "TotalValue_USD"], ascending=[False, False, False])

        return df_hist

    def add_ticker(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add ticker column by mapping CUSIPs to tickers via OpenFIGI.

        Parameters
        ----------
        df : pd.DataFrame
            Holdings DataFrame with CUSIP column.

        Returns
        -------
        pd.DataFrame
            DataFrame with Ticker column added as the first column.
        """
        if df.empty:
            return df

        # Get unique CUSIPs
        cusips = df["CUSIP"].dropna().unique().tolist()

        if not cusips:
            return df

        try:
            # Map CUSIPs to tickers via OpenFIGI
            df_figi = self._openfigi.map_cusip_exch(cusips, ["US"])

            if df_figi.empty:
                return df

            # Get first ticker per CUSIP (drop duplicates, keep first)
            cusip_dict = dict(zip(df_figi.input_id, df_figi.ticker))

            # Map to holdings
            df = df.copy()
            df["US_Ticker"] = df["CUSIP"].map(cusip_dict)

            # -------------------------
            # Print missing ticker names
            # -------------------------
            missing = df[df["US_Ticker"].isna()]

            if not missing.empty:
                print("\n[missing US tickers]")

                for _, row in missing.iterrows():
                    print(
                        f"{row.get('NameOfIssuer', row.get('Issuer'))} | "
                        f"CUSIP={row.get('CUSIP')}"
                    )

        except Exception as e:
            print(f"[add_ticker] OpenFIGI mapping failed: {type(e).__name__}: {e}")
            df = df.copy()
            df["US_Ticker"] = None

        # Reorder: Ticker first
        cols = ["US_Ticker"] + [c for c in df.columns if c != "US_Ticker"]
        return df[cols]


if __name__ == "__main__":

    inst = InstitutionalDataset("0001336528")   # Pershing
    #inst = InstitutionalDataset("0000312069")   # Barclays

    # Get Form 13F filings
    df_filings = inst.get_13f_filings()

    # Get latest holdings
    if not df_filings.empty:
        accession = df_filings["accessionNumber"].iloc[0]
        df_holdings = inst.get_13f_form(accession)

    startdate = "2020-12-31"

    df_hold_hist = inst.get_holdings_history(startdate)
    df_hold_hist = inst.add_ticker(df_hold_hist)

    metadata = inst.get_13f_metadata(accession)

