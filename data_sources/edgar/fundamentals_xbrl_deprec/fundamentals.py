"""
Generic SEC filing parser using EdgarClient.get_submissions.

Provides a unified interface for parsing various SEC form types (13F, 4, 10-K, etc.)
by delegating to specialized parsers.
"""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import pandas as pd
import requests
from ratelimit import limits, sleep_and_retry

from pathlib import Path

from data_sources.edgar.client.edgarclient import EdgarClient

# Import your dynamic XBRL parser from the local directory
from fundamentals_parser import XBRLParser

# Path to GAAP labels mapping (relative to fundamentals_v2)
_GAAP_LABELS_PATH = Path(__file__).parent.parent / "fundamentals" / "data" / "standardised_labels" / "labelled_data" /"gaap_labels.parquet"

# Default headers for SEC requests
SEC_HEADERS = {
    "User-Agent": "Your Name (your@email.com)",
    "Accept-Encoding": "gzip, deflate",
    "Accept": "application/json,text/html,*/*",
}


class FundamentalsV2:
    """
    Generic SEC filing parser using EdgarClient.get_submissions.

    Supports parsing of various form types by delegating to specialized parsers:
    - Form 13F (institutional holdings): retrieve_form_13f
    - Form 4 (insider transactions): retrieve_form_4
    - Form 10-K / 10-Q: get_financial_facts
    """

    def __init__(self, identifier: str):
        """
        Initialize the fundamentals parser.

        Parameters
        ----------
        identifier : str
            Stock ticker (e.g., "AAPL") or CIK (e.g., "0000320193").
        """
        self.client = EdgarClient(identifier)
        self.cik = self.client.identity["cik"]
        self.ticker = self.client.identity.get("ticker", identifier)
        self.headers = SEC_HEADERS

        self.forms = ["10-K", "10-K/A", # Annual
                      "10-Q", "10-Q/A", # Quarter
                      "8-K" # Unaudited
                      "20-F",   # Foreign
                      "40-F",   # Canadian
                      ]

        # Cache submissions
        self._df_submissions = self.client.get_submissions()
        self._df_filings = self.get_filings()   # Filtered by self.forms

    def get_filings(self) -> pd.DataFrame:
        """
        Get filings filtered by form type(s).

        Parameters
        ----------
        form : str or list[str], optional
            Form type(s) to filter (e.g., "4", "13F-HR", ["10-K", "10-Q"]).
            If None, returns all filings.

        Returns
        -------
        pd.DataFrame
            Submissions with computed XML URLs.
        """
        df = self._df_submissions.copy()

        if df.empty:
            return pd.DataFrame()

        df = df[df["form"].isin(self.forms)].copy()

        if df.empty:
            return pd.DataFrame()

        # Build XML URL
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
    @limits(calls=10, period=1)  # Enforce SEC's strict 10 requests per second threshold
    def _fetch_file_content(self, url: str) -> io.BytesIO:
        """Helper to fetch remote XML files safely as in-memory streams."""
        response = requests.get(url, headers=self.headers, timeout=30)
        response.raise_for_status()
        return io.BytesIO(response.content)

    def get_filing_files(self, accession_number: str) -> dict[str, str | None]:
        """
        Retrieve and categorize the specific XBRL XML URLs for a given filing.

        Parameters
        ----------
        accession_number : str
            The accession number to process.

        Returns
        -------
        dict[str, str | None]
            A dictionary mapping roles ('data', 'calculation', etc.)
            to their fully qualified SEC download URLs.
        """
        row = self._df_filings[
            self._df_filings["accessionNumber"] == accession_number]

        if row.empty:
            raise ValueError(f"Accession {accession_number} not found.")

        acc_raw = accession_number.replace("-", "")

        # This is your root directory path
        base_dir_url = f"https://www.sec.gov/Archives/edgar/data/{self.cik}/{acc_raw}/"
        directory_url = base_dir_url + "index.json"

        response = requests.get(directory_url, headers=self.headers,
                                timeout=30)
        response.raise_for_status()

        files_data = response.json()["directory"]["item"]
        xml_files = [f["name"] for f in files_data if
                     f["name"].lower().endswith(".xml")]

        # Initialize the mapped taxonomy dictionary
        mapped_files = {
            "base_url": directory_url,
            "data": None,
            "calculation": None,
            "presentation": None,
            "definition": None,
            "labels": None,
            "other_xml": []
        }

        # Keep track of raw names for the old-format fallback check
        detected_data_file = None

        for file in xml_files:
            file_lower = file.lower()

            if file_lower.endswith("_htm.xml"):
                detected_data_file = file
                mapped_files["data"] = base_dir_url + file
            elif file_lower.endswith("_cal.xml"):
                mapped_files["calculation"] = base_dir_url + file
            elif file_lower.endswith("_pre.xml"):
                mapped_files["presentation"] = base_dir_url + file
            elif file_lower.endswith("_def.xml"):
                mapped_files["definition"] = base_dir_url + file
            elif file_lower.endswith("_lab.xml"):
                mapped_files["labels"] = base_dir_url + file
            else:
                mapped_files["other_xml"].append(base_dir_url + file)

        # Fallback: Older filings use 'primaryDocumentName.xml' instead of '_htm.xml'
        if detected_data_file is None:
            primary_doc = row["primaryDocument"].iloc[0].split("/")[-1]
            expected_old_xml = primary_doc.rsplit(".", 1)[0] + ".xml"
            if expected_old_xml in xml_files:
                mapped_files["data"] = base_dir_url + expected_old_xml

        return mapped_files

    def get_financial_facts(self, accession_number: str) -> pd.DataFrame:
        """
        Fetches relevant XBRL schemas for a given accession number, passes them
        into the XBRLParser class dynamically, and computes a comprehensive facts grid.

        Parameters
        ----------
        accession_number : str
            The target accession sequence identification number.

        Returns
        -------
        pd.DataFrame
            The structured vertical relational dataframe mapped with translated label parameters.
        """
        # 1. Fetch file map links for the targeted filing
        xml_urls = self.get_filing_files(accession_number)

        if not xml_urls.get("data"):
            raise FileNotFoundError(f"Could not isolate a valid primary facts XBRL Instance XML data file for accession {accession_number}")

        # 2. Extract targeted payloads streaming them straight to processing buffers
        print(f"Streaming data engine components for accession: {accession_number}...")
        data_stream = self._fetch_file_content(xml_urls["data"])

        # 3. Instantiate and run your custom XBRLParser engine
        # (Assuming your XBRLParser class accepts file paths OR file-like stream objects safely)
        parser = XBRLParser(data_stream)
        df_facts = parser.parse_financial_facts_df()

        # Extract the filing dates safely
        metadata_row = self._df_filings[self._df_filings["accessionNumber"] == accession_number]
        filing_date = metadata_row["filingDate"].iloc[0]
        report_date = metadata_row["reportDate"].iloc[0]
        form = metadata_row["form"].iloc[0]

        # Add corporate tracking identity hooks directly to the result table
        df_facts.insert(0, "ticker", self.ticker.upper())
        df_facts.insert(1, "accessionNumber", accession_number)
        df_facts.insert(2, "filingDate", filing_date)
        df_facts.insert(3, "reportDate", report_date)
        df_facts.insert(4, "form", form)

        return df_facts

    def get_all_financial_facts(self) -> pd.DataFrame:

        accn_list = set(self._df_filings["accessionNumber"])

        df_agg = []

        for accn in accn_list:

            try:
                df = self.get_financial_facts(accn)
                # Guard against completely empty returns or non-XBRL documents
                if df is not None and not df.empty:
                    df_agg.append(df)

            except Exception as e:
                # Prevents one corrupt or missing filing from crashing a 10-year data pipeline
                print(f"Skipping accession {accn} due to processing error: {e}")
                continue

        return pd.concat(df_agg, ignore_index=True)


    @staticmethod
    def map_concept_to_yf(df: pd.DataFrame) -> pd.DataFrame:
        """
        Map GAAP concepts to highest probability Yahoo Finance labels.

        Can be called in two ways:
        1. With a single concept string: map_concept_to_yf("NetIncomeLoss")
        2. With a DataFrame: map_concept_to_yf(df_all_facts, concept_col="concept")

        Uses gaap_labels.parquet to find the most likely 'yf' label based on
        probability.

        Parameters
        ----------
        df : pd.DataFrame or str
            DataFrame with concepts, or a single concept string.
        concept_col : str
            Column name containing GAAP concepts (default: "concept").
            Ignored if df is a string.

        Returns
        -------
        pd.DataFrame or str or None
            If df is a DataFrame, returns DataFrame with new 'yf' column added.
            If df is a string, returns the mapped label or None.
        """
        df_labels = pd.read_parquet(_GAAP_LABELS_PATH)

        # DataFrame - map all concepts
        df = df.copy()

        # Create mapping dict (code -> highest prob yf)
        yf_map = {}
        for code in df["base_concept"].dropna().unique():
            matches = df_labels[df_labels["code"] == code]
            if matches.empty:
                yf_map[code] = None
            else:
                best = matches.loc[matches["prob"].idxmax()]
                yf_map[code] = best["yf"]

        df["yf"] = df["base_concept"].map(yf_map)

        return df


if __name__ == "__main__":
    # Test with AAPL
    fv2 = FundamentalsV2("AVGO")

    # Target the most recent 10-K filing available
    df_10k = fv2.get_filings()
    if not df_10k.empty:
        accn = df_10k.iloc[0]["accessionNumber"]

        # Run the complete dynamic fact pipeline
        df_all_facts = fv2.get_financial_facts(accn)
        df_all_facts = fv2.map_concept_to_yf(df_all_facts)

        df_segments = df_all_facts[df_all_facts["axis"] == "ProductsAndServicesAxis"]

    df_all = fv2.get_all_financial_facts()