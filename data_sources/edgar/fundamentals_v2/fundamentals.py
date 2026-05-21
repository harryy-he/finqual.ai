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
from .fundamentals_parser import XBRLParser

# Path to GAAP labels mapping (relative to fundamentals_v2)
_GAAP_LABELS_PATH = Path(__file__).parent.parent / "fundamentals" / "data" / "gaap_labels.parquet"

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

        # Cache submissions
        self._df_submissions = self.client.get_submissions()
        self._df_filings = self.get_filings()

    def get_filings(self, form: str | list[str] | None = None) -> pd.DataFrame:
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

        if form is not None:
            if isinstance(form, str):
                form = [form]
            df = df[df["form"].isin(form)].copy()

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

    @staticmethod
    def map_concept_to_yf(concept: str) -> str | None:
        """
        Map a GAAP concept to the highest probability Yahoo Finance label.

        Uses gaap_labels.parquet to find the most likely 'yf' label based on
        probability.

        Parameters
        ----------
        concept : str
            The GAAP concept (e.g., 'NetIncomeLoss', 'Revenue').

        Returns
        -------
        str or None
            The highest probability Yahoo Finance label, or None if not found.
        """
        df_labels = pd.read_parquet(_GAAP_LABELS_PATH)

        # Filter by concept and get highest probability
        matches = df_labels[df_labels["code"] == concept]

        if matches.empty:
            return None

        # Return the yf label with highest probability
        best = matches.loc[matches["prob"].idxmax()]
        return best["yf"]


if __name__ == "__main__":
    # Test with AAPL
    fv2 = FundamentalsV2("NVO")

    # Target the most recent 10-K filing available
    df_10k = fv2.get_filings(["10-K", "20-F"])
    if not df_10k.empty:
        accn = df_10k.iloc[0]["accessionNumber"]

        # Run the complete dynamic fact pipeline
        df_all_facts = fv2.get_financial_facts(accn)

        df_segments = df_all_facts[df_all_facts["axis"] == "ProductsAndServicesAxis"]