"""
Parsing of SEC Form 13F-HR institutional-holdings XML filings.

Returns a flat pandas DataFrame with one row per holding, decorated with
filing metadata (filingDate, reportDate, accessionNumber).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Mapping, Optional

import pandas as pd
import requests

# 13F information-table namespace
SEC_13F_NS = "http://www.sec.gov/edgar/document/thirteenf/informationtable"

# 13F values are reported in **thousands of USD** historically; we normalise to whole dollars.
# (Note: post-2023 some filers began reporting actual dollars – callers needing strict
# accuracy should verify by sampling against the underlying filing.)
SEC_13F_VALUE_MULTIPLIER = 1000.0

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

# Default headers for SEC requests
SEC_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept-Encoding": "gzip, deflate",
    "Host": "www.sec.gov",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def _get_text(element: Optional[ET.Element], xpath: str, ns: str = None) -> Optional[str]:
    """Safely extract text from an XML element using XPath with namespace."""
    if element is None:
        return None
    try:
        if ns:
            el = element.find(xpath, {"ns": ns})
        else:
            el = element.find(xpath)
        return el.text if el is not None else None
    except Exception:
        return None


def _safe_get_xml(xml_url: str, headers: Mapping[str, str]) -> ET.Element:
    """Download and parse XML from a URL."""
    response = requests.get(xml_url, headers=headers, timeout=30)
    response.raise_for_status()
    return ET.fromstring(response.content)


def retrieve_form_13f(xml_url: str, headers: Mapping[str, str] = None) -> pd.DataFrame:
    """
    Download and parse a single Form 13F-HR XML filing into a pandas DataFrame.

    Parameters
    ----------
    xml_url : str
        URL pointing to the Form 13F infoTable XML document.
    headers : Mapping[str, str]
        HTTP headers. If None, uses default SEC headers.

    Returns
    -------
    pandas.DataFrame
        Rows for every holding in the filing, with columns:
        - Ticker, CUSIP, Issuer, TitleOfClass, AssetType
        - Shares, Value_USD
        - filingDate, reportDate, accessionNumber (to be added by caller)
    """
    if headers is None:
        headers = SEC_HEADERS

    root = _safe_get_xml(xml_url, headers)

    # Get ticker from the header
    ticker = _get_text(root, ".//ns:issuerTradingSymbol", SEC_13F_NS)

    rows: list[dict] = []
    for holding in root.findall(".//ns:infoTable", {"ns": SEC_13F_NS}):
        shares_text = _get_text(holding, ".//ns:shrsOrPrnAmt/ns:sshPrnamt", SEC_13F_NS)
        value_text = _get_text(holding, ".//ns:value", SEC_13F_NS)
        put_call = _get_text(holding, ".//ns:putCall", SEC_13F_NS)

        asset_type = put_call.capitalize() if put_call else "Equity"

        rows.append(
            {
                "Ticker": ticker,
                "CUSIP": _get_text(holding, ".//ns:cusip", SEC_13F_NS),
                "Issuer": _get_text(holding, ".//ns:nameOfIssuer", SEC_13F_NS),
                "TitleOfClass": _get_text(holding, ".//ns:titleOfClass", SEC_13F_NS),
                "AssetType": asset_type,
                "Shares": float(shares_text) if shares_text else 0.0,
                "Value_USD": float(value_text) * SEC_13F_VALUE_MULTIPLIER if value_text else 0.0,
            }
        )

    if not rows:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    df = pd.DataFrame(rows)
    return df[list(_OUTPUT_COLUMNS[:7])]  # Return without filing metadata columns

def retrieve_form_13f_metadata(
    xml_url: str,
    headers: Mapping[str, str] = None,
) -> dict:
    """
    Download and parse Form 13F submission metadata XML.

    Parameters
    ----------
    xml_url : str
        URL pointing to the Form 13F primary XML document
        (typically primary_doc.xml).

    headers : Mapping[str, str], optional
        HTTP headers. If None, uses default SEC headers.

    Returns
    -------
    dict
        Parsed filing metadata including amendment information.
    """

    if headers is None:
        headers = SEC_HEADERS

    root = _safe_get_xml(xml_url, headers)

    ns = {
        "ns": "http://www.sec.gov/edgar/thirteenffiler",
        "com": "http://www.sec.gov/edgar/common",
    }

    def txt(path: str) -> str | None:
        elem = root.find(path, ns)
        return elem.text.strip() if elem is not None and elem.text else None

    # ---------------------------------------------------------
    # Basic filing metadata
    # ---------------------------------------------------------
    metadata = {
        "SubmissionType": txt(".//ns:submissionType"),
        "CIK": txt(".//ns:filer/ns:credentials/ns:cik"),
        "PeriodOfReport": txt(".//ns:periodOfReport"),
        "ReportCalendarOrQuarter": txt(".//ns:reportCalendarOrQuarter"),
    }

    # ---------------------------------------------------------
    # Amendment metadata
    # ---------------------------------------------------------
    is_amendment = txt(".//ns:isAmendment")

    metadata.update(
        {
            "IsAmendment": (
                is_amendment.lower() == "true"
                if is_amendment
                else False
            ),
            "AmendmentNumber": txt(".//ns:amendmentNo"),
            "AmendmentType": txt(
                ".//ns:amendmentInfo/ns:amendmentType"
            ),
        }
    )

    # ---------------------------------------------------------
    # Filing manager
    # ---------------------------------------------------------
    metadata.update(
        {
            "ManagerName": txt(".//ns:filingManager/ns:name"),
            "ReportType": txt(".//ns:reportType"),
            "Form13FFileNumber": txt(".//ns:form13FFileNumber"),
        }
    )

    # ---------------------------------------------------------
    # Summary statistics
    # ---------------------------------------------------------
    table_entries = txt(".//ns:tableEntryTotal")
    table_value = txt(".//ns:tableValueTotal")
    included_mgrs = txt(".//ns:otherIncludedManagersCount")

    metadata.update(
        {
            "TableEntryTotal": (
                int(table_entries)
                if table_entries
                else None
            ),
            "TableValueTotal": (
                float(table_value)
                if table_value
                else None
            ),
            "OtherIncludedManagersCount": (
                int(included_mgrs)
                if included_mgrs
                else None
            ),
            "IsConfidentialOmitted": (
                txt(".//ns:isConfidentialOmitted") == "true"
            ),
        }
    )

    # ---------------------------------------------------------
    # Additional amendment explanation
    # ---------------------------------------------------------
    metadata["AdditionalInformation"] = txt(
        ".//ns:additionalInformation"
    )

    # ---------------------------------------------------------
    # Included managers
    # ---------------------------------------------------------
    other_managers = []

    for mgr in root.findall(".//ns:otherManagers2Info/ns:otherManager2", ns):

        other_managers.append(
            {"SequenceNumber": txt(".//ns:sequenceNumber"),
                "CIK": (mgr.find(".//ns:otherManager/ns:cik", ns).text
                    if mgr.find(".//ns:otherManager/ns:cik", ns)
                    is not None
                    else None
                ),
                "Name": (
                    mgr.find(".//ns:otherManager/ns:name", ns).text
                    if mgr.find(".//ns:otherManager/ns:name", ns)
                    is not None
                    else None
                ),
                "Form13FFileNumber": (
                    mgr.find(".//ns:otherManager/ns:form13FFileNumber", ns).text
                    if mgr.find(".//ns:otherManager/ns:form13FFileNumber", ns)
                    is not None
                    else None
                ),
            }
        )

    metadata["OtherManagers"] = other_managers

    return metadata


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