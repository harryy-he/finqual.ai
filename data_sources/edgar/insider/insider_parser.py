"""
Parsing of SEC Form 4 (statement of changes in beneficial ownership) XML filings.

Returns a flat pandas DataFrame with one row per non-derivative or
derivative transaction or holding, decorated with role flags for the
reporting owner (officer, director, ten-percent owner, C-suite, etc.).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Mapping, Optional

import pandas as pd
import requests

# ------------------------------------------------------------------ #
# Lookup tables (SEC documentation)
# ------------------------------------------------------------------ #

TRANSACTION_CODES = {
    "P": "P",  # Open market purchase
    "S": "S",  # Open market sale
    "A": "A",  # Grant or award from issuer
    "D": "D",  # Disposition to issuer
    "F": "F",  # Tax/exercise payment with shares
    "I": "I",  # Discretionary trustee transaction
    "M": "M",  # Option/derivative exercise or conversion
    "X": "X",  # Option exercise (exempt/cashless)
    "G": "G",  # Gift
    "L": "L",  # Small acquisition
    "W": "W",  # Inheritance
    "Z": "Z",  # Voting trust transaction
    "J": "J",  # Other adjustment
    "K": "K",  # Equity swap/hedge
    "O": "O",  # Out-of-money derivative exercise
    "U": "U",  # Tender of shares
    "V": "V",  # Voluntary report
    "Y": "Y",  # Other exempt transaction
}

ACQUISITION_CODES = {
    "A": "A",
    "D": "D",
}

OWNERSHIP_MAP = {
    "D": "D",
    "I": "I",
}

# Keywords that escalate an "Officer" reporter to "C-Suite" within extract_roles.
_CSUITE_KEYWORDS = ("ceo", "cfo", "coo", "cto", "cio", "cso", "cao", "chief")

# Final column order returned by retrieve_form_4.
_OUTPUT_COLUMNS = (
    "Ticker",
    "Security",
    "Date",
    "Name",
    "Position",
    "CSuite",
    "Officer",
    "Director",
    "10PercentOwner",
    "Other",
    "TransactionCode",
    "Shares",
    "TransactionPrice",
    "AcquisitionDisposal",
    "SharesOwnedFollowingTransaction",
    "OwnershipType",
    "NatureOfOwnership",
    "TransactionType",
)

# Default headers for SEC requests
SEC_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept-Encoding": "gzip, deflate",
    "Host": "www.sec.gov",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def _get_text(element: Optional[ET.Element], xpath: str) -> Optional[str]:
    """Safely extract text from an XML element using XPath."""
    if element is None:
        return None
    try:
        el = element.find(xpath)
        return el.text if el is not None else None
    except Exception:
        return None


def _safe_get_xml(xml_url: str, headers: Mapping[str, str]) -> ET.Element:
    """Download and parse XML from a URL."""
    response = requests.get(xml_url, headers=headers, timeout=30)
    response.raise_for_status()
    return ET.fromstring(response.content)


def extract_roles(reporting_owner: Optional[ET.Element]) -> dict:
    """
    Extract role flags from a <reportingOwner> element.

    Returns a dictionary with boolean flags for Officer, Director,
    10PercentOwner, Other and a derived CSuite flag based on
    common officer-title keywords (CEO/CFO/COO/...).
    """
    if reporting_owner is None:
        return {
            "CSuite": False,
            "Officer": False,
            "Director": False,
            "10PercentOwner": False,
            "Other": False,
        }

    officer_title = (_get_text(reporting_owner, ".//officerTitle") or "").lower()
    is_officer = _get_text(reporting_owner, ".//isOfficer") == "1"
    is_director = _get_text(reporting_owner, ".//isDirector") == "1"
    is_10pct = _get_text(reporting_owner, ".//isTenPercentOwner") == "1"
    is_other = _get_text(reporting_owner, ".//isOther") == "1"

    is_csuite = is_officer and any(k in officer_title for k in _CSUITE_KEYWORDS)

    return {
        "CSuite": is_csuite,
        "Officer": is_officer,
        "Director": is_director,
        "10PercentOwner": is_10pct,
        "Other": is_other,
    }


def _build_row(
    el: ET.Element,
    root: ET.Element,
    *,
    transaction_type: str,
    is_holding: bool,
) -> dict:
    """
    Construct the canonical Form-4 row from a transaction/holding element.

    A *holding* never has a transaction date, code, share count, price or
    acquisition/disposal flag, so those fields are forced to None.
    """
    if is_holding:
        date = None
        tx_code = None
        shares = None
        price = None
        ack_disp = None
    else:
        date = _get_text(el, ".//transactionDate/value")
        tx_code = _get_text(el, ".//transactionCoding/transactionCode")
        shares = _get_text(el, ".//transactionShares/value")
        price = _get_text(el, ".//transactionPricePerShare/value")
        ack_disp = _get_text(el, ".//transactionAcquiredDisposedCode/value")

    return {
        "Ticker": _get_text(root, ".//issuerTradingSymbol"),
        "Security": _get_text(el, ".//securityTitle/value"),
        "Date": date,
        "Name": _get_text(root, ".//reportingOwnerId/rptOwnerName"),
        "Position": _get_text(root, ".//officerTitle"),
        "TransactionCode": tx_code,
        "Shares": shares,
        "TransactionPrice": price,
        "AcquisitionDisposal": ack_disp,
        "SharesOwnedFollowingTransaction": _get_text(el, ".//sharesOwnedFollowingTransaction/value"),
        "OwnershipType": _get_text(el, ".//directOrIndirectOwnership/value"),
        "NatureOfOwnership": _get_text(el, ".//natureOfOwnership/value"),
        "TransactionType": transaction_type,
    }


def retrieve_form_4(xml_url: str, headers: Mapping[str, str] = None) -> pd.DataFrame:
    """
    Download and parse a single Form 4 XML filing into a pandas DataFrame.

    Parameters
    ----------
    xml_url : str
        URL pointing to the Form 4 .xml document.
    headers : Mapping[str, str]
        HTTP headers. If None, uses default SEC headers.

    Returns
    -------
    pandas.DataFrame
        Rows for every non-derivative / derivative transaction and holding,
        decorated with reporter-role flags.
    """
    if headers is None:
        headers = SEC_HEADERS

    root = _safe_get_xml(xml_url, headers)
    reporting_owner = root.find(".//reportingOwner")
    role_flags = extract_roles(reporting_owner)

    # Mapping of XPath → (transaction_type, is_holding)
    sources = (
        (".//nonDerivativeTransaction", "Non-Derivative Transaction", False),
        (".//derivativeTransaction", "Derivative Transaction", False),
        (".//nonDerivativeHolding", "Non-Derivative Holding", True),
        (".//derivativeHolding", "Derivative Holding", True),
    )

    rows: list[dict] = []
    for xpath, transaction_type, is_holding in sources:
        for el in root.findall(xpath):
            row = _build_row(el, root, transaction_type=transaction_type, is_holding=is_holding)
            # Roles are reporter-level metadata — apply to every row.
            row.update(role_flags)
            rows.append(row)

    if not rows:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    df = pd.DataFrame(rows)

    # Apply mapping replacements
    df["TransactionCode"] = df["TransactionCode"].map(TRANSACTION_CODES).fillna(df["TransactionCode"])
    df["AcquisitionDisposal"] = df["AcquisitionDisposal"].map(ACQUISITION_CODES).fillna(df["AcquisitionDisposal"])
    df["OwnershipType"] = df["OwnershipType"].map(OWNERSHIP_MAP).fillna(df["OwnershipType"])

    return df[list(_OUTPUT_COLUMNS)]
