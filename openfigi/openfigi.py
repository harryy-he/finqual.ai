from __future__ import annotations

import requests
import pandas as pd
from typing import List, Dict, Optional
from ratelimit import limits, sleep_and_retry


class OpenFIGIClient:
    """
    Lightweight client for OpenFIGI mapping API.

    Primary use:
        - CUSIP → FIGI → ticker resolution
        - security identity mapping layer

    Notes:
        - OpenFIGI is NOT fully PIT-accurate
        - best used as a caching + enrichment layer
    """

    BASE_URL = "https://api.openfigi.com/v3/mapping"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key

        self.headers = {
            "Content-Type": "application/json",
        }

        if api_key:
            self.headers["X-OPENFIGI-APIKEY"] = api_key

        # simple in-memory cache: {cusip: DataFrame}
        self._cache: Dict[str, pd.DataFrame] = {}

    # -------------------------
    # Core request layer
    # -------------------------

    @sleep_and_retry
    @limits(calls=25, period=60)  # OpenFIGI rate limits are strict, see https://www.openfigi.com/api/documentation
    def _post(self, payload: List[dict]) -> dict:
        """
        Internal POST request handler.
        """
        response = requests.post(
            self.BASE_URL,
            json=payload,
            headers=self.headers,
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def map_ids(
            self,
            ids: List[str],
            idType: str = "ID_CUSIP"
    ) -> pd.DataFrame:
        """
        Generic OpenFIGI identifier mapper.

        Parameters
        ----------
        ids : list[str]
            List of identifiers (CUSIP, CINS, ISIN, etc.)
        idType : str
            OpenFIGI identifier type:
            - ID_CUSIP
            - ID_CINS
            - ID_ISIN
            - ID_SEDOL
            etc.

        Returns
        -------
        pd.DataFrame
            Normalized mapping table
        """

        # -------------------------
        # cache split (key includes idType!)
        # -------------------------
        cache_key = lambda x: (idType, x)

        uncached = [i for i in ids if cache_key(i) not in self._cache]

        results = []

        # cached results
        for i in ids:
            if cache_key(i) in self._cache:
                results.append(self._cache[cache_key(i)])

        if not uncached:
            return pd.concat(results,
                             ignore_index=True) if results else pd.DataFrame()

        batch_size = 10

        for start in range(0, len(uncached), batch_size):
            batch = uncached[start:start + batch_size]

            payload = [
                {
                    "idType": idType,
                    "idValue": _id
                }
                for _id in batch
            ]

            raw = self._post(payload)

            batch_rows = []

            # IMPORTANT: positional alignment
            for _id, item in zip(batch, raw):

                data_list = item.get("data", [])

                if not data_list:
                    batch_rows.append({
                        "input_id": _id,
                        "idType": idType,
                        "figi": None,
                        "ticker": None,
                        "name": None,
                        "exchCode": None,
                        "securityType": None,
                        "marketSector": None,
                    })
                    continue

                for d in data_list:
                    batch_rows.append({
                        "input_id": _id,
                        "idType": idType,
                        "figi": d.get("figi"),
                        "ticker": d.get("ticker"),
                        "name": d.get("name"),
                        "exchCode": d.get("exchCode"),
                        "securityType": d.get("securityType"),
                        "marketSector": d.get("marketSector"),
                    })

            df_batch = pd.DataFrame(batch_rows)

            # -------------------------
            # cache per (idType, id)
            # -------------------------
            for _id, df_c in df_batch.groupby("input_id"):
                self._cache[cache_key(_id)] = df_c

            results.append(df_batch)

        return pd.concat(results,
                         ignore_index=True) if results else pd.DataFrame()

    # -------------------------
    # Public API
    # -------------------------

    def map_cusip(self, cusips: List[str]) -> pd.DataFrame:
        """
        Resolve CUSIPs using OpenFIGI with fallback to CINS for failed matches.
        """

        # -------------------------
        # STEP 1: try standard CUSIP
        # -------------------------
        df_cusip = self.map_ids(
            ids=cusips,
            idType="ID_CUSIP"
        )

        # identify failures (no match)
        failed = (
            df_cusip.groupby("input_id")["figi"]
            .apply(lambda x: x.isna().all())
        )

        failed_ids = failed[failed].index.tolist()

        # if nothing failed → done
        if not failed_ids:
            return df_cusip

        # -------------------------
        # STEP 2: fallback to CINS
        # -------------------------
        df_cins = self.map_ids(
            ids=failed_ids,
            idType="ID_CINS"
        )

        # -------------------------
        # STEP 3: merge results
        # -------------------------
        df_final = pd.concat(
            [df_cusip, df_cins],
            ignore_index=True
        )

        return df_final

    # -------------------------
    # Response parsing
    # -------------------------

    def map_cusip_exch(self, cusips: List[str], exchanges: List[str]):

        df = self.map_cusip(cusips)
        df = df[df["exchCode"].isin(exchanges)]

        return df


if __name__ == "__main__":
    # NOTE: OpenFIGI works without an API key, but rate limits are tighter

    client = OpenFIGIClient()

    # Example CUSIPs (AAPL, MSFT, BRK.B — may vary in OpenFIGI coverage)
    test_cusips = [
        "037833100",  # AAPL
        "594918104",  # MSFT
        "084670702",  # BRK.B
    ]

    print("\n=== Batch CUSIP → FIGI mapping ===")
    df = client.map_cusip(test_cusips)
    print(df.head(20))

    print("\n=== Cache test (should not re-request API) ===")
    # This should hit cache if previous call succeeded
    df_cached = client.map_cusip([test_cusips[0]])
    print(df_cached)

    print("\n=== Done ===")
