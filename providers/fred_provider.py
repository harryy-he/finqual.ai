from __future__ import annotations

import pandas as pd

from data_sources.fred.fred_api import FredAPI
from providers.base_provider import BaseProvider


class FredProvider(BaseProvider):
    def __init__(self, api_key: str):
        self._api = FredAPI(api_key)

    def fetch_vintages(self, series_id: str, start_date: str) -> pd.DataFrame:
        df = self._api.get_series(series_id, observation_start="1776-07-04", return_full_history=True)

        out = df[["date", "realtime_start", "realtime_end", "value"]].copy()
        out["date"] = pd.to_datetime(out["date"]).dt.normalize()
        out["realtime_start"] = pd.to_datetime(out["realtime_start"]).dt.normalize()
        out["realtime_end"] = pd.to_datetime(out["realtime_end"], errors="coerce").dt.normalize()
        out["realtime_end"] = out["realtime_end"].fillna(pd.Timestamp.max.normalize())
        out["value"] = pd.to_numeric(out["value"], errors="coerce")

        return out

    def fetch_metadata(self, series_id: str) -> dict:
        raw_meta = self._api.get_series_metadata(series_id)

        frequency_map = {
            "D": {"offset": pd.DateOffset(days=1), "periods_per_year": 252},
            "W": {"offset": pd.DateOffset(weeks=1), "periods_per_year": 52},
            "BW": {"offset": pd.DateOffset(weeks=2), "periods_per_year": 26},
            "M": {"offset": pd.DateOffset(months=1), "periods_per_year": 12},
            "Q": {"offset": pd.DateOffset(months=3), "periods_per_year": 4},
            "SA": {"offset": pd.DateOffset(months=6), "periods_per_year": 2},
            "A": {"offset": pd.DateOffset(years=1), "periods_per_year": 1},
        }

        freq_code = raw_meta.get("frequency_short")

        if freq_code not in frequency_map:
            raise ValueError(f"Unsupported FRED frequency code: {freq_code}")

        freq_info = frequency_map[freq_code]

        return {
            "series_id": series_id,
            "name": raw_meta.get("title"),
            "units": raw_meta.get("units"),
            "offset": freq_info["offset"],
            "periods_per_year": freq_info["periods_per_year"],
            "raw_metadata": raw_meta
        }