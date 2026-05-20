from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from ratelimit import limits, sleep_and_retry

class FredAPI:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.headers = {"Accept": "application/json", "User-Agent": "python-client/1.0"}

    def get_series(
        self,
        series_id,
        realtime_start=None,
        realtime_end=None,
        observation_start=None,
        observation_end=None,
        units="lin",
        offset=0,
        sort_order="asc",
        file_type="json",
        as_of_date=None,
        return_full_history=False,
    ):
        today = datetime.now(ZoneInfo("America/Chicago")).date().isoformat()
        as_of_date = as_of_date or today
        if as_of_date > today:
            raise ValueError(f"as_of_date is in future, please adjust so as_of_date is before or equal to {today}")

        if realtime_start is None:
            realtime_start = "1776-07-04" if return_full_history else as_of_date
        if realtime_end is None:
            realtime_end = as_of_date
        if observation_start is None:
            observation_start = "1776-07-04"
        if observation_end is None:
            observation_end = as_of_date
        if realtime_start > realtime_end:
            raise ValueError("realtime_start is after realtime_end")
        if observation_start > observation_end:
            raise ValueError("observation_start is after observation_end")

        params = {
            "series_id": series_id,
            "api_key": self.api_key,
            "file_type": file_type,
            "realtime_start": realtime_start,
            "realtime_end": realtime_end,
            "observation_start": observation_start,
            "observation_end": observation_end,
            "units": units,
            "offset": offset,
            "sort_order": sort_order,
        }
        params = {k: v for k, v in params.items() if v is not None}
        response = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params=params,
            headers=self.headers,
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        
        # Handle empty response
        observations = data.get("observations", [])
        if not observations:
            return pd.DataFrame(columns=["date", "realtime_start", "realtime_end", "value"])
        
        return pd.DataFrame(observations)

    @sleep_and_retry
    @limits(calls=2, period=1)
    def get_series_metadata(self, series_id) -> dict:
        params = {"series_id": series_id, "api_key": self.api_key, "file_type": "json"}
        response = requests.get("https://api.stlouisfed.org/fred/series", params=params, headers=self.headers, timeout=10)
        response.raise_for_status()
        return response.json()["seriess"][0]
