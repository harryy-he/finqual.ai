from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseProvider(ABC):
    @abstractmethod
    def fetch_vintages(self, series_id: str, start_date: str) -> pd.DataFrame:
        """
        Must return standardized columns:
        ['date', 'realtime_start', 'realtime_end', 'value']
        """

    @abstractmethod
    def fetch_metadata(self, series_id: str) -> dict:
        """Return source metadata like frequency and units."""
