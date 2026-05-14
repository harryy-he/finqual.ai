from __future__ import annotations

from pathlib import Path

import pandas as pd
from edgar.client.edgarclient import EdgarClient
from edgar.fundamentals.nodes.node_tree import NodeTree
from edgar.fundamentals.nodes.node import Node
import json


class EdgarDataset:
    """
    Pipeline-based interface for SEC EDGAR financial data.

    Processing pipeline (in order):
      1. apply_concept_mapping(df)    - map XBRL concepts to canonical metric names
      2. apply_calculations(df)       - derive missing line items via calculation tree
      3. normalise_periods(df)        - resolve to one row per period per metric per filing
      4. get_standardised_facts(df)   - orchestrates steps 1-3

    Outputs feed into get_line_item_series() for SeriesEngineV2 compatibility.
    """

    _TREE_FILES = {
        "us-gaap": "gaap_trees.json",
        "ifrs-full": "ifrs_trees.json",
    }

    _LABEL_FILES = {
        "us-gaap": "gaap_labels.parquet",
        "ifrs-full": "gaap_labels.parquet",  # fallback for IFRS
    }

    def __init__(self, identifier: str):
        """
        Parameters
        ----------
        identifier : str or int
            Stock ticker (e.g., "AAPL") or raw CIK (e.g., "0000320193").
        """
        self.client = EdgarClient(identifier)
        self.cik = self.client.identity['cik']
        self.ticker = self.client.identity.get('ticker', identifier)

        # Cache raw filings and facts for reference_period merging
        self._df_filings = self.client.get_submissions()
        self._df_facts = self.client.get_facts()

        # Determine taxonomy and load reference data
        self.taxonomy = self._determine_taxonomy()
        self.trees = self._load_trees()
        self.labels = self._load_labels()

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _data_dir() -> Path:
        """Path to fundamentals/data/ relative to this file."""
        return Path(__file__).parent.parent / "fundamentals" / "data"

    @staticmethod
    def _statement_trees(trees: dict[str, list]) -> dict[str, list]:
        """Filter to only statement-type trees (income, balance, cashflow)."""
        return {k: v for k, v in trees.items() if ' - Statement - ' in k}

    def _determine_taxonomy(self) -> str:
        """Detect US-GAAP vs IFRS from the cached facts."""
        df_facts = self.client.get_facts()
        if df_facts.empty:
            return "us-gaap"
        taxonomies = df_facts['taxonomy'].unique()
        for t in ['us-gaap', 'ifrs-full']:
            if t in taxonomies:
                return t
        return "us-gaap"

    def _load_trees(self) -> dict[str, list[Node]]:
        """Load taxonomy trees from fundamentals/data/."""
        file_name = self._TREE_FILES.get(self.taxonomy, "gaap_trees.json")
        path = self._data_dir() / file_name
        trees: dict[str, list[Node]] = {}

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for key, node_list in data.items():
                trees[key] = [Node.from_dict(n) for n in node_list]

        except FileNotFoundError:
            trees = {}

        return trees

    def _load_labels(self) -> pd.DataFrame:
        """Load label mapping parquet into a DataFrame."""
        file_name = self._LABEL_FILES.get(self.taxonomy, "gaap_labels.parquet")
        path = self._data_dir() / file_name
        df = pd.read_parquet(path)
        # Filter for quality: only use labels seen in > 1 filing
        if "count" in df.columns:
            df = df[df["count"] > 1]
        return df[["code", "yf", "prob"]]

    # ------------------------------------------------------------------ #
    #  Pipeline steps
    # ------------------------------------------------------------------ #

    def clean_raw_df(self, df):
        """
        Clean columns, sort values, and reset index

        :param df: Dataframe from raw df_facts
        :return: Clean dataframe
        """
        df = df[['accn', 'filed', 'form', 'taxonomy', 'concept',
                 'start', 'end',
                 'unit', 'val']]

        df = df.sort_values(by=["filed", "end", "start", "concept"],
                            ascending=[False, False, False, True])
        df = df.reset_index(drop=True)

        return df

    def apply_concept_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Map raw XBRL concept codes to canonical metric names.

        Adds columns:
            metric       : canonical name (e.g. "Total Revenue") or NaN if unmapped
            is_mapped    : True if the concept was found in the label map
        """
        df = df.copy()

        df = df.merge(self.labels, left_on=["code"], right_on=["concept"])

        df['is_mapped'] = df['metric'].notna()
        # Fall back to SEC-provided label for unmapped concepts
        df.loc[~df['is_mapped'], 'metric'] = df.loc[~df['is_mapped'], 'label']
        return df


if __name__ == '__main__':
    import warnings

    warnings.filterwarnings('ignore')

    edgar_ds = EdgarDataset("AMZN")
    df_raw = edgar_ds.client.get_facts()

    df_clean = edgar_ds.clean_raw_df(df_raw)
    df_normalised = edgar_ds.apply_concept_mapping(df_raw)
