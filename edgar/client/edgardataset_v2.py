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

        df = df.merge(self.labels, left_on=["concept"], right_on=["code"])

        # Creating is_mapped column
        df['is_mapped'] = df['yf'].notna()
        # Where yf has no maps, map go to the label
        df.loc[~df['is_mapped'], 'yf'] = df.loc[~df['is_mapped'], 'yf']

        df = df.drop(columns=["code"])

        return df

    def normalise_periods(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Resolve to one row per (metric, period, filing) with period-type flags.

        - Classifies each fact as instant / quarterly / semi_annual / nine_month / annual
        - Merges reference_period from filing metadata
        - Flags is_primary_period: does this fact's end date align with the reportDate?
          Amendment forms (10-K/A, 10-Q/A) are treated the same as their base forms.
        - Derives standalone Q4 from FY - Q3 YTD for duration metrics.

        Parameters
        ----------
        df : pd.DataFrame
            Output of apply_concept_mapping() or apply_calculations().

        Returns
        -------
        pd.DataFrame
            Columns: filed, accn, reference_period, form, fy, fp, period_type,
                     metric, concept, value, unit, taxonomy, is_mapped, is_derived,
                     is_primary_period, is_amendment.
        """
        if df.empty:
            return pd.DataFrame()

        df = df.copy()

        # --- A. Period type classification ---
        df['end'] = pd.to_datetime(df['end'])
        df['start'] = pd.to_datetime(df['start'])
        df['filed'] = pd.to_datetime(df['filed'])
        df['duration_days'] = (df['end'] - df['start']).dt.days.fillna(0)
        df['period_type'] = pd.cut(
            df['duration_days'],
            bins=[-1, 45, 135, 225, 320, 450],
            labels=['instant', 'quarterly', 'semi_annual', 'nine_month', 'annual'],
        )

        # --- B. Flag amendments ---
        df['is_amendment'] = df['form'].str.contains('/A', case=False, na=False)

        # --- C. Merge reference_period ---
        sub_meta = self._df_filings[['accessionNumber', 'reportDate']].rename(
            columns={'accessionNumber': 'accn', 'reportDate': 'reference_period'}
        )
        sub_meta['reference_period'] = pd.to_datetime(sub_meta['reference_period'])
        df = df.merge(sub_meta, on='accn', how='left')

        # --- D. Flag primary period matches ---
        df_amend = df['form'].str.replace(r'/A.*$', '', regex=True)
        mask_date = (df['end'] - df['reference_period']).dt.days.abs() <= 7
        mask_form = (
                ((df_amend == '10-Q') & (df['period_type'] == 'quarterly')) |
                ((df_amend == '10-K') & (df['period_type'].isin(['annual', 'quarterly']))) |
                (df['period_type'] == 'instant')
        )
        df['is_primary_period'] = mask_date & mask_form
        df['is_derived'] = False

        # Filter for Flow metrics that could have a 9-month and 12-month value in the same filing
        df_duration = df[df['period_type'] != 'instant'].copy()

        df_duration = df_duration[['accn', 'form', 'taxonomy',
                                   'concept', 'metric',
                                   'fy', 'fp', 'q',
                                   'start', 'end', 'filed', 'duration_days',
                                   'period_type', 'reference_period',
                                   'is_primary_period', 'frame',
                                   'val', 'unit',
                                   'is_mapped', 'is_derived', 'is_amendment']]

        df_duration = df_duration.sort_values(by='end', ascending=False)

        # --- E. Generalized PIT Derivation (Subtraction + Summation Fallback) ---
        derived_rows = []

        # Define container -> sub-container subtraction relationships
        subtraction_targets = [
            ('annual', 'nine_month', 'Q4'),
            ('nine_month', 'semi_annual', 'Q3'),
            ('semi_annual', 'quarterly', 'Q2')
        ]

        for metric, group in df_duration.groupby('metric'):
            for container_type, sub_type, target_fp in subtraction_targets:
                containers = group[group['period_type'] == container_type]

                for _, container_row in containers.iterrows():
                    # --- Attempt 1: Subtraction (The Preferred Method) ---
                    sub_periods = group[group['period_type'] == sub_type]
                    pit_matches = sub_periods[
                        (sub_periods['start'] == container_row['start']) &
                        (sub_periods['end'] < container_row['end']) &
                        (sub_periods['filed'] <= container_row['filed'])
                        ]

                    if not pit_matches.empty:
                        sub_row = pit_matches.sort_values('filed').iloc[-1]
                        standalone_val = container_row['val'] - sub_row['val']
                        start_date = sub_row['end']
                        derivation_path = "Subtraction"

                    # --- Attempt 2: Summation Fallback (Only if Subtraction Fails) ---
                    else:
                        # Find standalone quarters that fit inside this container
                        pit_quarters = group[
                            (group['period_type'] == 'quarterly') &
                            (group['start'] >= container_row['start']) &
                            (group['end'] < container_row['end']) &
                            (group['filed'] <= container_row['filed'])
                            ]

                        # Deduplicate: latest revision of each quarter by end-date
                        latest_qs = pit_quarters.sort_values('filed').groupby('end').last()

                        # Target durations: Annual ~270 days of history, 9M ~180, 6M ~90
                        target_days = {'annual': 250, 'nine_month': 160, 'semi_annual': 70}[container_type]

                        if not latest_qs.empty and latest_qs['duration_days'].sum() >= target_days:
                            standalone_val = container_row['val'] - latest_qs['val'].sum()
                            start_date = latest_qs.index.max()
                            derivation_path = "Summation"
                        else:
                            continue  # Both methods failed for this container

                    # --- Create the Derived Row ---
                    new_row = container_row.copy()
                    new_row['val'] = standalone_val
                    new_row['fp'] = target_fp
                    new_row['start'] = start_date
                    new_row['is_derived'] = True
                    new_row['label'] = f"{container_row.get('metric')} (PIT Derived {target_fp} via {derivation_path})"
                    new_row['duration_days'] = (new_row['end'] - new_row['start']).days

                    days_diff = abs((new_row['end'] - new_row['reference_period']).days)
                    new_row['is_primary_period'] = days_diff <= 7
                    derived_rows.append(new_row)

        if derived_rows:
            df_derived = pd.DataFrame(derived_rows).reset_index(drop=True)
            df_derived['period_type'] = 'quarterly'
            df = pd.concat([df, df_derived], ignore_index=True)

        # --- F. Final Sort and Cleanup ---
        # Deduplicate to prevent identical facts from multiple trees within one filing
        df = df.drop_duplicates(subset=['accn', 'metric', 'fp', 'end', 'val'])
        df = df.sort_values(['filed', 'end', 'metric'], ascending=[False, False, True]).reset_index(drop=True)

        # --- Formatting

        df = df[['accn', 'form', 'taxonomy',
                 'concept', 'metric',
                 'fy', 'fp', 'q',
                 'start', 'end', 'filed', 'duration_days',
                 'period_type', 'reference_period',
                 'is_primary_period', 'frame',
                 'val', 'unit',
                 'is_mapped', 'is_derived', 'is_amendment']]

        # df = df[df['metric'] == 'Total Revenue']

        return df




if __name__ == '__main__':
    import warnings

    warnings.filterwarnings('ignore')

    edgar_ds = EdgarDataset("AMZN")
    df_raw = edgar_ds.client.get_facts()

    df_clean = edgar_ds.clean_raw_df(df_raw)
    df_labels = edgar_ds.apply_concept_mapping(df_clean)
