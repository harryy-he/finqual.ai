from __future__ import annotations

from pathlib import Path

import pandas as pd
from edgar.client.edgarclient import EdgarClient
from edgar.fundamentals.nodes.node_tree import NodeTree
from edgar.fundamentals.nodes.node import Node
import ijson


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

        # Cache raw filings for reference_period merging
        self._df_filings = self.client.get_submissions()

        # Determine taxonomy and load reference data
        self.taxonomy = self._determine_taxonomy()
        self.trees = self._load_trees()
        self.concept_map = self._build_concept_map()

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
                parser = ijson.kvitems(f, "")
                for key, node_list in parser:
                    trees[key] = [Node.from_dict(n) for n in node_list]
        except FileNotFoundError:
            trees = {}
        return trees

    def _load_labels(self) -> pd.DataFrame | None:
        """Load label mapping parquet from fundamentals/data/."""
        file_name = self._LABEL_FILES.get(self.taxonomy, "gaap_labels.parquet")
        path = self._data_dir() / file_name
        try:
            import polars as pl
            df = pl.read_parquet(path)
            needed = [c for c in ["code", "yf", "prob", "type", "count"] if c in df.columns]
            df = df.select(needed)
            if "count" in df.columns:
                df = df.filter(pl.col("count") > 1)
            return df.to_pandas()
        except Exception:
            return None

    def _build_concept_map(self) -> dict[str, str]:
        """Build {XBRL_concept: canonical_metric_name} from labels."""
        labels = self._load_labels()
        if labels is None:
            return {}
        best = labels.loc[labels.groupby('code')['prob'].idxmax()]
        return dict(zip(best['code'], best['yf']))

    # ------------------------------------------------------------------ #
    #  Pipeline steps
    # ------------------------------------------------------------------ #

    # --- Step 1: Map concepts to canonical metrics ---

    def apply_concept_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Map raw XBRL concept codes to canonical metric names.

        Adds columns:
            metric       : canonical name (e.g. "Total Revenue") or NaN if unmapped
            is_mapped    : True if the concept was found in the label map
        """
        df = df.copy()
        df['metric'] = df['concept'].map(self.concept_map)
        df['is_mapped'] = df['metric'].notna()
        # Fall back to SEC-provided label for unmapped concepts
        df.loc[~df['is_mapped'], 'metric'] = df.loc[~df['is_mapped'], 'label']
        return df

    # --- Step 2: Derive missing line items via calculation tree ---

    def apply_calculations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Derive computed line items using the nodetree calculation logic.

        For each filing, loads available data into the nodetree (statement
        trees only — income, balance sheet, cash flow), runs traversal,
        and appends any derived values the tree can compute.

        Returns the original DataFrame with additional derived rows appended.
        """
        if df.empty or not self.trees:
            return df

        # Only run on statement-type trees (not 60+ disclosure trees)
        calc_trees = self._statement_trees(self.trees)
        if not calc_trees:
            return df

        # Collect derived rows and concat once at the end
        derived_rows = []

        for accn, group in df.groupby('accn', dropna=True):
            sec_data = dict(zip(group['concept'], group['val']))
            if len(sec_data) < 2:
                continue

            for tree_name, nodes in calc_trees.items():
                tree = NodeTree([n.copy() for n in nodes])
                tree.load_sec_data(sec_data)
                tree.get_all_values()
                df_tree = tree.to_df()

                if df_tree is None:
                    continue
                if hasattr(df_tree, 'to_pandas'):
                    df_tree = df_tree.to_pandas()

                for _, row in df_tree.iterrows():
                    concept = row.get('code', '')
                    value = row.get('value')
                    balance = row.get('balance')

                    if value is None or concept in sec_data:
                        continue

                    metric = self.concept_map.get(concept, concept)
                    template = group.iloc[0]

                    derived_rows.append({
                        'end': template['end'],
                        'val': value,
                        'accn': template['accn'],
                        'fy': template['fy'],
                        'fp': template['fp'],
                        'form': template.get('form'),
                        'filed': template['filed'],
                        'frame': template.get('frame'),
                        'start': template.get('start'),
                        'q': template.get('q'),
                        'taxonomy': self.taxonomy,
                        'concept': concept,
                        'unit': template.get('unit'),
                        'label': concept,
                        'description': balance,
                        'metric': metric,
                        'is_mapped': True,
                        'is_derived': True,
                    })

        if derived_rows:
            df = pd.concat([df, pd.DataFrame(derived_rows)], ignore_index=True)

        return df

    # --- Step 3: Normalise periods ---

    def normalise_periods(self, df: pd.DataFrame,
                          frequency: str = 'quarterly') -> pd.DataFrame:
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
        frequency : str
            Target frequency ('quarterly' or 'annual').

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

        # --- E. Corrected Q4 Derivation ---
        if 'is_derived' not in df.columns:
            df['is_derived'] = False

        derived_q4_rows = []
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
        # df_duration = df_duration[df_duration['metric'] == 'Total Revenue']

        for metric, group in df_duration.groupby('metric'):
            # Identify all versions of Annual filings (Originals + Amendments)
            annual_versions = group[group['period_type'] == 'annual']

            for _, ann_version in annual_versions.iterrows():
                # Find all standalone quarterly observations that:
                # 1. Start on or after the Annual start
                # 2. End before the Annual end
                # 3. Were filed before this specific Annual version
                pit_quarters = group[
                    (group['period_type'] == 'quarterly') &
                    (group['start'] >= ann_version['start']) &
                    (group['end'] < ann_version['end']) &
                    (group['filed'] <= ann_version['filed'])
                    ]

                # Use latest revision of each quarter available at the time of the Annual filing
                latest_pit_qs = pit_quarters.sort_values('filed').groupby('end').last()

                # Verify we have roughly 3 quarters of data (~250-280 days)
                if not latest_pit_qs.empty and latest_pit_qs['duration_days'].sum() >= 250:
                    q4_val = ann_version['val'] - latest_pit_qs['val'].sum()

                    # Build Derived Q4 from the Annual template
                    q4_row = ann_version.copy()
                    q4_row['val'] = q4_val
                    q4_row['fp'] = 'Q4'
                    # Note: We set start to the end of the last known quarter
                    q4_row['start'] = latest_pit_qs.index.max()
                    q4_row['is_derived'] = True
                    q4_row['label'] = f"{ann_version.get('label', metric)} (PIT Derived Q4 via Q-Sum)"

                    # Logic: Only Primary if the data matches the "age" of the filing
                    report_year = pd.to_datetime(ann_version['filed']).year
                    period_year = pd.to_datetime(ann_version['end']).year

                    # Primary period flag
                    days_diff = abs((q4_row['end'] - q4_row['reference_period']).days)
                    q4_row['is_primary_period'] = days_diff <= 7

                    derived_q4_rows.append(q4_row)

        if derived_q4_rows:
            df_q4 = pd.DataFrame(derived_q4_rows).reset_index(drop=True)

            # Force correct types and recalculate duration
            df_q4['end'] = pd.to_datetime(df_q4['end'])
            df_q4['start'] = pd.to_datetime(df_q4['start'])
            df_q4['duration_days'] = (df_q4['end'] - df_q4['start']).dt.days

            # Re-classify to ensure none are 'instant'
            df_q4['period_type'] = pd.cut(
                df_q4['duration_days'],
                bins=[-1, 45, 135, 225, 320, 450],
                labels=['instant', 'quarterly', 'semi_annual', 'nine_month', 'annual'],
            )

            df = pd.concat([df, df_q4], ignore_index=True)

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

    # --- Orchestrator ---

    def get_standardised_facts(self, df: pd.DataFrame | None = None,
                               frequency: str = 'quarterly') -> pd.DataFrame:
        """
        Run the full pipeline: map -> calculate -> normalise.

        Parameters
        ----------
        df : pd.DataFrame or None
            Raw facts DataFrame from EdgarClient.get_facts().
            If None, calls self.client.get_facts().
        frequency : str
            Target reporting frequency ('quarterly' or 'annual').

        Returns
        -------
        pd.DataFrame
            Standardised facts with canonical metric names and period metadata.
        """
        if df is None:
            df = self.client.get_facts()

        if df.empty:
            return df

        df = self.apply_concept_mapping(df)
        df = self.apply_calculations(df)
        df = self.normalise_periods(df, frequency)

        return df

    # ------------------------------------------------------------------ #
    #  Caching & convenience methods on standardised facts
    # ------------------------------------------------------------------ #

    def _get_or_compute_sf(self, df: pd.DataFrame | None = None,
                           frequency: str = 'quarterly') -> pd.DataFrame:
        """Get cached standardised facts, or compute and cache them."""

        cache_key = id(df) if df is not None else '__default__'

        if not hasattr(self, '_sf_cache'):
            self._sf_cache = {}

        if cache_key not in self._sf_cache:
            self._sf_cache[cache_key] = self.get_standardised_facts(df, frequency)

        return self._sf_cache[cache_key]

    def clear_cache(self):
        """Clear cached standardised facts so the next call recomputes."""
        self._sf_cache = {}

    def get_line_item_series(self, metric: str,
                             df: pd.DataFrame | None = None,
                             period: str = 'quarterly') -> pd.DataFrame:
        """
        Get vintage-style time series for a specific metric.

        The standardised facts DataFrame is cached on first call (per input df), so
        querying multiple metrics in succession reuses the cache.

        Parameters
        ----------
        metric : str
            Canonical metric name (e.g. "Total Revenue", "Net Income").
        df : pd.DataFrame or None
            Raw facts DataFrame. If None, uses self.client.get_facts().
        period : str, default 'quarterly'
            'quarterly' — returns only quarterly observations (fp in Q1,Q2,Q3,Q4).
            'annual'   — returns only annual observations (fp == 'FY').

        Returns
        -------
        pd.DataFrame
            Columns: date, realtime_start, realtime_end, value
            Matches the BaseProvider.fetch_vintages() contract.
        """
        df_norm = self._get_or_compute_sf(df, period)

        # Return blank dataframe is metric is not in dataframe
        if df_norm.empty or metric not in df_norm['metric'].values:
            return pd.DataFrame(columns=['date', 'realtime_start', 'realtime_end', 'value'])

        # Filter to this metric + primary period
        df_item = df_norm[(df_norm['metric'] == metric) & (df_norm['is_primary_period'])].copy()
        if df_item.empty:
            return pd.DataFrame(columns=['date', 'realtime_start', 'realtime_end', 'value'])

        if period == 'quarterly':
            df_item = df_item[df_item['fp'].isin(['Q1', 'Q2', 'Q3', 'Q4'])].copy()
        elif period == 'annual':
            df_item = df_item[df_item['fp'] == 'FY'].copy()
        else:
            raise ValueError("period must be 'quarterly' or 'annual'")

        if df_item.empty:
            return pd.DataFrame(columns=['date', 'realtime_start', 'realtime_end', 'value'])

        # Map to vintage contract columns
        df_item['date'] = pd.to_datetime(df_item['reference_period']).dt.normalize()
        df_item['realtime_start'] = pd.to_datetime(df_item['filed']).dt.normalize()
        df_item['value'] = pd.to_numeric(df_item['val'], errors='coerce')
        df_item = df_item.sort_values(['date', 'realtime_start'])

        # realtime_end = next revision for same reference period
        # This naturally handles amendments: an amendment for the same metric/date
        # will appear as a new row with a later realtime_start. The .shift(-1)
        # sets the original's realtime_end to the amendment's realtime_start.
        def _realtime_end(group):
            g = group.sort_values('realtime_start')
            g['realtime_end'] = g['realtime_start'].shift(-1).fillna(pd.Timestamp.max.normalize())
            return g

        df_item = df_item.groupby('date', group_keys=False).apply(_realtime_end)
        df_item = df_item[df_item['realtime_start'] < df_item['realtime_end']]

        for col in ['date', 'realtime_start', 'realtime_end']:
            df_item[col] = pd.to_datetime(df_item[col]).dt.strftime('%Y-%m-%d')

        return df_item[['date', 'realtime_start', 'realtime_end', 'value']].reset_index(drop=True)


if __name__ == '__main__':
    import warnings
    warnings.filterwarnings('ignore')

    ds = EdgarDataset("AAPL")
    raw_df = ds.client.get_facts()

    print("=== get_standardised_facts() ===")
    sf = ds.get_standardised_facts(raw_df)
    print(f"Shape: {sf.shape}")
    metrics = sf['metric'].dropna().unique()
    print(f"Unique metrics: {len(metrics)}")

    print("\n=== get_line_item_series() with period filter ===")
    for p in ['quarterly']:
        rev = ds.get_line_item_series('Total Revenue', raw_df, period=p)
        print(f"  Total Revenue ({p}): {len(rev)} rows")
        if not rev.empty:
            print(f"    {rev.head(2).to_string(index=False)}")
            print(f"    ...")

    print("\n=== Amendment handling check ===")
    amendments = sf[sf['is_amendment']]
    print(f"  Amendment rows in standardised facts: {len(amendments)}")
    if not amendments.empty:
        print(f"  Example: {amendments[['filed','form','metric','accn']].head(3).to_string(index=False)}")