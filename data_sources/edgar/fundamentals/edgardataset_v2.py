from __future__ import annotations

from pathlib import Path

import pandas as pd
from data_sources.edgar.client.edgarclient import EdgarClient
from data_sources.edgar.fundamentals.nodes.node_tree import NodeTree
from data_sources.edgar.fundamentals.nodes.node import Node
import json


def _derive_standalone_periods(df_duration: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorised replacement for the nested loop in section E.

    For each concept, derives standalone quarter values by subtracting
    the preceding YTD period from the container period.

    Handles three relationships:
        annual     - nine_month  -> Q4
        nine_month - semi_annual -> Q3
        semi_annual - quarterly  -> Q2
    """
    subtraction_targets = [
        ('annual', 'nine_month', 'Q4'),
        ('nine_month', 'semi_annual', 'Q3'),
        ('semi_annual', 'quarterly', 'Q2'),
    ]
    target_min_days = {'annual': 250, 'nine_month': 160, 'semi_annual': 70}

    all_derived = []

    for container_type, sub_type, target_fp in subtraction_targets:

        # Period
        df_sum = df_duration[df_duration['period_type'] == container_type].copy()
        # Sub-period
        df_period = df_duration[df_duration['period_type'] == sub_type].copy()

        if df_sum.empty or df_period.empty:
            continue

        # Joins the sum and the respective period type (i.e. annual and 9-month)
        # Joining on start date and end date
        df_merged = df_sum.merge(
            df_period[['concept', 'start', 'end', 'filed', 'val', 'duration_days']],
            on=['concept', 'start'],
            suffixes=('_c', '_s'),  # _c denotes the period and _s denotes the sub-period
        )

        # Apply PiT constraints vectorised
        # Filter for where the sub-period end is BEFORE the period end
        # Filter for where the sub-period filing date is BEFORE the period filing
        df_merged = df_merged[(df_merged['end_s'] < df_merged['end_c'])
                              & (df_merged['filed_s'] <= df_merged['filed_c'])]

        if df_merged.empty:
            # Fall through to summation for this container type
            # (handled separately below)
            pass
        else:
            # For each period row, take the most recently filed sub-period
            # This means it is in point-in-time and accurate
            df_merged = (df_merged.sort_values('filed_s').groupby(['concept', 'accn', 'end_c'], sort=False,).last().reset_index())

            # Compute derived values
            df_merged['val'] = df_merged['val_c'] - df_merged['val_s']  # Getting the QUARTERLY value
            df_merged['start'] = df_merged['end_s']
            df_merged['duration_days'] = (pd.to_datetime(df_merged['end_c']) - pd.to_datetime(df_merged['end_s'])).dt.days
            df_merged['is_derived'] = True
            df_merged['period_type'] = 'quarterly'
            df_merged['derived_label'] = (df_merged['concept'] + f' (PIT Derived {target_fp} via Subtraction)')

            # Recompute is_primary_period vectorised
            # Checking that the end and reference_period is in the tolerance
            df_merged['days_diff'] = (pd.to_datetime(df_merged['end_c']) - pd.to_datetime(df_merged['reference_period'])).dt.days.abs()
            df_merged['is_primary_period'] = df_merged['days_diff'] <= 7

            # Rename end_c back to end, drop helper cols
            df_merged = df_merged.rename(columns={'end_c': 'end', 'val_c': '_val_c_drop', 'filed_c': 'filed'})
            df_merged = df_merged.drop(columns=[c for c in df_merged.columns if c.endswith('_c') or c.endswith('_s') or c == 'days_diff' or c.endswith('_drop')], errors='ignore',)

            all_derived.append(df_merged)

        # --- Summation fallback for containers that had no sub-period match ---
        # Find containers that were NOT handled by subtraction
        if not df_merged.empty:
            handled_keys = set(zip(df_merged['concept'], df_merged['accn'], df_merged['end']))
        else:
            handled_keys = set()

        unhandled = df_sum[~df_sum.apply(lambda r: (r['concept'], r['accn'], r['end']) in handled_keys, axis=1)]

        if unhandled.empty:
            continue

        # For unhandled containers, sum available standalone quarters
        df_quarterly = df_duration[df_duration['period_type'] == 'quarterly'].copy()
        if df_quarterly.empty:
            continue

        # Cross join unhandled containers with quarterlies on concept
        # Also filtering to ensure the quarters are lined up
        df_fallback = unhandled.merge(df_quarterly[['concept', 'start', 'end', 'filed', 'val', 'duration_days']], on='concept', suffixes=('_c', '_s'))

        df_fallback = df_fallback[(df_fallback['start_s'] >= df_fallback['start_c']) &
                                  (df_fallback['end_s'] < df_fallback['end_c']) &
                                  (df_fallback['filed_s'] <= df_fallback['filed_c'])]

        if df_fallback.empty:
            continue

        # Latest revision per quarter end date, per container - this is PIT
        df_fallback = (
            df_fallback
            .sort_values('filed_s')
            .groupby(['concept', 'accn', 'end_c', 'end_s'], sort=False)
            .last()
            .reset_index()
        )

        # Aggregate quarters per container
        df_quarter_agg = (
            df_fallback
            .groupby(['concept', 'accn', 'end_c'])
            .agg(
                total_duration=('duration_days_s', 'sum'),
                sum_val=('val_s', 'sum'),
                max_end_s=('end_s', 'max'),
            )
            .reset_index()
        )

        # Apply minimum duration threshold
        df_quarter_agg = df_quarter_agg[df_quarter_agg['total_duration'] >= target_min_days[container_type]]

        if df_quarter_agg.empty:
            continue

        # Join back to get container row metadata
        fallback_final = unhandled.merge(
            df_quarter_agg[['concept', 'accn', 'end_c', 'sum_val', 'max_end_s']],
            left_on=['concept', 'accn', 'end'],
            right_on=['concept', 'accn', 'end_c'],
        )

        fallback_final['val'] = fallback_final['val'] - fallback_final['sum_val']
        fallback_final['start'] = fallback_final['max_end_s']
        fallback_final['duration_days'] = (pd.to_datetime(fallback_final['end']) - pd.to_datetime(fallback_final['max_end_s'])).dt.days
        fallback_final['is_derived'] = True
        fallback_final['period_type'] = 'quarterly'
        fallback_final['derived_label'] = (fallback_final['concept'] + f' (PIT Derived {target_fp} via Summation)')

        # Primary Period Flag
        fallback_final['days_diff'] = (pd.to_datetime(fallback_final['end']) - pd.to_datetime(fallback_final['reference_period'])).dt.days.abs()
        fallback_final['is_primary_period'] = fallback_final['days_diff'] <= 7

        fallback_final = fallback_final.drop(
            columns=['sum_val', 'max_end_s', 'end_c', 'days_diff'],
            errors='ignore',
        )

        all_derived.append(fallback_final)

    if not all_derived:
        return pd.DataFrame()

    return pd.concat(all_derived, ignore_index=True)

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
        "us-gaap": "labelled_data.parquet",
        "ifrs-full": "labelled_data.parquet",  # fallback for IFRS
    }

    _LABEL_CONSOLIDATION = ["income_stmt_labels.json",
                            "balance_sheet_labels.json",
                            "cashflow_stmt_labels.json",]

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
        self.concept_map = self._build_concept_map()

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _data_dir() -> Path:
        """Path to fundamentals/data/ relative to this file."""
        return Path(__file__).parent.parent / "fundamentals" / "data"

    @staticmethod
    def _labels_dir() -> Path:
        """Path to standardised_labels/ relative to this file."""
        return Path(__file__).parent.parent / "fundamentals" / "data" / "standardised_labels" / "labelled_data"

    @staticmethod
    def _consolidated_labels_dir() -> Path:
        """Path to standardised_labels/ relative to this file."""
        return Path(__file__).parent.parent / "fundamentals" / "data" / "standardised_labels" / "consolidated_labels"

    @staticmethod
    def _trees_dir() -> Path:
        """Path to taxonomy_trees/ relative to this file."""
        return Path(__file__).parent.parent / "fundamentals" / "data" / "taxonomy_trees"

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
        path = self._trees_dir() / file_name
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
        """Load label mapping from both labelled_data and gaap_labels.
        
        Prioritises labelled_data, then adds gaap_labels for concepts not in labelled_data.
        """

        # --- Load label consolidation mapping

        total_label_dict = {}

        for label in self._LABEL_CONSOLIDATION:

            label_map_path = self._consolidated_labels_dir() / label
            with open(label_map_path, "r", encoding="utf-8") as f:
                label_dict = json.load(f)

            total_label_dict = total_label_dict | label_dict

        # --- Load labelled_data (primary source) ---
        file_name = self._LABEL_FILES.get(self.taxonomy, "labelled_data.parquet")
        path = self._labels_dir() / file_name
        df = pd.read_parquet(path)

        # Apply label consolidation mapping
        df["label"] = df["label"].map(total_label_dict).fillna(df["label"])

        # Compute probability: for each (concept, label), n / total_n
        df_counts = df.groupby(["concept", "label"]).size().reset_index(name="n")
        totals = df.groupby("concept").size().reset_index(name="total_n")
        
        df_counts = df_counts.merge(totals, on="concept")
        df_counts["prob"] = df_counts["n"] / df_counts["total_n"]

        # Rename columns to match expected output
        df_counts = df_counts.rename(columns={"label": "yf"})
        df_counts = df_counts[df_counts["n"] > 1]

        labels_primary = df_counts[["concept", "yf", "prob"]]
        
        # --- Load gaap_labels (supplementary source) ---
        gaap_path = self._labels_dir() / "gaap_labels.parquet"
        gaap_df = pd.read_parquet(gaap_path)
        
        # Apply gaap_label_consolidation mapping to yf
        gaap_df["yf"] = gaap_df["yf"].map(total_label_dict).fillna(gaap_df["yf"])
        
        # Rename code -> concept, keep yf and prob
        gaap_df = gaap_df.rename(columns={"code": "concept"})
        gaap_labels = gaap_df[["concept", "yf", "prob"]]
        
        # --- Merge: prioritise labelled_data, then add gaap_labels for concepts not in labelled_data ---
        primary_concepts = set(labels_primary["concept"].unique())
        gaap_only = gaap_labels[~gaap_labels["concept"].isin(primary_concepts)]
        
        # Combine: labelled_data first, then gaap_labels补充
        combined = pd.concat([labels_primary, gaap_only], ignore_index=True)
        
        return combined

    def _build_concept_map(self) -> dict[str, str]:
        """{ XBRL_concept -> canonical_metric_name } highest prob wins per concept."""
        best = self.labels.loc[self.labels.groupby("concept")["prob"].idxmax()]
        return dict(zip(best["concept"], best["yf"]))

    def _get_candidate_concepts(self, metric: str | list[str]) -> set[str]:
        """All concepts that map to this metric in any company."""

        if isinstance(metric, str):
            metric = [metric]

        return set(self.labels[self.labels["yf"].isin(metric)]["concept"].unique())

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

        df = df.sort_values(by=["filed", "end", "start", "concept"], ascending=[False, False, False, True])
        df = df.reset_index(drop=True)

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

        # --- C. Merge reference_period using filing dataframe ---
        df_meta = self._df_filings[['accessionNumber', 'reportDate']].rename(
            columns={'accessionNumber': 'accn', 'reportDate': 'reference_period'}
        )

        df_meta['reference_period'] = pd.to_datetime(df_meta['reference_period'])
        df = df.merge(df_meta, on='accn', how='left')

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

        # --- E. Derive standalone quarters (vectorised) ---
        df_duration = df[df['period_type'] != 'instant'].copy()

        if not df_duration.empty:
            df_derived = _derive_standalone_periods(df_duration)
            if not df_derived.empty:
                df_derived['period_type'] = 'quarterly'
                df = pd.concat([df, df_derived], ignore_index=True)

        # --- F. Final Sort and Cleanup ---

        df = df.drop_duplicates(subset=['accn', 'concept', 'end', 'val'])
        df = df.sort_values(['concept', 'filed', 'end'], ascending=[True, False, False]).reset_index(drop=True)

        return df

    def apply_calculations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Derive computed line items using the nodetree calculation logic.

        Must be called AFTER normalise_periods() with the result filtered to
        is_primary_period == True and period_type in ['quarterly', 'instant'].

        For each filing (accn), loads available quarterly and instant values
        into each statement tree, runs traversal, and appends any concepts
        the tree can derive that are not already present in the filing.

        Parameters
        ----------
        df : pd.DataFrame
            Output of normalise_periods(), filtered to primary periods only.
            Expected columns: accn, filed, form, taxonomy, concept, start, end,
            unit, val, duration_days, period_type, is_amendment, reference_period,
            is_primary_period, is_derived, derived_label.

        Returns
        -------
        pd.DataFrame
            Original DataFrame with additional derived rows appended.
        """
        if df.empty or not self.trees:
            return df

        # Only run on statement-type trees (not 60+ disclosure trees)
        calc_trees = self._statement_trees(self.trees)
        if not calc_trees:
            return df

        # Filter to primary periods only — quarterly for flow metrics,
        # instant for balance sheet. This ensures sec_data is clean
        # with no YTD contamination.

        if df.empty:
            return df

        derived_rows = []

        for accn, group in df.groupby('accn', dropna=True):
            sec_data = dict(zip(group['concept'], group['val']))
            if len(sec_data) < 2:
                continue

            existing_concepts = set(sec_data.keys())

            # Separate templates for duration vs instant derived concepts
            # so derived rows inherit correct period dates
            period_rows = group[group['period_type'] != 'quarterly']
            instant_rows = group[group['period_type'] == 'instant']

            template_duration = (period_rows.iloc[0] if not period_rows.empty else group.iloc[0])
            template_instant = (instant_rows.iloc[0] if not instant_rows.empty else group.iloc[0])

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
                    node_period = row.get('period_type', 'duration')

                    # Only append if the tree derived something new
                    if value is None or concept in existing_concepts:
                        continue

                    template = (template_instant if node_period == 'instant' else template_duration)

                    derived_rows.append({
                        'accn': accn,
                        'filed': template['filed'],
                        'form': template['form'],
                        'taxonomy': template['taxonomy'],
                        'concept': concept,
                        'start': template['start'],
                        'end': template['end'],
                        'unit': template['unit'],
                        'val': value,
                        'duration_days': template['duration_days'],
                        'period_type': template['period_type'],
                        'is_amendment': template['is_amendment'],
                        'reference_period': template['reference_period'],
                        'is_primary_period': True,
                        'is_derived': True,
                        'derived_label': f"{concept} (Tree Derived)",
                    })

        if not derived_rows:
            return df

        df_derived = pd.DataFrame(derived_rows)
        df = pd.concat([df, df_derived], ignore_index=True)
        df = df.drop_duplicates(subset=['accn', 'concept', 'end', 'start'])

        return df

    def apply_concept_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Map raw XBRL concept codes to canonical metric names.

        Adds columns:
            metric       : canonical name (e.g. "Total Revenue") or NaN if unmapped
            is_mapped    : True if the concept was found in the label map
        """
        df = df.copy()

        df = df.merge(
            self.labels,
            left_on="concept",
            right_on="concept",
            how="inner"
        )

        df["is_mapped"] = True

        return df

    def apply_confidence_scoring(self, df: pd.DataFrame):

        df = df.copy()

        df["confidence"] = df["prob"] * (
            df["derived_label"].str.contains("Tree Derived", na=False).map(
                {True: 0.5, False: 1.0})
        )

        # ---

        # 1. aggregate identical (start, end, yf, val)
        df_agg = (
            df.groupby(["filed", "end", "yf", "val"], dropna=False)
            .agg(total_confidence=("confidence", "sum"))
            .reset_index()
        )

        # 2. sort like your Polars pipeline
        df_agg = df_agg.sort_values(
            ["filed", "yf", "total_confidence", "val"],
            ascending=[True, True, False, False]
        )

        # 3. stable tie-breaker like row_num
        df_agg["row_num"] = range(len(df_agg))

        # 4. keep best per yf (within each period implicitly)
        df_agg = (
            df_agg.sort_values(["filed", "yf", "total_confidence", "row_num"],
            ascending=[True, True, False, True])
            .drop_duplicates(subset=["filed", "end", "yf"], keep="first")
            .drop(columns=["row_num"])
            .reset_index(drop=True)
        )

        return df_agg

    def apply_standardisation(self, period_type: str | list[str], metrics: str | list[str] = None):

        if isinstance(period_type, str):
            period_type = [period_type]

        if isinstance(metrics, str):
            metrics = [metrics]

        # Always include "instant" for balance sheet data
        period_type = list(set(period_type + ["instant"]))

        df = self._df_facts.copy()
        df = self.clean_raw_df(df)
        df = self.normalise_periods(df)

        df = df[
            df["period_type"].isin(period_type)
            & (df["is_primary_period"])
            ]

        # Note some filings are not included in is_primary_period as they are before the SEC EDGAR time

        # Iterating through and calculating nodes
        df = self.apply_calculations(df)
        df = self.apply_concept_mapping(df).sort_values(by=["yf", "concept", "end", "filed"], ascending=[True, False, False, True])

        df = df[df['prob'] >= 0.8]

        # df_test = df[df['concept'] == 'CommonStocksIncludingAdditionalPaidInCapital']
        # df_test = df[df['yf'] == 'Selling General And Administration']

        df = df.drop_duplicates(subset=["filed", "end", "val"], keep="first").sort_values(by=["yf", "end"], ascending=[True, False])

        df = df[df['yf'].isin(metrics)].sort_values(by=["yf", "end"])

        df = self.apply_confidence_scoring(df)

        df = df.sort_values(by=["end", "filed"], ascending=[False, True])
        df["end"] = pd.to_datetime(df["end"]).dt.strftime("%Y-%m-%d")
        df["filed"] = pd.to_datetime(df["filed"]).dt.strftime("%Y-%m-%d")

        df = df[df['total_confidence'] >= 0.8]

        return df

    def get_income(self, period_type: str | list[str], as_of_date: str | pd.Timestamp | None = None):

        if isinstance(period_type, str):
            period_type = [period_type]

        metrics = [
            'Total Revenue', 'Cost Of Revenue', 'Gross Profit',
            'Selling General And Administration', 'Research And Development',
            'Other Operating Income Expense', 'Operating Income',
            "Interest Expense", 'Other Non Operating Income Expense', 'Pretax Income',
            'Tax Provision', 'Net Income',
        ]

        df = self.apply_standardisation(period_type, metrics)

        # Point-in-time filter: keep only data filed on or before as_of_date
        # Must be applied BEFORE rule engine to ensure derived values are based only on what was known at that moment
        if as_of_date is not None:
            as_of_str = pd.to_datetime(as_of_date).strftime("%Y-%m-%d")
            df = df[df['filed'] <= as_of_str]

        from data_sources.edgar.fundamentals.edgardataset_rules import ProbabilisticRuleEngine, build_rule

        rules = [
            build_rule("Gross Profit = Total Revenue - Cost Of Revenue"),
            build_rule(
                "Operating Income = Gross Profit - Selling General And Administration - Research And Development - Other Operating Income Expense",
                prefer_balance=["Other Operating Income Expense"]
            ),
            build_rule(
                "Pretax Income = Operating Income - Interest Expense + Other Non Operating Income Expense",
                prefer_balance=["Other Non Operating Income Expense"]
            ),
            build_rule("Net Income = Pretax Income - Tax Provision"),
            build_rule("Total Expenses = Total Revenue - Net Income")
        ]

        # Process data cleanly
        engine = ProbabilisticRuleEngine(rules=rules, confidence_threshold=0.20)
        df_balanced = engine.process(df, metrics)

        # Drop columns that are >80% empty
        df = df_balanced[0]
        threshold = 0.8 * len(df)
        cols_to_keep = [col for col in df.columns if df[col].notna().sum() >= threshold]
        df = df[cols_to_keep]

        return df

    def get_balance(self, period_type: str | list[str], as_of_date: str | pd.Timestamp | None = None):

        if isinstance(period_type, str):
            period_type = [period_type]

        # Only include metrics that exist in the label data
        metrics = [
            "Total Assets",
            "Current Assets", "Other Short Term Investments", "Receivables", "Inventory", "Other Current Assets",
            "Total Non Current Assets", "Net PPE", "Goodwill", "Other Non-Current Assets",

            "Total Liabilities Net Minority Interest",
            "Current Liabilities", "Accounts Payable", "Current Debt", "Other Current Liabilities",
            "Total Non Current Liabilities Net Minority Interest", "Long Term Debt", "Other Non-Current Liabilities",

            "Stockholders Equity", "Capital Stock", "Retained Earnings", "Accumulated Other Comprehensive Income",
        ]

        df = self.apply_standardisation("instant", metrics)

        # Point-in-time filter: keep only data filed on or before as_of_date
        # Must be applied BEFORE rule engine to ensure derived values are based only on what was known at that moment
        if as_of_date is not None:
            as_of_str = pd.to_datetime(as_of_date).strftime("%Y-%m-%d")
            df = df[df['filed'] <= as_of_str]

        from data_sources.edgar.fundamentals.edgardataset_rules import ProbabilisticRuleEngine, build_rule

        rules = [
            build_rule("Total Assets = Current Assets + Total Non Current Assets"),
            build_rule("Current Assets = Receivables + Inventory + Other Short Term Investments + Other Current Assets", prefer_balance=['Other Current Assets']),
            build_rule("Total Non Current Assets = Net PPE + Goodwill + Other Non-Current Assets", prefer_balance=['Other Non-Current Assets']),
            build_rule("Total Liabilities Net Minority Interest = Current Liabilities + Total Non Current Liabilities Net Minority Interest"),
            build_rule("Current Liabilities = Accounts Payable + Current Debt + Other Current Liabilities", prefer_balance=["Other Current Liabilities"]),
            build_rule("Total Non Current Liabilities Net Minority Interest = Long Term Debt + Other Non-Current Liabilities", prefer_balance=['Other Non-Current Liabilities']),
            build_rule("Total Assets = Total Liabilities Net Minority Interest + Stockholders Equity"),
            build_rule("Stockholders Equity = Capital Stock + Retained Earnings + Accumulated Other Comprehensive Income", prefer_balance=['Accumulated Other Comprehensive Income']),
        ]

        # Process data cleanly
        engine = ProbabilisticRuleEngine(rules=rules, confidence_threshold=0.20)
        df_balanced = engine.process(df, metrics)

        # Drop columns that are >80% empty
        df = df_balanced[0]
        threshold = 0.8 * len(df)
        cols_to_keep = [col for col in df.columns if df[col].notna().sum() >= threshold]
        df = df[cols_to_keep]

        return df

    def get_cashflow(self, period_type: str | list[str], as_of_date: str | pd.Timestamp | None = None):

        if isinstance(period_type, str):
            period_type = [period_type]

        # Only include metrics that exist in the label data
        metrics = [
            "Operating Cash Flow",
            "Investing Cash Flow",
            "Financing Cash Flow",
            "End Cash Position",
        ]

        df = self.apply_standardisation(period_type, metrics)

        # Point-in-time filter: keep only data filed on or before as_of_date
        # Must be applied BEFORE rule engine to ensure derived values are based only on what was known at that moment
        if as_of_date is not None:
            as_of_str = pd.to_datetime(as_of_date).strftime("%Y-%m-%d")
            df = df[df['filed'] <= as_of_str]

        from data_sources.edgar.fundamentals.edgardataset_rules import ProbabilisticRuleEngine, build_rule

        rules = [
        ]

        # Process data cleanly
        engine = ProbabilisticRuleEngine(rules=rules, confidence_threshold=0.20)
        df_balanced = engine.process(df, metrics)

        # Drop columns that are >80% empty
        df = df_balanced[0]
        threshold = 0.8 * len(df)
        cols_to_keep = [col for col in df.columns if df[col].notna().sum() >= threshold]
        df = df[cols_to_keep]

        return df


if __name__ == '__main__':
    edgar_ds = EdgarDataset("AMZN")

    period = "annual"

    df_inc = edgar_ds.get_income(period)
    df_inc_as_of = edgar_ds.get_income(period, as_of_date="2023-12-31")

    df_bs = edgar_ds.get_balance(period)
    df_bs_as_of = edgar_ds.get_balance(period, as_of_date="2025-09-30")

    df_cf = edgar_ds.get_cashflow(period)
    df_cf_as_of = edgar_ds.get_cashflow(period, as_of_date="2023-12-31")
