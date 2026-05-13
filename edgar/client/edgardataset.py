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

    # --- Step 1: Map concepts to canonical metrics ---

    def apply_concept_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Map raw XBRL concept codes to canonical metric names.

        Adds columns:
            metric       : canonical name (e.g. "Total Revenue") or NaN if unmapped
            is_mapped    : True if the concept was found in the label map
        """
        df = df.copy()
        labels = self._load_labels()

        # 1. Map raw concepts to canonical 'yf' names (Metric Names)
        # This creates a many-to-one mapping
        df = df.merge(labels, left_on='concept', right_on='code', how='left')
        df['is_mapped'] = df['yf'].notna()

        # 2. Consensus Logic: Group by the Metric (yf) AND the reported Value
        # We sum the 'prob' for all concepts that agree on the same value
        consensus = df.groupby(['yf', 'val'], as_index=False).agg({
            'prob': 'sum'
        }).rename(columns={'prob': 'total_prob'})

        # 3. Handle Ties and Pick the Winner
        # For each Metric (yf), find the value that has the highest total_prob
        consensus = consensus.sort_values(['yf', 'total_prob', 'val'], ascending=[True, False, False])
        winners = consensus.drop_duplicates(subset=['yf'], keep='first')

        # 4. Filter by Tolerance
        winners = winners[winners['total_prob'] >= 0.4]

        # 5. Finalize the DataFrame
        # We rename 'yf' to 'metric' and merge back to our original list of targets
        winners = winners.rename(columns={'yf': 'metric', 'val': 'value'})

        # TODO:

        # Ensure all your target line items are represented even if value is 0/NaN
        # df_target = pd.DataFrame({'metric': target_metrics})
        # df_final = df_target.merge(winners, on='metric', how='left')

        # Fill missing values for a clean statement
        df_final['value'] = df_final['value'].fillna(0)
        df_final['total_prob'] = df_final['total_prob'].fillna(0)

        return df_final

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

    # --- Orchestrator ---

    def get_standardised_facts(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """
        Run the full pipeline: map -> calculate -> normalise.

        Parameters
        ----------
        df : pd.DataFrame or None
            Raw facts DataFrame from EdgarClient.get_facts().
            If None, calls self.client.get_facts().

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
        df = self.normalise_periods(df)

        return df

    # ------------------------------------------------------------------ #
    #  Caching & convenience methods on standardised facts
    # ------------------------------------------------------------------ #

    def _get_or_compute_sf(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Get cached standardised facts, or compute and cache them."""

        cache_key = id(df) if df is not None else '__default__'

        if not hasattr(self, '_sf_cache'):
            self._sf_cache = {}

        if cache_key not in self._sf_cache:
            self._sf_cache[cache_key] = self.get_standardised_facts(df)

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
        df_norm = self._get_or_compute_sf(df)

        # Return blank dataframe is metric is not in dataframe
        if df_norm.empty or metric not in df_norm['metric'].values:
            return pd.DataFrame(columns=['date', 'realtime_start', 'realtime_end', 'value'])

        # Filter to this metric + primary period
        df_item = df_norm[(df_norm['metric'] == metric) & (df_norm['is_primary_period'])].copy()
        if df_item.empty:
            return pd.DataFrame(columns=['date', 'realtime_start', 'realtime_end', 'value'])

        if period == 'quarterly':
            df_item = df_item[df_item['period_type'] == period].copy()
        elif period == 'annual':
            df_item = df_item[df_item['period_type'] == period].copy()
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

    ds = EdgarDataset("AMZN")
    df_raw = ds.client.get_facts()

    cashflow_list = [
        "Operating Cash Flow",
        "Depreciation And Amortization",

        "Investing Cash Flow",

        "Financing Cash Flow",
        "End Cash Position",
    ]

    balance_list = [
        "Total Assets",
        "Current Assets", "Other Short Term Investments", "Receivables",
        "Inventory", "Other Current Assets",
        "Total Non Current Assets", "Net PPE", "Goodwill",
        "Investments And Advances", "Other Non-Current Assets",

        "Total Liabilities Net Minority Interest",
        "Current Liabilities", "Accounts Payable", "Current Debt",
        "Current Capital Lease Obligation", "Other Current Liabilities",
        "Total Non Current Liabilities Net Minority Interest",
        "Long Term Debt", "Long Term Capital Lease Obligation",
        "Other Non-Current Liabilities",

        "Stockholders Equity", "Capital Stock", "Retained Earnings",
    ]

    income_list = [
        'Total Revenue', 'Cost Of Revenue', 'Gross Profit',
        'Selling General And Administration', 'Research And Development',
        'Other Operating Income Expense', 'Operating Income',
        "Interest Expense", 'Other Non Operating Income Expense',
        'Pretax Income',  # 'Total Expenses'
        'Tax Provision', 'Net Income',
    ]

    # Define a helper to build a statement dataframe
    def build_statement(name, metric_list, dataset, raw_data,
                        period='quarterly'):
        print(f"Building {name} ({period})...")
        statement_rows = []

        for metric in metric_list:
            try:
                # df_series has columns: [date, realtime_start, realtime_end, value]
                df_series = dataset.get_line_item_series(metric, raw_data,
                                                         period=period)

                if not df_series.empty:
                    # Add the metric name so we can pivot on it later
                    df_series['metric'] = metric
                    statement_rows.append(df_series)

            except Exception as e:
                print(f"Error retrieving {metric}: {e}")

        if not statement_rows:
            return pd.DataFrame()

        # 1. Combine all vertical series
        df_long = pd.concat(statement_rows, ignore_index=True)

        # 2. Pivot to horizontal format
        # Rows: Metric, Columns: Date, Values: value
        df_wide = df_long.pivot_table(
            index='metric',
            columns='date',
            values='value',
            aggfunc='last'  # Take the latest PIT value if duplicates exist
        )

        # 3. Reindex to preserve the order of your input metric_list
        # This ensures 'Total Revenue' stays above 'Net Income', etc.
        df_wide = df_wide.reindex(metric_list)

        # 4. Sort columns (dates) descending so latest data is on the left
        df_wide = df_wide.sort_index(axis=1, ascending=False)

        # Optional: Format column names to 'YYYY-MM-DD' strings for readability
        df_wide.columns = [
            d.strftime('%Y-%m-%d') if hasattr(d, 'strftime') else d for d in
            df_wide.columns]

        return df_wide

    # Generate Statements
    df_income_stmt = build_statement("Income Statement", income_list, ds, df_raw)
    df_balance_sheet = build_statement("Balance Sheet", balance_list, ds, df_raw)
    df_cash_flow = build_statement("Cash Flow", cashflow_list, ds, df_raw)

    # --- Display Results ---
    print("\n--- INCOME STATEMENT (PIT) ---")
    # Show the 5 most recent periods
    print(df_income_stmt.iloc[:, :5].to_string())

    print("\n--- BALANCE SHEET (PIT) ---")
    print(df_balance_sheet.iloc[:, :5].to_string())

    print("\n--- CASH FLOW (PIT) ---")
    print(df_cash_flow.iloc[:, :5].to_string())

    print("\n=== Amendment handling check ===")
    df_sf = ds.get_standardised_facts(df_raw)
    amendments = df_sf[df_sf['is_amendment']]
