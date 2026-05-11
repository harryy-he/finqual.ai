import sys
from pathlib import Path

# Add project root to path for imports
_project_root = Path(__file__).parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import pandas as pd
from edgar.client.edgarclient import EdgarClient
from edgar.fundamentals.nodes.node_tree import NodeTree
from edgar.fundamentals.nodes.node import Node
from importlib.resources import files
import ijson


class EdgarDataset:
    """
    Interface for interacting with SEC EDGAR endpoints and standardized financial data.

    Refactored to retrieve individual line items per filing period using
    nodetree-based taxonomy mapping, feeding into the SeriesEngineV2 pattern.

    Key changes from previous version:
    - Groups raw facts PER FILING (by accn/filed) instead of flat enrichment
    - Applies nodetree logic per filing to extract standard line items
    - Handles different taxonomies (US-GAAP, IFRS) via packed tree/label files
    - Returns vintage-style data per line item for SeriesEngineV2 compatibility
    """

    _TREE_FILES = {
        "us-gaap": "gaap_trees.json",
        "ifrs-full": "ifrs_trees.json",
    }

    _LABEL_FILES = {
        "us-gaap": "gaap_labels.parquet",
        "ifrs-full": "gaap_labels.parquet",  # no ifrs_labels.parquet exists; fallback
    }

    def __init__(self, identifier: str):
        """
        Initialize SEC dataset wrapper.

        Parameters
        ----------
        identifier : str or int
            Stock ticker (e.g., "AAPL") or raw CIK (e.g., "0000320193").
        """
        self.client = EdgarClient(identifier)
        self.cik = self.client.identity['cik']

        # Cache raw data at initialization for efficiency
        self._df_filings = self.client.get_submissions()
        self._df_facts = self.client.get_facts()

        # --- Nodetree setup: determine taxonomy, load trees + labels ---
        self.taxonomy = self._determine_taxonomy()
        self.trees = self._load_trees()
        self._labels_df = self._load_labels()

        # Parse identity for easy access
        self.ticker = self.client.identity.get('ticker', identifier)

    def _determine_taxonomy(self) -> str:
        """
        Determine which accounting taxonomy the company uses from its facts.
        """
        if self._df_facts.empty:
            return "us-gaap"
        taxonomies = self._df_facts['taxonomy'].unique()
        for t in ['us-gaap', 'ifrs-full']:
            if t in taxonomies:
                return t
        return "us-gaap"

    def _load_trees(self) -> dict[str, list[Node]]:
        """
        Load taxonomy trees from the packaged JSON file for this company's taxonomy.

        Returns a dict like: {"income_statement": [Node, ...], "balance_sheet": [Node, ...]}
        """
        file_name = self._TREE_FILES.get(self.taxonomy, "gaap_trees.json")
        try:
            # Try using the finqual.data package (used by fundamentals/core.py)
            pkg_path = files("finqual.data") / file_name
        except (ModuleNotFoundError, TypeError):
            # Fallback: resolve relative to fundamentals/data/
            pkg_path = Path(__file__).parent.parent / "fundamentals" / "data" / file_name

        trees_dict: dict[str, list[Node]] = {}

        try:
            with open(pkg_path, "r", encoding="utf-8") as f:
                parser = ijson.kvitems(f, "")
                for key, node_list in parser:
                    trees_dict[key] = [Node.from_dict(n) for n in node_list]
        except (FileNotFoundError, ModuleNotFoundError):
            trees_dict = {}

        return trees_dict

    def _load_labels(self) -> pd.DataFrame | None:
        """
        Load label mappings from the packaged Parquet file for this company's taxonomy.
        """
        file_name = self._LABEL_FILES.get(self.taxonomy, "gaap_labels.parquet")
        try:
            pkg_path = files("finqual.data") / file_name
        except (ModuleNotFoundError, TypeError):
            pkg_path = Path(__file__).parent.parent / "fundamentals" / "data" / file_name

        try:
            import polars as pl
            df = pl.read_parquet(pkg_path)
            if 'type' in df.columns and 'yf' in df.columns:
                needed_cols = [c for c in ["code", "yf", "prob", "type", "balance_type", "count"] if c in df.columns]
                df = df.select(needed_cols)
                if "count" in df.columns:
                    df = df.filter(pl.col("count") > 1)
            return df.to_pandas()
        except (FileNotFoundError, ModuleNotFoundError, ImportError, Exception):
            return None

    def get_filings(self) -> pd.DataFrame:
        """
        Get cleaned submission history with formatted dates.
        """
        return self._df_filings

    def get_facts(self) -> pd.DataFrame:
        """
        Get financial facts organized per FILING PERIOD with line items extracted
        via label-based taxonomy mapping.

        Returns a DataFrame where each row is a (line_item, filing_period) observation,
        enabling the data to feed into SeriesEngineV2 as vintage/point-in-time data.

        Returns
        -------
        pd.DataFrame
            Columns:
                - filed:             When the filing was made (release date)
                - accn:              Accession number (filing identifier)
                - reference_period:  Report period end date
                - form:              SEC form (10-K, 10-Q, etc.)
                - fy:                Fiscal year
                - fp:                Fiscal period
                - period_type:       instant, quarterly, semi_annual, nine_month, annual
                - line_item:         Standardized line item name (e.g. "Total Revenue")
                - concept:           Raw XBRL concept code
                - value:             The numeric value
                - taxonomy:          Accounting taxonomy (us-gaap, ifrs-full)
                - unit:              Unit of measure
                - is_primary_period: Whether this fact aligns with the primary reporting period
        """
        df_facts = self._df_facts.copy()
        df_filings = self._df_filings.copy()

        if df_facts.empty:
            return pd.DataFrame()

        # --- Step 1: Standardize date types ---
        for col in ['end', 'start', 'filed']:
            if col in df_facts.columns:
                df_facts[col] = pd.to_datetime(df_facts[col])

        # --- Step 2: Build a period-type classification for each fact ---
        df_facts['duration_days'] = (df_facts['end'] - df_facts['start']).dt.days.fillna(0)
        df_facts['period_type'] = pd.cut(
            df_facts['duration_days'],
            bins=[-1, 45, 135, 225, 320, 450],
            labels=['instant', 'quarterly', 'semi_annual', 'nine_month', 'annual']
        )

        # --- Step 3: Map raw concepts to standard line items via label mappings ---
        if self._labels_df is not None:
            label_map = self._build_label_map()
            df_facts['line_item'] = df_facts['concept'].map(label_map)
        else:
            df_facts['line_item'] = df_facts['label']

        # --- Step 4: Merge filing metadata (reference_period only) ---
        # The facts DataFrame already has form, filed, fy, fp from SEC API.
        # We only need reference_period (reportDate) from the filings.
        df_filings_clean = df_filings.copy()
        df_filings_clean['is_amendment'] = df_filings_clean['form'].str.contains('/A', case=False, na=False)

        sub_meta = df_filings_clean[['accessionNumber', 'reportDate']].rename(
            columns={
                'accessionNumber': 'accn',
                'reportDate': 'reference_period',
            }
        )
        sub_meta['reference_period'] = pd.to_datetime(sub_meta['reference_period'])

        df_facts = df_facts.merge(
            sub_meta[['accn', 'reference_period']],
            on='accn',
            how='left'
        )

        # --- Step 5: Flag primary period matches ---
        if 'reference_period' in df_facts.columns and 'end' in df_facts.columns:
            mask_date = (df_facts['end'] - df_facts['reference_period']).dt.days.abs() <= 7
            mask_form = (
                ((df_facts['form'] == '10-Q') & (df_facts['period_type'] == 'quarterly')) |
                ((df_facts['form'] == '10-K') & (df_facts['period_type'].isin(['annual', 'quarterly']))) |
                (df_facts['period_type'] == 'instant')
            )
            df_facts['is_primary_period'] = mask_date & mask_form
        else:
            df_facts['is_primary_period'] = True

        # --- Step 6: Build output ---
        df_facts['value'] = pd.to_numeric(df_facts['val'], errors='coerce')

        output_cols = [
            'filed', 'accn', 'reference_period', 'form',
            'fy', 'fp', 'period_type',
            'line_item', 'concept', 'value', 'taxonomy', 'unit',
            'is_primary_period'
        ]
        existing_cols = [c for c in output_cols if c in df_facts.columns]
        df_result = df_facts[existing_cols].copy()

        # Format dates as strings
        for col in ['filed', 'reference_period']:
            if col in df_result.columns:
                df_result[col] = pd.to_datetime(df_result[col]).dt.strftime('%Y-%m-%d')

        df_result = df_result.sort_values(['filed', 'line_item'], ascending=[False, True]).reset_index(drop=True)

        # 5. Cleaning dates into YYYY-MM-DD format
        date_cols = ['date', 'realtime_start', 'realtime_end']

        for col in date_cols:
            if col in df_result.columns:
                df_result[col] = pd.to_datetime(df_result[col]).dt.strftime('%Y-%m-%d')

        return df_result

    def _build_label_map(self) -> dict[str, str]:
        """
        Build a mapping from raw XBRL concept codes to standard line item names
        using the loaded taxonomy labels.

        The labels file contains columns: code (concept), yf (standard line item name),
        prob (confidence).
        """
        if self._labels_df is None:
            return {}

        df_map = self._labels_df.loc[
            self._labels_df.groupby('code')['prob'].idxmax()
        ]
        return dict(zip(df_map['code'], df_map['yf']))

    def get_facts_per_filing(self) -> pd.DataFrame:
        """
        Get facts grouped per filing, with line items pivoted into columns.

        This is the most useful view for feeding into SeriesEngineV2:
        each row is a filing, each column is a line item.

        Returns
        -------
        pd.DataFrame
            Columns: filed, accn, reference_period, form, fy, fp, <line_item_1>, <line_item_2>, ...
        """
        # Returns a dataframe with line items to a standardised label
        df = self.get_facts()
        if df.empty:
            return pd.DataFrame()

        # Only keep primary period facts
        df_primary = df[df['is_primary_period']].copy()
        if df_primary.empty:
            return pd.DataFrame()

        # Deduplicate: same (filing, line_item) may have multiple values; keep first
        group_cols = ['accn', 'filed', 'reference_period', 'form', 'fy', 'fp']
        df_deduped = df_primary.drop_duplicates(subset=group_cols + ['line_item'])

        pivot = df_deduped.pivot_table(
            index=group_cols,
            columns='line_item',
            values='value',
            aggfunc='first'
        ).reset_index()

        # Flatten column index
        pivot.columns.name = None
        pivot.columns = [str(c) for c in pivot.columns]

        return pivot

    def get_line_item_series(self, line_item: str) -> pd.DataFrame:
        """
        Get vintage-style time series for a specific line item across all filings.

        This output matches the BaseProvider.fetch_vintages() contract so it can
        be used directly by SeriesEngineV2:

            - date:             The observation period end date (reference_period)
            - realtime_start:   When the filing was made (filed date) = release date
            - realtime_end:     When the value was superseded (next filing for same period)
            - value:            The numeric value for this line item

        Parameters
        ----------
        line_item : str
            Standard line item name (e.g. "Total Revenue", "Net Income")

        Returns
        -------
        pd.DataFrame
            Vintage data for this line item, compatible with SeriesEngineV2.
        """
        df = self.get_facts()
        if df.empty or line_item not in df['line_item'].values:
            return pd.DataFrame(columns=['date', 'realtime_start', 'realtime_end', 'value'])

        # Filter to this line item + primary period only
        df_item = df[(df['line_item'] == line_item) & (df['is_primary_period'])].copy()
        if df_item.empty:
            return pd.DataFrame(columns=['date', 'realtime_start', 'realtime_end', 'value'])

        # Standardize column names per BaseProvider contract
        df_item['date'] = pd.to_datetime(df_item['reference_period']).dt.normalize()
        df_item['realtime_start'] = pd.to_datetime(df_item['filed']).dt.normalize()
        df_item['value'] = pd.to_numeric(df_item['value'], errors='coerce')

        # Sort for revision calculation
        df_item = df_item.sort_values(['date', 'realtime_start'])

        # Compute realtime_end: for each reference period, the next revision's start date
        # (i.e., when this value was superseded by a newer filing for same period)
        def _compute_realtime_end(group):
            group = group.sort_values('realtime_start')
            group['realtime_end'] = group['realtime_start'].shift(-1).fillna(pd.Timestamp.max.normalize())
            return group

        df_item = df_item.groupby('date', group_keys=False).apply(_compute_realtime_end)

        # Filter to ensure realtime_start < realtime_end
        df_item = df_item[df_item['realtime_start'] < df_item['realtime_end']]
        df_item = df_item[['date', 'realtime_start', 'realtime_end', 'value']].reset_index(drop=True)

        # 5. Cleaning dates into YYYY-MM-DD format
        date_cols = ['date', 'realtime_start', 'realtime_end']

        for col in date_cols:
            if col in df_item.columns:
                df_item[col] = pd.to_datetime(df_item[col]).dt.strftime('%Y-%m-%d')

        return df_item

    def get_facts_by_node_tree(self) -> pd.DataFrame:
        """
        Get financial facts for each filing by running the full nodetree logic.

        For each unique filing (grouped by filing date), this method:
        1. Collects all data points in that filing
        2. Loads them into the nodetree for taxonomy-aware extraction
        3. Extracts structured line items from the tree

        This is the most accurate method as it uses the full nodetree traversal
        logic from fundamentals/core.py, handling different taxonomies properly.

        Returns
        -------
        pd.DataFrame
            Columns: filed, accn, form, reference_period, line_item, concept, value, balance, tree_source
        """
        df_facts = self._df_facts.copy()
        df_filings = self._df_filings.copy()

        if df_facts.empty or not self.trees:
            return pd.DataFrame()

        # Standardize dates
        df_facts['filed'] = pd.to_datetime(df_facts['filed'])
        df_facts['end'] = pd.to_datetime(df_facts['end'])

        # Merge with filings to get form type and reference_period
        if 'accessionNumber' in df_filings.columns:
            sub_map = df_filings[['accessionNumber', 'reportDate', 'form']].rename(
                columns={'accessionNumber': 'accn', 'reportDate': 'reference_period'}
            )
            df_facts = df_facts.merge(sub_map, on='accn', how='left')
            df_facts['reference_period'] = pd.to_datetime(df_facts['reference_period'])

        results = []

        # Group by (filed, accn) to get each filing event
        for (filed_date, accn), group in df_facts.groupby(['filed', 'accn']):
            # Build the data dict: concept -> value
            sec_data_dict = dict(zip(group['concept'], group['val']))

            if len(sec_data_dict) < 2:
                continue  # Skip filings with too few data points

            form = group['form'].iloc[0] if 'form' in group.columns else ''
            ref_period = group['reference_period'].iloc[0] if 'reference_period' in group.columns else None

            # Run nodetree logic for each tree type (income_statement, balance_sheet, cash_flow)
            for tree_name, nodes in self.trees.items():
                nodes_copy = [n.copy() for n in nodes]
                tree = NodeTree(nodes_copy)
                tree.load_sec_data(sec_data_dict)
                tree.get_all_values()

                df_tree = tree.to_df()
                if df_tree is not None:
                    # Convert polars -> pandas if needed
                    if hasattr(df_tree, 'to_pandas'):
                        df_tree = df_tree.to_pandas()

                    for _, row in df_tree.iterrows():
                        results.append({
                            'filed': filed_date,
                            'accn': accn,
                            'form': form,
                            'reference_period': ref_period,
                            'line_item': row.get('yf', row.get('code', '')),
                            'concept': row.get('code', ''),
                            'value': row.get('value', 0),
                            'balance': row.get('balance', 0),
                            'tree_source': tree_name,
                        })

        if not results:
            return pd.DataFrame()

        result = pd.DataFrame(results)

        # Format dates
        result['filed'] = pd.to_datetime(result['filed']).dt.strftime('%Y-%m-%d')
        if 'reference_period' in result.columns:
            result['reference_period'] = pd.to_datetime(result['reference_period']).dt.strftime('%Y-%m-%d')

        return result.sort_values(['filed', 'tree_source', 'line_item']).reset_index(drop=True)


if __name__ == '__main__':
    test = EdgarDataset("ADM")
    filings = test.get_filings()
    facts = test.get_facts()
    facts_per_filing = test.get_facts_per_filing()
    line_item_series = test.get_line_item_series("Total Revenue")
    facts_by_tree = test.get_facts_by_node_tree()

    print("=== Facts (per filing, with line items) ===")
    if not facts.empty:
        print(facts.head(20).to_string(index=False))
        print(f"\n... ({len(facts)} rows)")
    else:
        print("(empty)")

    print("\n=== Facts Per Filing (pivoted) ===")
    if not facts_per_filing.empty:
        print(facts_per_filing.head(5).to_string(index=False))
        print(f"\n... ({len(facts_per_filing)} rows, {len(facts_per_filing.columns)} columns)")
    else:
        print("(empty)")

    print(f"\n=== Line Item Series: Total Revenue ===")
    if not line_item_series.empty:
        print(line_item_series.head(10).to_string(index=False))
        print(f"\n... ({len(line_item_series)} rows)")
    else:
        print("(empty)")

    print(f"\n=== Facts By Node Tree ===")
    if not facts_by_tree.empty:
        print(facts_by_tree.head(20).to_string(index=False))
        print(f"\n... ({len(facts_by_tree)} rows)")
    else:
        print("(empty)")