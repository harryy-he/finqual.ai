import pandas as pd
import requests
import io
from edgarclient import EdgarClient

class EdgarDataset:
    """
    Interface for interacting with SEC EDGAR endpoints and standardized financial data.

    This class wraps SEC Company Facts, Submissions, and mapping utilities.
    It automatically extracts:
    - CIK metadata (CIK, ticker, name, exchange)
    - CompanyFacts financials
    - Taxonomy type (US-GAAP or IFRS)
    - Currency
    - DEI values
    - Sector
    - Latest 10-K year

    """
    def __init__(self, identifier: str):
        """
        Initialize SEC client and retrieve all company-level metadata and facts.

        Parameters
        ----------
        identifier : str or int
            Stock ticker (e.g., "AAPL") or raw CIK (e.g., "0000320193").
        """
        self.client = EdgarClient(identifier)

        self._df_filings = self.client.get_submissions()
        self._df_facts = self.client.get_facts()

    def get_filings(self):

        df_filings = self._df_filings.copy()

        # --- Cleaning datetimes

        date_cols = ['filingDate', 'reportDate', 'acceptanceDateTime']
        for col in date_cols:
            if col in df_filings.columns:
                df_filings[col] = pd.to_datetime(df_filings[col]).dt.strftime('%Y-%m-%d')

        return df_filings

    def get_facts(self):

        df_facts = self._df_facts.copy()
        df_filings = self._df_filings.copy()

        # --- Step 1: Prep & Classification ---
        df_facts['end'] = pd.to_datetime(df_facts['end'])
        df_facts['start'] = pd.to_datetime(df_facts['start'])
        df_facts['filed'] = pd.to_datetime(df_facts['filed'])

        df_facts['duration_days'] = (df_facts['end'] - df_facts['start']).dt.days.fillna(0)
        df_facts['period_type'] = pd.cut(
            df_facts['duration_days'],
            bins=[-1, 45, 135, 225, 320, 450],
            labels=['instant', 'quarterly', 'semi_annual', 'nine_month',
                    'annual']
        )

        # --- Merge submissions metadata

        # Adding an amendmend column
        df_filings['is_amendment'] = df_filings['form'].str.contains('/A', case=False, na=False)
        sub_meta = df_filings[['accessionNumber', 'reportDate', 'is_amendment']].rename(
            columns={'reportDate': 'reference_period'})
        sub_meta['reference_period'] = pd.to_datetime(sub_meta['reference_period'])
        df_facts = df_facts.merge(sub_meta, left_on='accn', right_on='accessionNumber', how='left')
        df_facts['is_derived'] = False

        # --- Step 2: Deriving standalone Q4 (Before Flagging) ---
        duration_metrics = df_facts[df_facts['period_type'] != 'instant']
        annuals = duration_metrics[duration_metrics['period_type'] == 'annual'].copy()
        ytd_9m = duration_metrics[duration_metrics['period_type'] == 'nine_month'].copy()

        q4_df = annuals.merge(
            ytd_9m[['concept', 'unit', 'fy', 'val', 'accn']],
            on=['concept', 'unit', 'fy'],
            suffixes=('_fy', '_q3ytd')
        )

        q4_df['val'] = q4_df['val_fy'] - q4_df['val_q3ytd']
        q4_df['fp'] = 'Q4'
        q4_df['period_type'] = 'quarterly'
        q4_df['duration_days'] = 90
        q4_df['start'] = q4_df['end'] - pd.Timedelta(days=90)
        q4_df['label'] = q4_df['label'] + " (Derived Q4)"
        q4_df['accn'] = q4_df['accn_fy']
        q4_df['is_derived'] = True  # Good to track this

        # Append Q4 rows back
        q4_rows = q4_df[df_facts.columns.intersection(q4_df.columns)]
        df_facts = pd.concat([df_facts, q4_rows], ignore_index=True)
        df_facts['is_derived'] = df_facts['is_derived'].fillna(False)

        # --- Step 3: Flag Primary Period (Now including the Derived Q4) ---

        mask_date = (df_facts['end'] - df_facts['reference_period']).dt.days.abs() <= 7

        mask_form = (
                ((df_facts['form'] == '10-Q') & (df_facts['period_type'] == 'quarterly')) |
                # Changed logic: 10-K can be annual OR quarterly (to catch derived Q4)
                ((df_facts['form'] == '10-K') & (df_facts['period_type'].isin(['annual', 'quarterly']))) |
                (df_facts['period_type'] == 'instant')
        )

        df_facts['is_primary_period'] = mask_date & mask_form

        # --- Step 4: Amendment Number ---

        df_facts['amendment_number'] = df_facts.groupby(['reference_period'])['accn'].transform(lambda x: x.factorize()[0])

        # --- Step 5: Final Cleanup ---
        date_cols = ['end', 'start', 'filed', 'reference_period']
        for col in date_cols:
            if col in df_facts.columns:
                df_facts[col] = pd.to_datetime(df_facts[col]).dt.strftime(
                    '%Y-%m-%d')

        df_facts = df_facts.sort_values(by='filed', ascending=False)

        # --- Reorder

        preferred_order = [
            # Identity
            'accn', 'filed', 'form', 'is_amendment', 'amendment_number',
            'fy', 'fp', 'reference_period',

            # Period Description
            'start', 'end', 'duration_days', 'period_type', 'frame',

            # The Value
            'concept', 'label', 'description', 'taxonomy', 'unit', 'val',

            # Flags
            'is_derived', 'is_primary_period'
        ]

        # Ensure all columns exist before reordering (prevents errors if a column is missing)
        existing_cols = [c for c in preferred_order if c in df_facts.columns]
        df_facts = df_facts[existing_cols]

        return df_facts


if __name__ == '__main__':

    test = EdgarDataset("ADM")
    filings = test.get_filings()
    facts = test.get_facts()

    test = EdgarDataset("ALMU")
    filings_almu = test.get_filings()
    facts_almu = test.get_facts()

    facts = facts[facts["concept"] == 'GeneralAndAdministrativeExpense']
    #facts = facts[facts["frame"] == 'CY2025Q1']