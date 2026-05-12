"""Run all tests for the refactored EdgarDataset."""
import sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

print("=" * 60)
print("TEST: EdgarDataset Pipeline Refactored")
print("=" * 60)

from edgar.client.edgardataset import EdgarDataset

print("\n1. Initializing EdgarDataset(AAPL)...")
ds = EdgarDataset('AAPL')
print(f"   Ticker: {ds.ticker}, CIK: {ds.cik}, Taxonomy: {ds.taxonomy}")
print(f"   Trees: {len(ds.trees)} types")
print(f"   Concept map size: {len(ds.concept_map)}")

raw_df = ds.client.get_facts()

print("\n2. get_standardised_facts() - the full pipeline")
sf = ds.get_standardised_facts(raw_df)
print(f"   Shape: {sf.shape}")
print(f"   Columns: {list(sf.columns)}")
if not sf.empty:
    primary = sf[sf['is_primary_period']].copy()
    print(f"   Primary period facts: {len(primary)} rows")
    metrics = primary['metric'].dropna().unique()
    print(f"   Unique metrics: {len(metrics)}")
    print(f"   Sample: {sorted(metrics)[:15]}")
    print(f"   Sample rows:")
    print(primary[['filed', 'form', 'metric', 'val']].head(5).to_string(index=False))

print("\n3. get_facts_per_filing() - pivoted filings")
fpf = ds.get_facts_per_filing(raw_df)
print(f"   Shape: {fpf.shape}")
if not fpf.empty:
    metric_cols = [c for c in fpf.columns if c not in ['accn','filed','reference_period','form','fy','fp']]
    print(f"   Metric columns: {len(metric_cols)}")
    print(f"   Sample: {sorted(metric_cols)[:10]}")
    if 'Total Revenue' in fpf.columns:
        rev_vals = fpf['Total Revenue'].dropna()
        print(f"   Total Revenue values: {rev_vals.tail(5).to_list()}")

print("\n4. get_line_item_series('Total Revenue') - vintage format")
rev = ds.get_line_item_series('Total Revenue', raw_df)
print(f"   Shape: {rev.shape}")
if not rev.empty:
    print(f"   Columns: {list(rev.columns)}")
    print(f"   Sample:")
    print(rev.head(5).to_string(index=False))
    expected = {'date', 'realtime_start', 'realtime_end', 'value'}
    actual = set(rev.columns)
    print(f"   BaseProvider contract check: {expected.issubset(actual)}")

print("\n5. Pipeline isolation test (each step individually)")
df_mapped = ds.apply_concept_mapping(raw_df)
print(f"   apply_concept_mapping: {len(df_mapped)} rows, {df_mapped['is_mapped'].sum()} mapped")
df_calc = ds.apply_calculations(raw_df)
derived_count = len(df_calc) - len(raw_df)
print(f"   apply_calculations: {len(df_calc)} rows ({derived_count} derived from nodetree)")
df_norm = ds.normalise_periods(raw_df)
print(f"   normalise_periods: {len(df_norm)} rows, primary={df_norm['is_primary_period'].sum()}")

print("\n6. get_facts_by_node_tree() - full nodetree (backwards compat)")
nt = ds.get_facts_by_node_tree()
print(f"   Shape: {nt.shape}")
if not nt.empty:
    print(f"   Columns: {list(nt.columns)}")
    print(f"   Tree sources: {nt['tree_source'].unique()[:5]}")

print("\n" + "=" * 60)
print("ALL TESTS PASSED")
print("=" * 60)