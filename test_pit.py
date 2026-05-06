import polars as pl
from finqual import Finqual

print("Script started...")

f = Finqual('AAPL')
print(f"Initialized. Ticker: {f.ticker}")

try:
    filings = f.get_filings('2024-01-01', '2025-01-01', ['10-K'])
    print(f"Filings shape: {filings.shape}")
    print(f"Filings columns: {filings.columns}")
    print(filings)
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

print("Script done!")