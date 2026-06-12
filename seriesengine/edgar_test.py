from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path for imports
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from seriesengine.fundamentals_engine import FundamentalsEngine


if __name__ == "__main__":
    engine = FundamentalsEngine(ticker="AMZN")

    print("=" * 60)
    print("Fundamentals Engine - Edgar Tests")
    print("=" * 60)

    print("\n1. get_income()")
    print("-" * 40)
    df_income = engine.get_income("quarterly")
    print(df_income.head().to_string(index=False))
    print(f"... ({len(df_income)} rows)")

    print("\n2. get_balance_sheet()")
    print("-" * 40)
    df_bs = engine.get_balance_sheet("instant")
    print(df_bs.head().to_string(index=False))
    print(f"... ({len(df_bs)} rows)")

    print("\n3. get_cashflow()")
    print("-" * 40)
    df_cf = engine.get_cashflow("quarterly")
    print(df_cf.head().to_string(index=False))
    print(f"... ({len(df_cf)} rows)")

    print("\n4. get_release_events() -> .to_pit_series()")
    print("-" * 40)
    metric = "Total Revenue"
    start_date = "2024-01-01"
    df_release = engine.get_release_events(metric, start_date)
    pit_release = engine.get_release_events(metric, start_date).to_pit_series()
    print(pit_release.head(10).to_string(index=False))
    print(f"... ({len(pit_release)} rows)")

    print("\n5. get_growth() -> .to_pit_series()")
    print("-" * 40)
    df_growth = engine.get_growth(metric, start_date)
    pit_growth = engine.get_growth(metric, start_date).to_pit_series()
    print(pit_growth.head(10).to_string(index=False))
    print(f"... ({len(pit_growth)} rows)")