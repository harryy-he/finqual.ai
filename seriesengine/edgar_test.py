from __future__ import annotations
from seriesengine.fundamentals_engine import FundamentalsEngine


if __name__ == "__main__":
    engine = FundamentalsEngine(ticker="AMZN")

    # YF-style metric name
    metric = "Total Revenue"
    start_date = "2024-01-01"

    print("=" * 60)
    print("Fundamentals Engine - Edgar Tests")
    print("=" * 60)

    # Test .to_pit_series() on each method
    print("\n1. get_release_events() -> .to_pit_series()")
    print("-" * 40)
    df_release = engine.get_release_events(metric, start_date)
    pit_release = engine.get_release_events(metric, start_date).to_pit_series()
    print(pit_release.head(10).to_string(index=False))
    print(f"... ({len(pit_release)} rows)")

    print("\n2. get_growth() -> .to_pit_series()")
    print("-" * 40)
    df_growth = engine.get_growth(metric, start_date)
    pit_growth = engine.get_growth(metric, start_date).to_pit_series()
    print(pit_growth.head(10).to_string(index=False))
    print(f"... ({len(pit_growth)} rows)")

    print("\n3. get_revisions() -> .to_pit_series() (z_score)")
    print("-" * 40)
    df_revis = engine.get_revisions(metric, start_date)
    pit_revis = engine.get_revisions(metric, start_date).to_pit_series(value_col="revision_z_score")
    print(pit_revis.head(10).to_string(index=False))
    print(f"... ({len(pit_revis)} rows)")

    print("\n4. get_stats() -> .to_pit_series() (z_score)")
    print("-" * 40)
    df_stats = engine.get_stats(metric, start_date).to_pit_series(value_col="z_score")
    pit_stats = engine.get_stats(metric, start_date).to_pit_series(value_col="z_score")
    print(pit_stats.head(10).to_string(index=False))
    print(f"... ({len(pit_stats)} rows)")

    print("\n5. get_income_statement()")
    print("-" * 40)
    df_income = engine.get_income_statement(start_date)
    print(df_income.head(10).to_string(index=False))
    print(f"... ({len(df_income)} rows)")