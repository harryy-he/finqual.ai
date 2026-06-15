from __future__ import annotations

import pandas as pd

from providers.insider_provider import InsiderProvider
from seriesengine.series_engine import SeriesEngine
from seriesengine.pit_frame import PITDataFrame


class InsiderEngine(SeriesEngine):
    """
    Subclass of SeriesEngine for SEC EDGAR Form 4 insider transaction data.

    Wraps InsiderProvider (backed by InsiderDataset) and exposes PIT-safe
    methods for flows, activity signals, and role-filtered views.

    PIT semantics
    -------------
    Unlike macro series (FRED), insider data has two natural timestamps:

        - filingDate  → realtime_start: when the information became public
        - Date        → reference_period: when the transaction actually occurred

    All engine methods respect this by treating filingDate as the observation
    release date. as_of_date filtering therefore freezes the universe to filings
    known before that date, not transactions that occurred before it.
    """

    def __init__(self, ticker: str, provider: InsiderProvider | None = None):
        self.ticker = ticker.upper()
        self._provider = provider or InsiderProvider(self.ticker)
        self._client = self._provider.client  # InsiderDataset instance
        super().__init__(provider=self._provider)

    # ------------------------------------------------------------------
    # Core data access
    # ------------------------------------------------------------------

    def get_transactions(
        self,
        start_date: str,
        as_of_date: str | None = None,
        role_filter: str | None = None,
        transaction_filter: list[str] | str | None = None,
    ) -> PITDataFrame:
        """
        Return raw insider transactions from a given start date.

        Parameters
        ----------
        start_date : str
            ISO date. Filters on filingDate >= start_date.
        as_of_date : str, optional
            Freeze the universe to filings known before this date.
            Useful for backtesting — avoids look-ahead bias.
        role_filter : str, optional
            Column name to filter on (e.g. 'CSuite', 'Officer', 'Director').
            Keeps only rows where that column is True.
        transaction_filter : list[str] or str, optional
            Transaction codes to keep (e.g. ['P', 'S']).

        Returns
        -------
        PITDataFrame
            Transaction-level data with pit_date_col='filingDate'.
        """
        df = self._provider.fetch_vintages(self.ticker, start_date)

        if df.empty:
            return PITDataFrame(pd.DataFrame(), pit_date_col="filingDate")

        df["filingDate"] = pd.to_datetime(df["filingDate"]).dt.normalize()
        df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()

        # PIT freeze: only filings known before as_of_date
        if as_of_date is not None:
            as_of_dt = pd.to_datetime(as_of_date).normalize()
            df = df[df["filingDate"] < as_of_dt].copy()

        # Role filter
        if role_filter is not None:
            if role_filter not in df.columns:
                raise ValueError(
                    f"role_filter '{role_filter}' not found. "
                    f"Available columns: {list(df.columns)}"
                )
            df = df[df[role_filter] == True].copy()

        # Transaction code filter
        if transaction_filter is not None:
            if isinstance(transaction_filter, str):
                transaction_filter = [transaction_filter]
            df = df[df["TransactionCode"].isin(transaction_filter)].copy()

        return PITDataFrame(df.reset_index(drop=True), pit_date_col="filingDate")

    # ------------------------------------------------------------------
    # Aggregated flow
    # ------------------------------------------------------------------

    def get_flow(
        self,
        start_date: str,
        as_of_date: str | None = None,
        role_filter: str | None = None,
        transaction_filter: list[str] | str | None = None,
        freq: str = "D",
    ) -> PITDataFrame:
        """
        Aggregate insider buying/selling into net flow per period.

        Produces a PIT-safe time series where each row represents net
        insider activity known as of filingDate, referencing the
        transaction Date as the reference period.

        Parameters
        ----------
        start_date : str
            ISO date. Filters on filingDate >= start_date.
        as_of_date : str, optional
            Freeze universe to filings known before this date.
        role_filter : str, optional
            Column to filter on ('CSuite', 'Officer', 'Director').
        transaction_filter : list[str] or str, optional
            Transaction codes to include.
        freq : str
            Pandas offset alias for resampling ('D', 'W', 'ME', 'QE').
            Default is daily ('D').

        Returns
        -------
        PITDataFrame
            Aggregated flow with pit_date_col='filingDate'.

            Columns:
                filingDate, reference_period, buy_shares, sell_shares,
                net_shares, net_value, n_transactions,
                csuite_activity, officer_activity, director_activity
        """
        pit = self.get_transactions(
            start_date, as_of_date, role_filter, transaction_filter
        )

        if pit.empty:
            return PITDataFrame(pd.DataFrame(), pit_date_col="filingDate")

        df = pit.copy()
        df["signed_shares"] = df["Shares"] * df["Direction"]
        df["signed_value"] = df["Shares"] * df["TransactionPrice"] * df["Direction"]
        df["buy_shares"] = df["Shares"].where(df["Direction"] > 0, 0)
        df["sell_shares"] = df["Shares"].where(df["Direction"] < 0, 0)

        # Resample if freq is not daily
        if freq != "D":
            df["Date"] = df["Date"].dt.to_period(freq).dt.to_timestamp()

        agg_cols = {
            "buy_shares": "sum",
            "sell_shares": "sum",
            "signed_shares": "sum",
            "signed_value": "sum",
            "Shares": "count",
            "filingDate": "first",
        }

        # Role activity columns — only include if present
        for role_col in ("CSuite", "Officer", "Director"):
            if role_col in df.columns:
                agg_cols[role_col] = "sum"

        df_agg = df.groupby("Date", as_index=False).agg(agg_cols)

        df_agg = df_agg.rename(columns={
            "Date": "reference_period",
            "signed_shares": "net_shares",
            "signed_value": "net_value",
            "Shares": "n_transactions",
            "CSuite": "csuite_activity",
            "Officer": "officer_activity",
            "Director": "director_activity",
        })

        df_agg = df_agg.sort_values("reference_period").reset_index(drop=True)

        # Format dates as strings for consistency with SeriesEngine
        df_agg["reference_period"] = pd.to_datetime(df_agg["reference_period"]).dt.strftime("%Y-%m-%d")
        df_agg["filingDate"] = pd.to_datetime(df_agg["filingDate"]).dt.strftime("%Y-%m-%d")

        return PITDataFrame(df_agg, pit_date_col="filingDate")

    # ------------------------------------------------------------------
    # Buy/sell pressure signal
    # ------------------------------------------------------------------

    def get_signal(
        self,
        start_date: str,
        as_of_date: str | None = None,
        role_filter: str | None = None,
        transaction_filter: list[str] | str | None = None,
        window: int = 63,
        freq: str = "D",
    ) -> PITDataFrame:
        """
        Compute a rolling buy/sell pressure signal from net insider flows.

        The signal is defined as the rolling z-score of net_shares, useful
        for identifying unusual accumulation or distribution periods.

        Parameters
        ----------
        start_date : str
            ISO date. Filters on filingDate >= start_date.
        as_of_date : str, optional
            Freeze universe to filings known before this date.
        role_filter : str, optional
            Column to filter on ('CSuite', 'Officer', 'Director').
        transaction_filter : list[str] or str, optional
            Transaction codes to include.
        window : int
            Rolling window in observations (default 63 ≈ 3 months of trading days).
        freq : str
            Aggregation frequency passed to get_flow().

        Returns
        -------
        PITDataFrame
            Flow data with additional signal columns:
            rolling_mean, rolling_std, z_score, percentile_rank.
        """
        # Buffer start date for rolling warmup
        buffered_start = self._buffered_start(start_date)
        requested_start = pd.to_datetime(start_date).normalize()

        df = self.get_flow(
            buffered_start, as_of_date, role_filter, transaction_filter, freq
        )

        if df.empty:
            return PITDataFrame(pd.DataFrame(), pit_date_col="filingDate")

        vals = pd.to_numeric(df["net_shares"], errors="coerce")
        rolling_mean = vals.rolling(window=window, min_periods=min(window, 2)).mean()
        rolling_std = vals.rolling(window=window, min_periods=min(window, 2)).std()

        df["rolling_mean"] = rolling_mean
        df["rolling_std"] = rolling_std
        df["z_score"] = (vals - rolling_mean) / rolling_std
        df["percentile_rank"] = vals.rank(pct=True) * 100

        # Filter back to requested start
        df = df[
            pd.to_datetime(df["filingDate"]) >= requested_start
        ].copy().reset_index(drop=True)

        return PITDataFrame(df, pit_date_col="filingDate")

    # ------------------------------------------------------------------
    # Convenience role-filtered views
    # ------------------------------------------------------------------

    def get_csuite_flow(
        self,
        start_date: str,
        as_of_date: str | None = None,
        transaction_filter: list[str] | str | None = None,
        freq: str = "D",
    ) -> PITDataFrame:
        """Net insider flow restricted to C-Suite executives."""
        return self.get_flow(
            start_date, as_of_date,
            role_filter="CSuite",
            transaction_filter=transaction_filter,
            freq=freq,
        )

    def get_director_flow(
        self,
        start_date: str,
        as_of_date: str | None = None,
        transaction_filter: list[str] | str | None = None,
        freq: str = "D",
    ) -> PITDataFrame:
        """Net insider flow restricted to board directors."""
        return self.get_flow(
            start_date, as_of_date,
            role_filter="Director",
            transaction_filter=transaction_filter,
            freq=freq,
        )

    def get_open_market_flow(
        self,
        start_date: str,
        as_of_date: str | None = None,
        role_filter: str | None = None,
        freq: str = "D",
    ) -> PITDataFrame:
        """
        Net flow restricted to open market purchases and sales only.

        Excludes grants, options exercises, and other non-discretionary
        transaction types — the most informative signal for intent.
        """
        return self.get_flow(
            start_date, as_of_date,
            role_filter=role_filter,
            transaction_filter=["P", "S"],
            freq=freq,
        )

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def get_metadata(self) -> dict:
        """Return structural metadata from the provider."""
        return self._provider.fetch_insider_metadata()


if __name__ == "__main__":
    engine = InsiderEngine(ticker="AAPL")
    start_date = "2024-01-01"

    print("=" * 60)
    print("Insider Engine Tests")
    print("=" * 60)

    print("\n1. get_transactions() — all filings")
    print("-" * 40)
    df_tx = engine.get_transactions(start_date)
    print(f"Rows: {len(df_tx)}")
    print(df_tx.head(3))

    print("\n2. get_transactions() — C-Suite only, open market")
    print("-" * 40)
    df_cs = engine.get_transactions(start_date, role_filter="CSuite", transaction_filter=["P", "S"])
    print(f"Rows: {len(df_cs)}")
    print(df_cs.head(3))

    print("\n3. get_flow() — daily aggregation")
    print("-" * 40)
    df_flow = engine.get_flow(start_date)
    print(f"Rows: {len(df_flow)}")
    print(df_flow.head(5))

    print("\n4. get_flow() — monthly aggregation")
    print("-" * 40)
    df_flow_m = engine.get_flow(start_date, freq="ME")
    print(df_flow_m.head(6))

    print("\n5. get_signal() — rolling z-score (63d)")
    print("-" * 40)
    df_sig = engine.get_signal(start_date, window=63)
    print(df_sig[["filingDate", "reference_period", "net_shares", "z_score"]].head(6))

    print("\n6. get_csuite_flow()")
    print("-" * 40)
    df_cs_flow = engine.get_csuite_flow(start_date)
    print(df_cs_flow.head(5))

    print("\n7. get_open_market_flow()")
    print("-" * 40)
    df_om = engine.get_open_market_flow(start_date)
    print(df_om.head(5))

    print("\n8. get_metadata()")
    print("-" * 40)
    print(engine.get_metadata())