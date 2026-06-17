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
        Compute rolling buy/sell/net insider activity over a trailing window.

        Rather than collapsing activity into a single net figure, this
        produces three parallel series — rolling buys, rolling sells, and
        rolling net — over the trailing `window` observations. Buys and
        sells carry independent information: high buys AND high sells in
        the same window (high insider turnover / controversy) looks very
        different from low/low (quiet stock), even though both could net
        to a similar value. Each of the three series also gets its own
        z-score and percentile rank, computed independently.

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
            Flow data with rolling buy/sell/net columns:
                rolling_buys, rolling_sells, rolling_net,
                buys_z, sells_z, net_z,
                buys_pct, sells_pct, net_pct
        """
        # Buffer start date for rolling warmup
        buffered_start = self._buffered_start(start_date)
        requested_start = pd.to_datetime(start_date).normalize()

        df = self.get_flow(
            buffered_start, as_of_date, role_filter, transaction_filter, freq
        )

        if df.empty:
            return PITDataFrame(pd.DataFrame(), pit_date_col="filingDate")

        # Rolling stats MUST be computed in the order information became known
        # (filingDate), not reference_period order. A transaction reported late
        # can have an old reference_period but a recent filingDate; sorting by
        # reference_period would let it leak into an earlier point in the
        # rolling window than it was actually knowable as of that filingDate.
        df = df.sort_values(["filingDate", "reference_period"]).reset_index(drop=True)

        min_p = min(window, 2)

        for raw_col, roll_col in [
            ("buy_shares", "rolling_buys"),
            ("sell_shares", "rolling_sells"),
            ("net_shares", "rolling_net"),
        ]:
            vals = pd.to_numeric(df[raw_col], errors="coerce")
            rolling_sum = vals.rolling(window=window, min_periods=min_p).sum()
            df[roll_col] = rolling_sum

        # Z-score and percentile rank computed independently per series,
        # over the rolling sums themselves (i.e. "is this window's buy
        # activity unusual relative to recent history of buy windows").
        for prefix, roll_col in [
            ("buys", "rolling_buys"),
            ("sells", "rolling_sells"),
            ("net", "rolling_net"),
        ]:
            series = df[roll_col]
            roll_mean = series.rolling(window=window, min_periods=min_p).mean()
            roll_std = series.rolling(window=window, min_periods=min_p).std()
            df[f"{prefix}_z"] = (series - roll_mean) / roll_std
            df[f"{prefix}_pct"] = series.rank(pct=True) * 100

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
    # ML-ready daily panel
    # ------------------------------------------------------------------

    def get_daily_panel(
        self,
        start_date: str,
        end_date: str | None = None,
        as_of_date: str | None = None,
        role_filter: str | None = None,
        transaction_filter: list[str] | str | None = None,
        window: int = 63,
        calendar: pd.DatetimeIndex | list[str] | None = None,
        feature_cols: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Produce a dense, leakage-safe daily feature panel for ML.

        Each row is one calendar day; each column is a feature, expanded
        from sparse filing events using PITDataFrame.to_pit_series()
        (merge_asof, backward direction — only filingDate <= day is used).
        This is the method to call when joining insider features onto a
        price/returns panel for model training.

        Parameters
        ----------
        start_date : str
            Lower bound for the output panel (warmup is buffered internally
            so rolling features aren't NaN at the start).
        end_date : str, optional
            Upper bound for the output panel. Defaults to today.
        as_of_date : str, optional
            Global freeze — if set, no filing after this date feeds ANY row,
            simulating "what would have been knowable as of as_of_date".
        role_filter, transaction_filter : see get_flow()
        window : int
            Rolling window (in flow observations) used by get_signal().
        calendar : DatetimeIndex or list[str], optional
            If supplied, the panel is reindexed onto this exact set of
            dates (e.g. a trading calendar) instead of every calendar day.
            Reindexing is itself an as-of operation — no lookahead.
        feature_cols : list[str], optional
            Which signal columns to expand. Defaults to the rolling
            buy/sell/net series: ['rolling_buys', 'rolling_sells',
            'rolling_net', 'buys_z', 'sells_z', 'net_z'].

        Returns
        -------
        pd.DataFrame
            Columns: date, ticker, <feature_cols...>, days_since_last_filing.
            One row per day (or per `calendar` date). Values are
            forward-filled from the last known filing as of that day.
        """
        if feature_cols is None:
            feature_cols = ["rolling_buys", "rolling_sells", "rolling_net",
                             "buys_z", "sells_z", "net_z"]

        sig = self.get_signal(
            start_date, as_of_date, role_filter, transaction_filter, window
        )

        requested_start = pd.to_datetime(start_date).normalize()
        end_dt = pd.to_datetime(end_date).normalize() if end_date else None

        if sig.empty:
            idx = (
                pd.to_datetime(pd.Index(calendar)).normalize()
                if calendar is not None
                else pd.date_range(requested_start, end_dt or pd.Timestamp.now().normalize(), freq="D")
            )
            panel = pd.DataFrame({"date": idx})
            panel["ticker"] = self.ticker
            for col in feature_cols:
                panel[col] = pd.NA
            panel["days_since_last_filing"] = pd.NA
            return panel

        # Expand each feature column independently via the real
        # to_pit_series() (merge_asof, backward) then join on date.
        panels = []
        for col in feature_cols:
            if col not in sig.columns:
                continue
            expanded = sig.to_pit_series(
                value_col=col, fill=True, start_date=start_date, end_date=end_date
            )
            panels.append(expanded.set_index("date"))

        panel = pd.concat(panels, axis=1).reset_index() if panels else pd.DataFrame({"date": []})

        # days_since_last_filing: also computed via merge_asof so it's
        # PIT-consistent with the feature columns above.
        sig_dates = sig.copy()
        sig_dates["filingDate"] = pd.to_datetime(sig_dates["filingDate"])
        sig_dates = sig_dates.sort_values("filingDate")

        panel["date"] = pd.to_datetime(panel["date"])
        panel = pd.merge_asof(
            panel.sort_values("date"),
            sig_dates[["filingDate"]],
            left_on="date",
            right_on="filingDate",
            direction="backward",
        )
        panel["days_since_last_filing"] = (panel["date"] - panel["filingDate"]).dt.days
        panel = panel.drop(columns=["filingDate"])

        # Reindex onto an explicit calendar if supplied (e.g. trading days)
        if calendar is not None:
            cal = pd.to_datetime(pd.Index(calendar)).normalize().sort_values()
            panel = pd.merge_asof(
                pd.DataFrame({"date": cal}),
                panel.sort_values("date"),
                on="date",
                direction="backward",
            )

        panel["ticker"] = self.ticker
        panel = panel[panel["date"] >= requested_start]
        if end_dt is not None:
            panel = panel[panel["date"] <= end_dt]

        panel["date"] = panel["date"].dt.strftime("%Y-%m-%d")
        cols = ["date", "ticker"] + feature_cols + ["days_since_last_filing"]
        cols = [c for c in cols if c in panel.columns]
        return panel[cols].reset_index(drop=True)

    @staticmethod
    def get_panel(
        tickers: list[str],
        start_date: str,
        end_date: str | None = None,
        as_of_date: str | None = None,
        role_filter: str | None = None,
        transaction_filter: list[str] | str | None = None,
        window: int = 63,
        calendar: pd.DatetimeIndex | list[str] | None = None,
        feature_cols: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Batch get_daily_panel() across multiple tickers into one long panel.

        Failures for individual tickers are skipped with a warning rather
        than aborting the whole batch, since a single bad ticker shouldn't
        block panel construction for the rest of a universe.

        Returns
        -------
        pd.DataFrame
            Stacked panel with columns: date, ticker, <feature_cols...>,
            days_since_last_filing. One row per (ticker, date).
        """
        frames = []
        for ticker in tickers:
            try:
                engine = InsiderEngine(ticker=ticker)
                frames.append(engine.get_daily_panel(
                    start_date, end_date, as_of_date, role_filter,
                    transaction_filter, window, calendar, feature_cols,
                ))
            except Exception as e:
                print(f"[skip] {ticker}: {type(e).__name__}: {e}")

        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def get_metadata(self) -> dict:
        """Return structural metadata from the provider."""
        return self._provider.fetch_insider_metadata()


if __name__ == "__main__":
    engine = InsiderEngine(ticker="AAPL")
    start_date = "2025-12-31"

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
    df_flow_m = engine.get_flow(start_date, freq="M")
    print(df_flow_m.head(6))

    # print("\n5. get_signal() — rolling buys/sells/net (63-window)")
    # print("-" * 40)
    # df_sig = engine.get_signal(start_date, window=63)
    # print(df_sig[["filingDate", "reference_period", "rolling_buys",
    #               "rolling_sells", "rolling_net", "net_z"]].head(6))

    print("\n6. get_csuite_flow()")
    print("-" * 40)
    df_cs_flow = engine.get_csuite_flow(start_date)
    print(df_cs_flow.head(5))

    print("\n7. get_open_market_flow()")
    print("-" * 40)
    df_om = engine.get_open_market_flow(start_date)
    print(df_om.head(5))

    print("\n8. get_daily_panel() — single ticker, ML-ready")
    print("-" * 40)
    df_panel = engine.get_daily_panel(start_date, window=63)
    print(f"Rows: {len(df_panel)}")
    print(df_panel.head(5))
    print(df_panel.tail(5))

    print("\n9. get_panel() — multi-ticker batch")
    print("-" * 40)
    df_multi = InsiderEngine.get_panel(["AAPL", "MSFT"], start_date)
    print(f"Rows: {len(df_multi)}")
    print(df_multi.groupby("ticker").head(2))

    print("\n10. get_metadata()")
    print("-" * 40)
    print(engine.get_metadata())