from __future__ import annotations
from datetime import datetime, timezone
import pandas as pd
from base_provider import BaseProvider


class TimeSeriesEngine:
    def __init__(self, provider: BaseProvider | None = None):
        self.provider = provider

    def _provider_or_raise(self, provider: BaseProvider | None) -> BaseProvider:
        p = provider or self.provider
        if p is None:
            raise ValueError("No provider supplied. Pass provider argument or initialize TimeSeriesEngine(provider=...).")
        return p

    def get_daily_index(
        self,
        series_id: str,
        start_date: str,
        label: str | None = None,
        provider: BaseProvider | None = None,
    ) -> pd.DataFrame:

        p = self._provider_or_raise(provider)
        df = p.fetch_vintages(series_id, start_date)

        # Standardize types
        df["realtime_start"] = pd.to_datetime(df["realtime_start"]).dt.normalize()
        df["realtime_end"] = pd.to_datetime(df["realtime_end"]).dt.normalize()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

        # Creating timelines
        timeline = pd.date_range(start=start_date, end=datetime.now(timezone.utc).strftime("%Y-%m-%d"), freq="D")
        col_name = label if label else series_id
        rows = []

        # Logic for iterating for each day and retrieving the valid value
        for as_of in timeline:
            mask = (df["realtime_start"] <= as_of) & (df["realtime_end"] >= as_of)
            valid = df[mask]
            if not valid.empty:
                latest = valid.sort_values("date", ascending=False).iloc[0]
                rows.append({"series_id": col_name,
                             "date": as_of,
                             "reference_period": latest["date"],
                             "value": latest["value"]})
            else:
                rows.append({"series_id": None,
                             "date": as_of,
                             "reference_period": None,
                             "value": None})

        df_daily = pd.DataFrame(rows)

        # Formatting date columns
        df_daily["date"] = df_daily["date"].dt.strftime("%Y-%m-%d")
        df_daily["reference_period"] = pd.to_datetime(df_daily["reference_period"]).dt.strftime("%Y-%m-%d")

        # Filtering dataframe for columns
        df_daily = df_daily[["series_id", "date", "reference_period", "value"]]

        return df_daily

    def get_release_events(
        self,
        series_id: str,
        start_date: str,
        first_release_only: bool = True,
        forecast_ids: list | None = None,
        labels: dict | None = None,
        provider: BaseProvider | None = None,
    ) -> pd.DataFrame:

        p = self._provider_or_raise(provider)
        labels = labels or {}

        df = p.fetch_vintages(series_id, start_date).sort_values(["date", "realtime_start"])

        # Standardize types
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["realtime_start"] = pd.to_datetime(df["realtime_start"]).dt.normalize()
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

        # Getting revision numbers
        df["revision_number"] = df.groupby("date").cumcount() + 1
        start_dt = pd.to_datetime(start_date).normalize()
        df_event = df[df["realtime_start"] >= start_dt].copy()

        # Filtering for only first release
        if first_release_only:
            df_event = df_event[df_event["revision_number"] == 1]

        # Renaming columns
        df_event = df_event.rename(columns={"realtime_start": "release_date", "date": "reference_period", "value": "actual_value"})

        # Relabeling columns if provided
        actual_label = labels.get(series_id, series_id)
        if not forecast_ids:
            df_event["series_id"] = actual_label
            return df_event[["release_date", "reference_period", "series_id", "actual_value", "revision_number"]]

        # --- Iterating through user provided forecast IDs
        rows = []

        for f_id in forecast_ids:
            f_hist = p.fetch_vintages(f_id, start_date)
            f_label = labels.get(f_id, f_id)

            for _, actual in df_event.iterrows():
                # Note the match inequality of one day before the release date so we ensure that it exists before the release date
                f_match = f_hist[(f_hist["date"] == actual["reference_period"]) & (f_hist["realtime_start"] < actual["release_date"])]
                latest_f = f_match.sort_values("realtime_start", ascending=False).iloc[0]["value"] if not f_match.empty else None
                rows.append(
                    {"series_id": actual_label,
                     "release_date": actual["release_date"],
                     "reference_period": actual["reference_period"],
                     "revision_number": actual["revision_number"],
                     "value": actual["actual_value"],
                     "forecast_source": f_label,
                     "forecast_value": latest_f,
                     "surprise": actual["actual_value"] - latest_f if latest_f is not None else None,
                    }
                )

        # Sorting the dataframe by release date and then by the forecast source
        result = pd.DataFrame(rows).sort_values(by=["release_date", "forecast_source"], ascending=[True, True])

        # Formatting columns nicely
        result["release_date"] = result["release_date"].dt.strftime("%Y-%m-%d")
        result["reference_period"] = result["reference_period"].dt.strftime("%Y-%m-%d")

        return result

    def get_growth_metrics(
        self,
        series_id: str,
        start_date: str,
        method: str = "pct_change",
        annualise: bool = False,
        first_release_only: bool = False,
        labels: dict | None = None,
        provider: BaseProvider | None = None,
    ) -> pd.DataFrame:

        p = self._provider_or_raise(provider)
        df_hist = p.fetch_vintages(series_id, start_date)

        df_events = self.get_release_events(
            series_id=series_id,
            start_date=start_date,
            first_release_only=first_release_only,
            provider=p,
        )

        if df_events.empty:
            return df_events

        df_events["release_date"] = pd.to_datetime(df_events["release_date"])
        df_events["reference_period"] = pd.to_datetime(df_events["reference_period"])

        labels = labels or {}
        series_label = labels.get(series_id, series_id)

        meta = p.fetch_metadata(series_id)
        offset = pd.DateOffset(years=1) if method == "yoy" else meta["offset"]
        periods_per_year = meta["periods_per_year"]

        rows = []

        for _, event in df_events.iterrows():
            prior_period = event["reference_period"] - offset
            prior_candidates = df_hist[
                (df_hist["date"] == prior_period)
                & (df_hist["realtime_start"] <= event["release_date"])
                & (df_hist["realtime_end"] >= event["release_date"])
            ]
            if prior_candidates.empty:
                continue

            prior = prior_candidates.sort_values("realtime_start", ascending=False).iloc[0]
            current_value = event["actual_value"]
            prior_value = prior["value"]

            # Growth rate logic
            if method == "diff":
                growth = current_value - prior_value
            else:
                growth = (current_value / prior_value) - 1
                if annualise:
                    growth = ((1 + growth) ** periods_per_year) - 1

            rows.append(
                {"series_id": series_label,
                 "release_date": event["release_date"],
                 "reference_period": event["reference_period"],
                 "revision_number": event["revision_number"],
                 "value": current_value,
                 "prior_reference_period": prior_period,
                 "prior_value": prior_value,
                 "growth": growth,
                }
            )

        df_growth = pd.DataFrame(rows)

        if df_growth.empty:
            return df_growth

        # Formatting and filtering
        df_growth = df_growth.sort_values(["release_date", "reference_period"])
        df_growth["release_date"] = df_growth["release_date"].dt.strftime("%Y-%m-%d")
        df_growth["reference_period"] = df_growth["reference_period"].dt.strftime("%Y-%m-%d")
        df_growth["prior_reference_period"] = df_growth["prior_reference_period"].dt.strftime("%Y-%m-%d")

        return df_growth

    def get_bulk_daily_series(
        self,
        series_ids: str | list[str],
        start_date: str,
        labels: dict | None = None,
        provider: BaseProvider | None = None,
    ) -> pd.DataFrame:

        p = self._provider_or_raise(provider)

        if isinstance(series_ids, str):
            series_ids = [series_ids]

        labels = labels or {}
        out = []

        for s_id in series_ids:
            out.append(self.get_daily_index(s_id, start_date, label=labels.get(s_id, s_id), provider=p))

        return pd.concat(out, axis=0).sort_values(["series_id", "date"])
