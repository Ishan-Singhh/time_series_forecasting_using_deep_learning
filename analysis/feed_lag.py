"""Latency of the vehicle-position feed (second-round review): how long after a GPS ping is measured
(VehiclePosition.timestamp) it first appears in a published feed snapshot (FeedHeader timestamp) and
in the archive's download (fetch_timestamp), for the Manhattan routes, on one weekday of each test
week. Read from the parquet.gtfsrt.io archive itself, which keeps every snapshot; the local copy
(fetch_rt.py) keeps one snapshot per ping.

    python analysis/feed_lag.py > analysis/feed_lag_manhattan.log
"""
from datetime import date

import numpy as np
import polars as pl

from bus_eta.fetch_rt import ROUTE_REGEX, feed_url

DAYS = [date(2026, 9, 2), date(2026, 9, 9), date(2026, 9, 16), date(2026, 9, 23), date(2026, 9, 30), date(2026, 10, 7)]

rows = []
for d in DAYS:
    lf = pl.scan_parquet(feed_url("vehicle_positions", d))
    cols = lf.collect_schema().names()
    extra = ["fetch_timestamp"] if "fetch_timestamp" in cols else []
    vp = (lf.filter(pl.col("route_id").str.contains(ROUTE_REGEX))
          .select("vehicle_id", "timestamp", "feed_timestamp", *extra).collect(engine="streaming"))
    first = vp.group_by("vehicle_id", "timestamp").agg(pl.col("feed_timestamp").min(), *[pl.col(c).min() for c in extra])
    lag = (first["feed_timestamp"].cast(pl.Int64) - first["timestamp"].cast(pl.Int64)).to_numpy()
    out = {"day": d.isoformat(), "pings": first.height, "feed_p50": np.median(lag), "feed_p90": np.percentile(lag, 90),
           "feed_p99": np.percentile(lag, 99), "feed_neg_share": float(np.mean(lag < 0))}
    if extra:
        ft = first["fetch_timestamp"].cast(pl.Int64)
        ft = ft // 1_000_000 if ft.median() > 1e12 else ft      # the archive stores the fetch time in microseconds
        fl = (ft - first["timestamp"].cast(pl.Int64)).to_numpy()
        out |= {"fetch_p50": np.median(fl), "fetch_p90": np.percentile(fl, 90)}
    gaps = first.sort("vehicle_id", "timestamp").with_columns(
        pl.col("timestamp").cast(pl.Int64).diff().over("vehicle_id").alias("g"))["g"].drop_nulls().to_numpy()
    gaps = gaps[gaps > 0]
    out |= {"gap_p50": np.median(gaps), "gap_gt30": float(np.mean(gaps > 30)), "gap_gt60": float(np.mean(gaps > 60)),
            "gap_gt90": float(np.mean(gaps > 90))}
    rows.append(out)
    print(out, flush=True)

res = pl.DataFrame(rows)
with pl.Config(tbl_cols=20, tbl_width_chars=250, float_precision=3):
    print(res)
print(f"pooled over days: feed lag median of daily medians {res['feed_p50'].median():.0f} s, "
      f"p90 {res['feed_p90'].median():.0f} s, p99 {res['feed_p99'].median():.0f} s")
