"""Is the feed's last published arrival_time an observation? Compare it with GPS-derived
arrival and departure times (Section 3.2). Days given on the command line."""
import sys
import polars as pl
K = ["trip_id", "start_date", "stop_sequence"]
for d in sys.argv[1:]:
    tu = (pl.scan_parquet(f"data/raw/rt/trip_updates/{d}.parquet")
          .sort("feed_timestamp").group_by(K).agg(pl.col("arrival_time").last().alias("feed_last")).collect())
    ar = pl.read_parquet(f"data/interim/arrivals/{d}.parquet").filter(pl.col("t_arr").is_not_null() & pl.col("t_dep").is_not_null())
    ar = ar.with_columns(pl.col("stop_sequence").cast(pl.UInt32)).join(tu, on=K, how="inner")
    da = (ar["feed_last"] - ar["t_arr"]).abs(); dd = (ar["feed_last"] - ar["t_dep"]).abs()
    print(f"{d}: stops {ar.height:,}  within 30 s of GPS arrival {100*(da<=30).mean():.1f}%  of GPS departure {100*(dd<=30).mean():.1f}%  "
          f"median (feed - arr) {(ar['feed_last']-ar['t_arr']).median():+.1f} s  median (feed - dep) {(ar['feed_last']-ar['t_dep']).median():+.1f} s", flush=True)
