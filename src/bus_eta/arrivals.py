"""Observed stop arrival/departure times from vehicle positions (the ground truth).

For each trip instance (trip_id, start_date) the GPS track of its main vehicle is projected
onto the trip's shape (bus_eta.geo.project_track), made non-decreasing, and the times the
bus crossed each stop are linearly interpolated between the two bracketing pings:

  t_arr  crossing of (stop distance - ARRIVE_BEFORE_M)
  t_dep  crossing of (stop distance + DEPART_AFTER_M)

arr_gap_s / dep_gap_s are the time gaps between the bracketing pings, i.e. how much
interpolation the label involved; downstream code filters on them. arr_seen / dep_seen are
the timestamps of the ping that revealed each crossing: the earliest moment a real-time
system could know about it, which is what causal features and issue times must use. With
BUS_ETA_VARIANT=publish they are the time that ping was first *published* in the feed (a median
13 s later); crossing times and gaps still come from the GPS timestamps.

Output: data/interim/arrivals/<YYYY-MM-DD>.parquet, keyed by service date. The RT archive is split into UTC days, and a service day runs from ~04:00 UTC
on d to ~08:00 UTC on d+1, so day d reads the archive files of d and d+1 and keeps the trips
that started on d. Each trip instance is therefore built once, from its whole track; keying
by archive file instead cut every trip running at 00:00 UTC (20:00 EDT) in two.

    python -m bus_eta.arrivals --start 2026-03-01 --end 2026-10-11 --workers 40
"""
import argparse
import os
from datetime import date, timedelta

import numpy as np
import polars as pl
from numba import njit

from bus_eta.config import INTERIM, RAW_RT, TIMEZONE, VARIANT, n_cpus
from bus_eta.geo import project_track, to_xy
from bus_eta.parallel import day_range, run_days, write_atomic

STATIC = INTERIM / "static"
OUT = INTERIM / "arrivals"

ARRIVE_BEFORE_M = 10.0
DEPART_AFTER_M = 15.0
MAX_LATERAL_M = 75.0     # GPS ping further than this from the route is discarded
MAX_SPEED_MPS = 25.0     # ~56 mph: bounds forward jumps between consecutive pings
ANCHOR_BACK_M = 100.0
MIN_PINGS = 5


@njit(cache=True)
def crossing_times(t, d, thresholds):
    """First time a non-decreasing track d(t) reaches each threshold.

    Returns (interpolated crossing time, gap between the bracketing pings, time of the ping
    that revealed the crossing). Thresholds the track never brackets (already past at the
    first ping, or never reached) get nan.
    """
    m = len(thresholds)
    out_t = np.full(m, np.nan)
    out_gap = np.full(m, np.nan)
    out_seen = np.full(m, np.nan)
    j = 0
    for k in range(m):
        thr = thresholds[k]
        while j < len(d) and d[j] < thr:
            j += 1
        if j == len(d):
            break
        if j == 0:
            continue
        d0, d1 = d[j - 1], d[j]
        t0, t1 = t[j - 1], t[j]
        frac = (thr - d0) / (d1 - d0) if d1 > d0 else 1.0
        out_t[k] = t0 + frac * (t1 - t0)
        out_gap[k] = t1 - t0
        out_seen[k] = t1
    return out_t, out_gap, out_seen


def publication_times(seen, t, pub):
    """Publication time of the pings with timestamps `seen` (nan stays nan), for a track with ping
    times t and publication times pub. Running maximum: a crossing also needs the pings before it."""
    pub = np.maximum.accumulate(np.maximum(pub, t))   # the two clocks differ by up to 2 s
    out = np.full(len(seen), np.nan)
    ok = ~np.isnan(seen)
    out[ok] = pub[np.searchsorted(t, seen[ok])]
    return out


def load_static():
    trips = pl.read_parquet(STATIC / "trips.parquet")
    stop_times = pl.read_parquet(STATIC / "stop_times.parquet")
    shapes = pl.read_parquet(STATIC / "shapes.parquet")
    geom = {
        (p, s): (g["x"].to_numpy(), g["y"].to_numpy(), g["cum_m"].to_numpy())
        for (p, s), g in shapes.group_by("pick", "shape_id")
    }
    return trips, stop_times, geom


def build_day(d: date, static) -> pl.DataFrame | None:
    trips, stop_times, geom = static
    vp_paths = [p for p in (RAW_RT / "vehicle_positions" / f"{x.isoformat()}.parquet" for x in (d, d + timedelta(days=1)))
                if p.exists()]
    if not vp_paths:
        return None

    vp = (
        pl.read_parquet(vp_paths, columns=["trip_id", "start_date", "vehicle_id", "timestamp",
                                           "latitude", "longitude", "stop_id", "feed_timestamp"])
        .filter(pl.col("start_date").is_in([(d - timedelta(days=1)).strftime("%Y%m%d"), d.strftime("%Y%m%d")]))
        .drop_nulls(["trip_id", "start_date", "latitude", "longitude", "timestamp"])
        .with_columns(pl.col("feed_timestamp").min().over("vehicle_id", "timestamp"))
        .unique(["vehicle_id", "timestamp"], keep="first")  # the two files may repeat a ping at the seam
        .join(trips.select("pick", "trip_id", "shape_id", "pattern_id"), on="trip_id", how="inner")
    )
    # The feed's start_date is not always the service date: on 2026-03-08 (the DST change) MTA
    # published every Sunday trip with start_date 20260307. Use the date implied by the trip's
    # first ping and its scheduled first departure (nearest local noon - 12 h, so robust to
    # delays < 12 h and to DST) and keep the trips of d. start_date stays the feed's key, which
    # is what TripUpdates use.
    first_dep = stop_times.filter(pl.col("stop_idx") == 0).unique("trip_id").select("trip_id", "sched_dep_s")
    svc = (
        vp.group_by("trip_id", "start_date").agg(pl.col("timestamp").min().cast(pl.Int64).alias("_t0"))
        .join(first_dep, on="trip_id")
        .with_columns(pl.from_epoch(pl.col("_t0") - pl.col("sched_dep_s") + 43200, time_unit="s")
                      .dt.replace_time_zone("UTC").dt.convert_time_zone(TIMEZONE).dt.date().alias("service_date"))
        .filter(pl.col("service_date") == d)
        .select("trip_id", "start_date", "service_date")
    )
    vp = vp.join(svc.select("trip_id", "start_date"), on=["trip_id", "start_date"])
    # One vehicle per trip instance: the one that reported it most.
    main_vehicle = (
        vp.group_by("trip_id", "start_date", "vehicle_id").len()
        .sort("len", descending=True).unique(["trip_id", "start_date"], keep="first")
        .filter(pl.col("len") >= MIN_PINGS).drop("len")
    )
    vp = vp.join(main_vehicle, on=["trip_id", "start_date", "vehicle_id"], how="inner")

    # Anchor window from the feed's next-stop field: between the previous stop and the next one.
    pattern_stops = stop_times.select("pick", "trip_id", "stop_idx", "stop_id", "dist_m")
    anchors = (
        pattern_stops.sort("pick", "trip_id", "stop_idx")
        .with_columns(pl.col("dist_m").shift(1).over("pick", "trip_id").fill_null(0.0).alias("prev_dist_m"))
        .group_by("pick", "trip_id", "stop_id").agg(pl.col("prev_dist_m").min(), pl.col("dist_m").min())
        .select("pick", "trip_id", "stop_id",
                (pl.col("prev_dist_m") - ANCHOR_BACK_M).alias("a_lo"), (pl.col("dist_m") + 50.0).alias("a_hi"))
    )
    vp = vp.join(anchors, on=["pick", "trip_id", "stop_id"], how="left").sort("trip_id", "start_date", "timestamp")
    x, y = to_xy(vp["latitude"].to_numpy(), vp["longitude"].to_numpy())
    vp = vp.with_columns(pl.Series("x", x), pl.Series("y", y))

    st_by_trip = {k[0]: g for k, g in pattern_stops.join(
        vp.select("trip_id").unique(), on="trip_id").sort("stop_idx").partition_by("trip_id", as_dict=True).items()}

    parts = []
    for (trip_id, start_date), g in vp.group_by("trip_id", "start_date", maintain_order=True):
        pick, shape_id = g["pick"][0], g["shape_id"][0]
        xs, ys, cum = geom[(pick, shape_id)]
        t = g["timestamp"].to_numpy().astype(np.float64)
        dist, _ = project_track(g["x"].to_numpy(), g["y"].to_numpy(), t,
                                g["a_lo"].fill_null(np.nan).to_numpy(), g["a_hi"].fill_null(np.nan).to_numpy(),
                                xs, ys, cum, MAX_LATERAL_M, MAX_SPEED_MPS)
        ok = ~np.isnan(dist)
        if ok.sum() < MIN_PINGS:
            continue
        t_ok, d_ok = t[ok], np.maximum.accumulate(dist[ok])
        stops = st_by_trip[trip_id]
        sd = stops["dist_m"].to_numpy()
        t_arr, arr_gap, arr_seen = crossing_times(t_ok, d_ok, sd - ARRIVE_BEFORE_M)
        t_dep, dep_gap, dep_seen = crossing_times(t_ok, d_ok, sd + DEPART_AFTER_M)
        if VARIANT == "publish":
            pub = g["feed_timestamp"].to_numpy().astype(np.float64)[ok]
            arr_seen, dep_seen = (publication_times(s, t_ok, pub) for s in (arr_seen, dep_seen))
        parts.append(stops.select("stop_idx", "stop_id", "dist_m").with_columns(
            pl.lit(trip_id).alias("trip_id"), pl.lit(start_date).alias("start_date"),
            pl.Series("t_arr", t_arr), pl.Series("arr_gap_s", arr_gap), pl.Series("arr_seen", arr_seen),
            pl.Series("t_dep", t_dep), pl.Series("dep_gap_s", dep_gap), pl.Series("dep_seen", dep_seen)))
    if not parts:
        return None

    arr = pl.concat(parts).filter(pl.col("t_arr").is_not_null() | pl.col("t_dep").is_not_null())
    arr = arr.with_columns(pl.col(c).fill_nan(None) for c in ["t_arr", "arr_gap_s", "arr_seen", "t_dep", "dep_gap_s", "dep_seen"])
    # Attach trip metadata and the schedule (as epoch seconds) for convenience downstream.
    arr = (
        arr.join(trips.select("pick", "trip_id", "route_id", "direction_id", "pattern_id", "block_id"), on="trip_id")
        .join(stop_times.select("trip_id", "stop_idx", "stop_sequence", "sched_arr_s", "sched_dep_s"),
              on=["trip_id", "stop_idx"])
        .join(main_vehicle, on=["trip_id", "start_date"])
        .join(svc, on=["trip_id", "start_date"])
        # GTFS times count from "noon minus 12 h", which is local midnight except on DST days
        .with_columns(
            ((pl.col("service_date").cast(pl.Datetime("us")) + pl.duration(hours=12)).dt.replace_time_zone(TIMEZONE)
             .dt.epoch("s") - 43200).alias("_midnight"))
        .with_columns((pl.col("_midnight") + pl.col("sched_arr_s")).alias("sched_arr"),
                      (pl.col("_midnight") + pl.col("sched_dep_s")).alias("sched_dep"))
        .drop("_midnight", "sched_arr_s", "sched_dep_s")
    )
    return arr.select(
        "pick", "trip_id", "start_date", "service_date", "route_id", "direction_id", "pattern_id", "block_id",
        "vehicle_id", "stop_idx", "stop_sequence", "stop_id", "dist_m",
        "sched_arr", "t_arr", "arr_gap_s", "arr_seen", "sched_dep", "t_dep", "dep_gap_s", "dep_seen",
    ).sort("trip_id", "start_date", "stop_idx")


_STATIC = None


def _init():
    global _STATIC
    _STATIC = load_static()


# set by --force in main(); an env var so the spawned day workers see it too
FORCE = os.environ.get("BUS_ETA_FORCE") == "1"


def _run(d: date) -> str:
    out = OUT / f"{d.isoformat()}.parquet"
    if out.exists() and not FORCE:
        return f"{d} exists"
    df = build_day(d, _STATIC)
    if df is None:
        return f"{d} no data"
    write_atomic(df, out)
    t = df.select("trip_id", "start_date", "service_date").unique()
    moved = t.filter(pl.col("start_date") != pl.col("service_date").dt.strftime("%Y%m%d")).height
    return f"{d} {df.height:,} stop events, {t.height:,} trips ({moved:,} with a feed start_date that isn't the service date)"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=date.fromisoformat, required=True)
    p.add_argument("--end", type=date.fromisoformat, required=True)
    p.add_argument("--workers", type=int, default=n_cpus())
    p.add_argument("--force", action="store_true", help="rebuild days whose output already exists")
    args = p.parse_args()
    if args.force:
        os.environ["BUS_ETA_FORCE"] = "1"
    run_days(_run, day_range(args.start, args.end), args.workers, initializer=_init)


if __name__ == "__main__":
    main()
