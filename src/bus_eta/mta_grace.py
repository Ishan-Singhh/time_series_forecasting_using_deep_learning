"""Timing of the MTA comparison (revision): MTA's prediction taken later than the issue time.

The issue time t is the timestamp of the GPS position that revealed the departure, and the main
comparison uses MTA's latest prediction published at or before t, which MTA computed from an
earlier position. Here MTA gets a grace window: its latest prediction published by t + G, for
G = 30 and 60 s, still as a prediction of the arrival at stop k+h (pred = arrival - t, scored
against the same y). The availability rule is the main one (samples.MTA_MAX_STALE_S), evaluated
at t + G. Calibrated versions apply the main per-horizon correction (a_h + b_h * mta, fitted on
train; recovered here from mta / mta_cal).

Also written: `mta_causal`, MTA at t with a causal availability rule (the matched snapshot is at
most 60 s old) instead of the stop's last appearance in the day's feed, which can look ahead;
and per row the age of the matched snapshot and the delay until the trip's next MTA update.

    BUS_ETA_EVAL_FRAC=1 python -m bus_eta.mta_grace
    -> preds_full/analysis/{mta_g0,mta_g30,mta_g60,mta_cal_g30,mta_cal_g60,mta_causal}.parquet,
       preds_full/analysis/_mta_timing.parquet
"""
import argparse
from datetime import date

import polars as pl

from bus_eta.config import H, INTERIM, SPLITS, n_cpus
from bus_eta.evaluate import KEY, PREDS
from bus_eta.parallel import day_range, run_days, write_atomic
from bus_eta.samples import MTA_MAX_STALE_S, OUT as SAMPLES, TRIP, mta_predictions

GRACE = (0, 30, 60)
TMP = PREDS / "analysis" / "_mta_grace"
_ST = None


def _init():
    global _ST
    _ST = pl.read_parquet(INTERIM / "static" / "stop_times.parquet", columns=["trip_id", "stop_idx", "stop_sequence"])


def build_day(d: date) -> pl.DataFrame | None:
    f = SAMPLES / f"{d.isoformat()}.parquet"
    if not f.exists():
        return None
    issues = (pl.read_parquet(f, columns=TRIP + ["k", "t_issue"])
              .filter(pl.len().over("trip_id", "start_date", "k") == 1))   # as features.split_wide
    long = (issues.join(pl.DataFrame({"h": list(range(1, H + 1))}, schema={"h": pl.Int8}), how="cross")
            .with_columns((pl.col("k") + pl.col("h")).cast(pl.Int32).alias("stop_idx"))
            .join(_ST, on=["trip_id", "stop_idx"])
            .with_columns(pl.col("stop_sequence").cast(pl.Int32)))
    mta = mta_predictions(d, issues.select(TRIP).unique())
    if mta is None:
        return None
    out = long.select(KEY)
    for g in GRACE:
        j = (long.with_columns((pl.col("t_issue") + g).alias("_t")).sort("_t")
             .join_asof(mta, left_on="_t", right_on="mta_feed_ts", by=TRIP + ["stop_sequence"],
                        strategy="backward", check_sortedness=False))
        ok = pl.col("mta_last_seen") >= pl.col("_t") - MTA_MAX_STALE_S
        cols = [pl.when(ok).then(pl.col("mta_arrival") - pl.col("t_issue")).cast(pl.Float64).alias(f"mta_g{g}")]
        if g == 0:
            age = pl.col("t_issue") - pl.col("mta_feed_ts")
            cols += [pl.when(age <= MTA_MAX_STALE_S).then(pl.col("mta_arrival") - pl.col("t_issue"))
                     .cast(pl.Float64).alias("mta_causal"),
                     pl.when(ok).then(age).alias("mta_age_s")]
        out = out.join(j.select(KEY + cols), on=KEY, how="left")
    # delay from t to the trip's next MTA update (any stop): when MTA could first reflect the departure
    upd = mta.select(TRIP + ["mta_feed_ts"]).unique().sort("mta_feed_ts")
    nxt = (issues.sort("t_issue")
           .join_asof(upd, left_on="t_issue", right_on="mta_feed_ts", by=TRIP, strategy="forward",
                      allow_exact_matches=False, check_sortedness=False)
           .select(TRIP + ["k", (pl.col("mta_feed_ts") - pl.col("t_issue")).alias("mta_next_update_s")]))
    return out.join(nxt, on=TRIP + ["k"], how="left")


def _run(d: date) -> str:
    df = build_day(d)
    if df is None:
        return f"{d} no data"
    write_atomic(df, TMP / f"{d.isoformat()}.parquet")
    return f"{d} {df.height:,} rows"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=max(1, n_cpus() // 6))
    args = p.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    run_days(_run, day_range(*SPLITS["test"]), args.workers, initializer=_init)

    allr = pl.read_parquet(TMP / "*.parquet")
    # calibration of the main baseline: mta_cal = a_h + b_h * mta, recovered per horizon
    both = (pl.read_parquet(PREDS / "mta.parquet").rename({"pred": "m"})
            .join(pl.read_parquet(PREDS / "mta_cal.parquet").rename({"pred": "c"}), on=KEY).drop_nulls())
    dc, dm = pl.col("c") - pl.col("c").mean(), pl.col("m") - pl.col("m").mean()
    cal = (both.group_by("h")
           .agg(((dc * dm).sum() / (dm ** 2).sum()).alias("b"), pl.col("c").mean().alias("_c"),
                pl.col("m").mean().alias("_m"))
           .with_columns((pl.col("_c") - pl.col("b") * pl.col("_m")).alias("a")).select("h", "a", "b"))
    print(cal.sort("h"))
    allr = allr.join(cal.with_columns(pl.col("h").cast(allr["h"].dtype)), on="h", how="left")
    out = PREDS / "analysis"
    for g in GRACE:
        allr.select(KEY + [pl.col(f"mta_g{g}").alias("pred")]).write_parquet(out / f"mta_g{g}.parquet")
        if g:
            allr.select(KEY + [(pl.col("a") + pl.col("b") * pl.col(f"mta_g{g}")).alias("pred")]) \
                .write_parquet(out / f"mta_cal_g{g}.parquet")
    allr.select(KEY + [pl.col("mta_causal").alias("pred")]).write_parquet(out / "mta_causal.parquet")
    allr.select(KEY + ["mta_age_s", "mta_next_update_s"]).write_parquet(out / "_mta_timing.parquet")

    # mta_g0 must reproduce the main MTA baseline exactly
    chk = both.select(KEY + ["m"]).join(allr.select(KEY + ["mta_g0"]), on=KEY, how="left")
    bad = chk.filter((pl.col("mta_g0") - pl.col("m")).abs() > 1e-6).height + chk["mta_g0"].null_count()
    print(f"check: mta_g0 vs main mta on {chk.height:,} rows: {bad:,} differ")


if __name__ == "__main__":
    main()
