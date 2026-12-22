"""What the predictions mean for a rider waiting 1-5 stops ahead (Urban Science revision).

A rider at stop k+h reads the prediction made when the bus left stop k. Signed error
e = prediction - arrival; e > 0 means the bus came earlier than predicted.

  missed>c     share of predictions with e > c (c = 0, 30, 60 s): a rider who reaches the stop
               at the predicted time finds that the bus arrived more than c seconds before
  gone         share where the bus had already left (departure observed before the predicted time)
  wait b       mean wait of a rider who reaches the stop b seconds before the predicted time (never
               before the prediction is made) and boards the first bus of the same route and
               direction still there: observed departure at or after the rider's arrival. If the
               predicted bus is gone, this is the wait for the next one. So predicting early
               is not free: it adds waiting. Capped at 60 min (share reported).

    BUS_ETA_EVAL_FRAC=1 python analysis/rider.py
    BUS_ETA_EVAL_FRAC=1 BUS_ETA_VARIANT=publish python analysis/rider.py
"""
import numpy as np
import polars as pl
from scipy.stats import wilcoxon

from bus_eta.config import INTERIM, VARIANT
from bus_eta.evaluate import load_common
from bus_eta.features import sample_files
from paired_paper_lib import seeds

TRIP = ["trip_id", "start_date"]
MODELS = {"ours": seeds("stgnn_mta_q"), "lgbm": ["lgbm_mta"], "mta": ["mta"], "mta_cal": ["mta_cal"]}
CAP = 3600.0
BUFFERS = (0, 60, 120)

cols = [c for v in MODELS.values() for c in v]
df = load_common(cols)
full = lambda c, lab: f"{lab} {100 * np.mean([(df[m] - df['y'] > c).mean() for m in MODELS[lab]]):.2f}%"  # noqa: E731
print(f"variant '{VARIANT}', rows {df.height:,}; all horizons, bus >60 s earlier than predicted: "
      + ", ".join(full(60, lab) for lab in MODELS))

df = df.filter(pl.col("h") <= 5)
iss = (pl.scan_parquet(sample_files("test")).select(TRIP + ["k", "t_issue", "direction_id"])
       .filter(pl.len().over("trip_id", "start_date", "k") == 1).collect())
arr = (pl.scan_parquet(str(INTERIM / "arrivals" / "*.parquet"))
       .filter(pl.col("start_date") >= "20260829")
       .select(TRIP + ["route_id", "direction_id", "stop_idx", "stop_id", "t_arr", "t_dep"]).collect())
df = (df.join(iss, on=TRIP + ["k"])
      .with_columns((pl.col("k").cast(pl.Int32) + pl.col("h").cast(pl.Int32)).alias("stop_idx"))
      .join(arr.with_columns(pl.col("stop_idx").cast(pl.Int32)).select(TRIP + ["stop_idx", "stop_id", pl.col("t_dep").alias("own_dep")]),
            on=TRIP + ["stop_idx"], how="left"))
print(f"rows with h <= 5: {df.height:,}; stop unknown {df['stop_id'].null_count():,}; no observed departure at the "
      f"target stop (waits leave these out) {df['own_dep'].null_count():,}")
buses = (arr.drop_nulls(["t_arr", "t_dep"]).select("route_id", "direction_id", "stop_id", pl.col("t_arr").alias("b_arr"),
                                                   pl.col("t_dep").alias("b_dep")).sort("b_dep"))

per_day = {}
for lab, ms in MODELS.items():
    parts = []
    for m in ms:
        e = pl.col(m) - pl.col("y")
        d = df.select("service_date", "h", "route_id", "direction_id", "stop_id", "t_issue", "own_dep", m, "y")
        agg = {"mae": e.abs(), "within60": (e.abs() <= 60) * 100.0, **{f"missed{c}": (e > c) * 100.0 for c in (0, 30, 60)},
               "late60": (e < -60) * 100.0,
               "gone": (pl.col("t_issue") + pl.col(m) > pl.col("own_dep")) * 100.0}
        for b in BUFFERS:
            d = (d.with_columns(pl.max_horizontal(pl.col("t_issue") + pl.col(m) - b, pl.col("t_issue")).alias("tau")).sort("tau")
                 .join_asof(buses, left_on="tau", right_on="b_dep", by=["route_id", "direction_id", "stop_id"],
                            strategy="forward", check_sortedness=False)
                 .with_columns(pl.when(pl.col("own_dep").is_null()).then(None)
                               .otherwise((pl.col("b_arr") - pl.col("tau")).clip(0, CAP).fill_null(CAP)).alias(f"wait{b}"))
                 .drop("b_arr", "b_dep", "tau"))
            agg[f"wait{b}"] = pl.col(f"wait{b}")
            agg[f"cap{b}"] = (pl.col(f"wait{b}") >= CAP) * 100.0
        parts.append(d.group_by("service_date", "h").agg(pl.len().alias("n"), *[v.mean().alias(k) for k, v in agg.items()])
                     .sort("h", "service_date"))
    per_day[lab] = parts
    names = [c for c in parts[0].columns if c not in ("service_date", "h", "n")]
    for hs in ([1], [2], [3], [4], [5], [1, 2, 3, 4, 5]):
        v = [np.mean([np.average(p.filter(pl.col("h").is_in(hs))[c].to_numpy(), weights=p.filter(pl.col("h").is_in(hs))["n"].to_numpy())
                      for p in parts]) for c in names]
        print(f"h={hs[0] if len(hs) == 1 else '1-5'} {lab:8s} " + " ".join(f"{c} {x:.2f}" for c, x in zip(names, v)), flush=True)

print("\npaired daily differences, ours minus other (mean, share of days lower, Wilcoxon p)")
for other in ("lgbm", "mta", "mta_cal"):
    for h in range(1, 6):
        out = []
        for c in ("mae", "within60", "missed0", "missed30", "missed60", "gone", "wait0", "wait60", "wait120"):
            a = np.mean([p.filter(pl.col("h") == h)[c].to_numpy() for p in per_day["ours"]], 0)
            b = per_day[other][0].filter(pl.col("h") == h)[c].to_numpy()
            out.append(f"{c} {np.mean(a - b):+.2f} ({np.mean(a < b):.0%}, {wilcoxon(a - b).pvalue:.2g})")
        print(f"h={h} vs {other}: " + "; ".join(out), flush=True)
