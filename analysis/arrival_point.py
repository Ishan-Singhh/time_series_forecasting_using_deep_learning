"""Sensitivity of the MTA comparison to where a bus counts as "arrived" (Urban Science revision).

The paper's ground truth is the crossing of a point 10 m before the stop. MTA does not document
which point its predictions refer to, so here the crossing times are recomputed at 0, 10, 25 and
50 m before the stop from the same projected GPS tracks, and the saved predictions are scored
against each. No model is retrained: ours was trained on the 10 m times. Three forms are scored:

  as is        ours and published MTA, unchanged
  train fit    MTA with y ~ a_h + b_h * mta refitted per definition on the 5% training sample
               (the paper's calibrated MTA; the 10 m column reproduces it)
  August fit   both ours and MTA with the same per-horizon linear correction, refitted per
               definition on the same August (validation) rows

    BUS_ETA_EVAL_FRAC=1 python analysis/arrival_point.py build    # crossing times, all days
    BUS_ETA_EVAL_FRAC=1 python analysis/arrival_point.py          # scores
"""
import sys
from datetime import date

import numpy as np
import polars as pl
from scipy.stats import wilcoxon

from bus_eta import arrivals
from bus_eta.config import INTERIM, SPLITS, n_cpus
from bus_eta.evaluate import KEY, PREDS, load_common
from bus_eta.features import load, sample_files
from bus_eta.parallel import day_range, run_days, write_atomic
from bus_eta.samples import MAX_LABEL_GAP_S
from paired_paper_lib import BANDS, seeds

POINTS = (0, 10, 25, 50)          # metres before the stop
OUT = INTERIM / "arrivals_points"
TRIP = ["trip_id", "start_date"]
OURS = seeds("stgnn_mta_q")


def _run(d: date) -> str:
    out = OUT / f"{d.isoformat()}.parquet"
    if out.exists():
        return f"{d} exists"
    res = None
    for m in POINTS:
        arrivals.ARRIVE_BEFORE_M = float(m)
        df = arrivals.build_day(d, arrivals._STATIC)
        if df is None:
            return f"{d} no data"
        df = df.select(TRIP + ["vehicle_id", "stop_idx", pl.col("t_arr").alias(f"t{m}"), pl.col("arr_gap_s").alias(f"gap{m}"),
                               pl.col("arr_seen").alias(f"seen{m}")])
        k = TRIP + ["stop_idx"]
        res = df if res is None else res.join(df.drop("vehicle_id"), on=k, how="full", coalesce=True)
    write_atomic(res, out)
    return f"{d} {res.height:,} stops"


def points() -> pl.DataFrame:
    return (pl.read_parquet(OUT / "*.parquet").with_columns(pl.col("stop_idx").cast(pl.Int32))
            .rename({"vehicle_id": "veh"}))


def issues(split: str) -> pl.DataFrame:
    return (pl.scan_parquet(sample_files(split)).select(TRIP + ["k", "t_issue"])
            .filter(pl.len().over("trip_id", "start_date", "k") == 1).collect())


def attach(df: pl.DataFrame, split: str, pts: pl.DataFrame) -> pl.DataFrame:
    """y{m} = arrival at m metres before stop k+h, minus the issue time (null if not a valid target)."""
    df = (df.join(issues(split), on=TRIP + ["k"], how="inner")
          .with_columns((pl.col("k").cast(pl.Int32) + pl.col("h").cast(pl.Int32)).alias("stop_idx"))
          .join(pts.drop("veh"), on=TRIP + ["stop_idx"], how="left"))
    df = df.with_columns(pl.when((pl.col(f"gap{m}") <= MAX_LABEL_GAP_S) & (pl.col(f"seen{m}") > pl.col("t_issue")))
                         .then(pl.col(f"t{m}") - pl.col("t_issue")).alias(f"y{m}") for m in POINTS)
    return df.drop([f"{c}{m}" for c in ("t", "gap", "seen") for m in POINTS] + ["stop_idx", "t_issue"])


def fit(df: pl.DataFrame, x: str, m: int) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.zeros(21), np.ones(21)
    for h in range(1, 21):
        t = df.filter(pl.col("h") == h).drop_nulls([x, f"y{m}"])
        b[h], a[h] = np.polyfit(t[x].to_numpy(), t[f"y{m}"].to_numpy(), 1)
    return a, b


def main() -> None:
    pts = points()
    test = load_common(OURS + ["mta", "mta_cal"])
    n0 = test.height
    test = attach(test, "test", pts)
    same = test.filter((pl.col("y") - pl.col("y10")).abs() < 1e-6).height
    print(f"rows {n0:,}; with an issue time {test.height:,}; y at 10 m equals the paper's y on {same:,} ({same / n0:.4%})")
    train = attach(load("train", issue_frac=0.05, columns=KEY + ["mta"]).drop_nulls("mta"), "train", pts)
    # August: our saved validation predictions, and MTA on the same rows
    aug = None
    for m in OURS:
        p = pl.read_parquet(PREDS / "analysis" / f"{m}_val.parquet").select(KEY + [pl.col("pred").alias(m)])
        aug = p if aug is None else aug.join(p, on=KEY)
    vm = load("val", columns=KEY + ["mta"]).drop_nulls("mta")
    aug = attach(aug.with_columns(pl.col("k").cast(vm["k"].dtype), pl.col("h").cast(vm["h"].dtype)).join(vm, on=KEY), "val", pts)
    print(f"fit rows: train {train.height:,} (5%), August {aug.height:,}")
    print("valid targets per definition: " + ", ".join(f"{m} m {test[f'y{m}'].is_not_null().sum():,}" for m in POINTS))
    print("arrival at 10 m minus arrival at m (s), median / mean: " + ", ".join(
        f"{m} m {(test[f'y{m}'] - test['y10']).median():+.1f} / {(test[f'y{m}'] - test['y10']).mean():+.1f}" for m in POINTS))
    common = test.drop_nulls([f"y{m}" for m in POINTS])
    print(f"rows valid under all four definitions: {common.height:,} ({common.height / n0:.2%} of the main rows)\n")

    ho = common["h"].to_numpy().astype(int)
    day = common["service_date"].to_numpy()
    P = {c: common[c].to_numpy() for c in OURS + ["mta"]}
    tenm = test.drop_nulls("y10")
    print("10 m, all valid rows: ours %.2f | MTA %.2f | MTA calibrated (paper) %.2f" % (
        np.mean([np.abs(tenm[c] - tenm["y10"]).mean() for c in OURS]), np.abs(tenm["mta"] - tenm["y10"]).mean(),
        np.abs(tenm["mta_cal"] - tenm["y10"]).mean()))
    del test, tenm
    uday, di = np.unique(day, return_inverse=True)

    def dmae(err, sel):
        return np.bincount(di[sel], err[sel], len(uday)) / np.bincount(di[sel], minlength=len(uday))

    for m in POINTS:
        y = common[f"y{m}"].to_numpy()
        at, bt = fit(train, "mta", m)
        am, bm = fit(aug, "mta", m)
        err = {"mta": [np.abs(P["mta"] - y)], "mta_train": [np.abs(at[ho] + bt[ho] * P["mta"] - y)],
               "mta_aug": [np.abs(am[ho] + bm[ho] * P["mta"] - y)], "ours": [], "ours_aug": []}
        for c in OURS:
            a, b = fit(aug, c, m)
            err["ours"].append(np.abs(P[c] - y))
            err["ours_aug"].append(np.abs(a[ho] + b[ho] * P[c] - y))
        for bn, lo, hi in BANDS:
            sel = (ho >= lo) & (ho <= hi)
            v = {k: np.mean([e[sel].mean() for e in x]) for k, x in err.items()}
            line = f"{m:2d} m [{bn}] n={sel.sum():,} " + " ".join(f"{k} {x:.2f}" for k, x in v.items())
            for a, b in (("ours", "mta"), ("ours", "mta_train"), ("ours_aug", "mta_aug")):
                d = np.mean([dmae(e, sel) for e in err[a]], 0) - dmae(err[b][0], sel)
                line += f" | {a}-{b} {v[a] - v[b]:+.2f} better {np.mean(d < 0):.1%} of {len(d)}d p={wilcoxon(d).pvalue:.2g}"
            print(line, flush=True)
        # signed error of the uncorrected predictions
        print(f"{m:2d} m signed error (prediction - arrival), median: MTA {np.median(P['mta'] - y):+.2f}, "
              f"ours {np.mean([np.median(P[c] - y) for c in OURS]):+.2f}\n", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        OUT.mkdir(parents=True, exist_ok=True)
        run_days(_run, day_range(SPLITS["train"][0], SPLITS["test"][1]), n_cpus(), initializer=arrivals._init)
    else:
        main()
