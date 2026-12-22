"""The main comparison with and without the delay of the public feed (Urban Science revision).

"without": the paper's main setting, an event is known when the bus records it (data/processed).
"with":    an event is known when the feed first publishes it; all models retrained (data/publish).
Both are scored on the predictions (trip, stop, horizon) present in both, all days of the test
period, and again without the rows whose bus had in fact already arrived at the issue time (y <= 0,
not yet visible in the feed).

    BUS_ETA_EVAL_FRAC=1 python analysis/delay.py
"""
import os

import numpy as np
import polars as pl
from scipy.stats import wilcoxon

from bus_eta import evaluate
from bus_eta.config import ROOT, SCORE_TAG
from paired_paper_lib import BANDS, seeds

MODELS = {"ours": seeds("stgnn_mta_q"), "nograph": seeds("seq_mta"), "gwn": seeds("gwnet_mta"), "lgbm": ["lgbm_mta"],
          "hist": ["hist_avg"], "mta": ["mta"], "mta_cal": ["mta_cal"]}
for m in os.environ.get("DELAY_SKIP", "").split():  # models whose delayed predictions are not there yet
    MODELS.pop(m)
K = ["trip_id", "start_date", "k", "h"]


def errors(folder: str) -> pl.DataFrame:
    evaluate.PREDS = ROOT / folder / f"preds{SCORE_TAG}"
    df = evaluate.load_common([c for v in MODELS.values() for c in v])
    n = df.height
    out = df.select(*K, "service_date", "y", *[pl.mean_horizontal([(pl.col(c) - pl.col("y")).abs() for c in v]).cast(pl.Float32).alias(m)
                                               for m, v in MODELS.items()],
                    pl.mean_horizontal([(pl.col(c) - pl.col("y")).abs() <= 60 for c in MODELS["ours"]]).cast(pl.Float32).alias("w60_ours"),
                    ((pl.col("mta") - pl.col("y")).abs() <= 60).cast(pl.Float32).alias("w60_mta"),
                    (pl.col("mta") - pl.col("y")).cast(pl.Float32).alias("e_mta"))
    print(f"{folder}: {n:,} rows with every model; y <= 0 in {(df['y'] <= 0).sum():,} ({(df['y'] <= 0).mean():.3%}); "
          f"MAE " + ", ".join(f"{m} {out[m].mean():.2f}" for m in MODELS), flush=True)
    return out


a = errors("data/processed")
b = errors("data/publish/processed")
b = b.with_columns(pl.col(c).cast(a[c].dtype) for c in K)
df = a.join(b.drop("service_date"), on=K, how="inner", suffix="_d")
shift = df["y"] - df["y_d"]
print(f"\ncommon rows {df.height:,}: {df.height / a.height:.2%} of the rows without delay, {df.height / b.height:.2%} of those with")
print("issue time later with delay by (s): median %.1f, mean %.1f, 10%% %.1f, 90%% %.1f, max %.0f; below 0 in %.4f%%" % (
    shift.median(), shift.mean(), shift.quantile(0.1), shift.quantile(0.9), shift.max(), 100 * (shift < 0).mean()))


def table(df: pl.DataFrame, title: str) -> None:
    print(f"\n### {title}: {df.height:,} rows")
    for bn, lo, hi in BANDS:
        s = df.filter(pl.col("h").is_between(lo, hi))
        cols = [m + t for t in ("", "_d") for m in [*MODELS, "w60_ours", "w60_mta"]]
        lev = s.select(pl.col(cols).cast(pl.Float64).mean()).row(0, named=True)
        day = s.group_by("service_date").agg(pl.col(cols).cast(pl.Float64).mean()).sort("service_date")
        for t, lab in (("", "without"), ("_d", "with   ")):
            print(f"[{bn}] {lab} n={s.height:,} " + " ".join(f"{m} {lev[m + t]:.3f}" for m in MODELS)
                  + f" | within60 ours {100 * lev['w60_ours' + t]:.1f} mta {100 * lev['w60_mta' + t]:.1f}"
                  + f" | gain over mta {100 * (1 - lev['ours' + t] / lev['mta' + t]):.1f}%, mta_cal {100 * (1 - lev['ours' + t] / lev['mta_cal' + t]):.1f}%", flush=True)
            for other in [m for m in ("mta", "mta_cal", "lgbm", "nograph", "gwn") if m in MODELS]:
                d = (day["ours" + t] - day[other + t]).to_numpy()
                print(f"    ours-{other} {lev['ours' + t] - lev[other + t]:+.2f} better {np.mean(d < 0):.1%} of {len(d)}d p={wilcoxon(d).pvalue:.2g}")
        for m in ("ours", "lgbm", "mta", "mta_cal"):
            d = (day[m + "_d"] - day[m]).to_numpy()
            print(f"    delay effect {m} {lev[m + '_d'] - lev[m]:+.2f} lower {np.mean(d < 0):.1%} p={wilcoxon(d).pvalue:.2g}")
        d = ((day["ours_d"] - day["mta_d"]) - (day["ours"] - day["mta"])).to_numpy()
        print(f"    change of the lead over mta {np.mean(d):+.2f} smaller on {np.mean(d > 0):.1%} p={wilcoxon(d).pvalue:.2g}", flush=True)


table(df, "all common rows")
table(df.filter((pl.col("y") > 0) & (pl.col("y_d") > 0)), "bus not yet arrived in either setting")
