"""Second-round review analyses from saved predictions (Manhattan, full test; no training).

  dependence  principal paired comparisons with dependence-robust inference on the 41 daily MAE
              differences: lag-1 and lag-7 autocorrelation, circular block bootstrap 95% CI of the
              mean difference (block 7 days; 3, 5, 10 as sensitivity), a fixed-smoothing
              Diebold-Mariano test (Daniell / weighted-periodogram long-run variance with m = 3
              Fourier frequencies, t with 2m = 6 df; Coroneo & Iacone 2020), the sign test on the
              6 calendar-week means, and the Wilcoxon p used in the paper for comparison
  labels      sensitivity of the main comparisons to the GPS label quality: targets restricted to
              arrivals interpolated over a ping gap <= 30 / 45 / 60 / 90 s (90 s = all labels)
  coverage    90% interval coverage of the main model by horizon band x period of day and before /
              after the start of the school year, calibrated on the early-stopping sample (val)
              and on a disjoint late-August sample (cal; stgnn_data --cal)

    BUS_ETA_EVAL_FRAC=1 python analysis/revision3.py [section ...]
"""
import sys
from datetime import date

import numpy as np
import polars as pl
from scipy.stats import binomtest, t as student_t, wilcoxon

from bus_eta.config import EVAL_FRAC, INTERIM, SPLITS
from bus_eta.conformal import offsets
from bus_eta.evaluate import KEY, PREDS, load_common, unique_keys
from bus_eta.parallel import day_range
from paired_paper_lib import A, HO, seeds

assert EVAL_FRAC == 1.0, "run with BUS_ETA_EVAL_FRAC=1"
SECTIONS = sys.argv[1:] or ["dependence", "labels", "coverage"]
Q, ORIG, SEQ = seeds("stgnn_mta_q"), seeds("stgnn_mta"), seeds("seq_mta")
RNG = np.random.default_rng(0)
N_BOOT = 20_000


def head(s):
    print(f"\n===== {s}", flush=True)


def daily_mae(df, models):
    return (df.group_by("service_date")
            .agg(*[(pl.col(m) - pl.col("y")).abs().mean().alias(m) for m in models]).sort("service_date"))


def cbb_ci(d, block):
    """Circular block bootstrap 95% percentile interval of the mean."""
    n = len(d)
    k = int(np.ceil(n / block))
    starts = RNG.integers(0, n, size=(N_BOOT, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    means = d[idx.reshape(N_BOOT, -1)[:, :n]].mean(1)
    return np.percentile(means, [2.5, 97.5])


def dm_fixed_smoothing(d, m=3):
    """DM test with the Daniell (weighted periodogram) long-run variance over the first m Fourier
    frequencies; under the null sqrt(T) mean / sigma ~ t with 2m df (fixed-m asymptotics)."""
    n = len(d)
    x = d - d.mean()
    tt = np.arange(1, n + 1)
    per = [np.abs(np.sum(x * np.exp(-1j * 2 * np.pi * j * tt / n))) ** 2 / (2 * np.pi * n) for j in range(1, m + 1)]
    lrv = 2 * np.pi * np.mean(per)
    stat = np.sqrt(n) * d.mean() / np.sqrt(lrv)
    return stat, 2 * student_t.sf(abs(stat), 2 * m)


def acf(d, lag):
    x = d - d.mean()
    return float(np.sum(x[lag:] * x[:-lag]) / np.sum(x * x))


def report(label, days, d):
    w = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    wk = (pl.DataFrame({"date": days, "d": d}).with_columns(pl.col("date").dt.week().alias("wk"))
          .group_by("wk").agg(pl.col("d").mean()).sort("wk"))
    n_wk, wk_better = wk.height, int((wk["d"] < 0).sum())
    sign_wk = binomtest(wk_better, n_wk, 0.5).pvalue
    stat, p_dm = dm_fixed_smoothing(d)
    cis = {b: cbb_ci(d, b) for b in (3, 5, 7, 10)}
    print(f"{label}: mean d {d.mean():+.3f} s | better {np.mean(d < 0):.1%} of {len(d)}d | Wilcoxon p={w:.2g} | "
          f"acf1 {acf(d, 1):+.2f} acf7 {acf(d, 7):+.2f} | CBB95 (L=7) [{cis[7][0]:+.3f}, {cis[7][1]:+.3f}] | "
          f"L=3 [{cis[3][0]:+.3f}, {cis[3][1]:+.3f}] L=5 [{cis[5][0]:+.3f}, {cis[5][1]:+.3f}] "
          f"L=10 [{cis[10][0]:+.3f}, {cis[10][1]:+.3f}] | DM-fs t={stat:+.2f} p={p_dm:.2g} | "
          f"weeks better {wk_better}/{n_wk} sign p={sign_wk:.2g}", flush=True)


if "dependence" in SECTIONS:
    head("dependence: paired daily MAE differences (a - b < 0: a better), dependence-robust inference")
    comps = [("q vs mta", Q, ["mta"], 1, 20), ("q vs mta_cal", Q, ["mta_cal"], 1, 20),
             ("q vs no graph", Q, SEQ, 1, 20), ("L1 graph vs no graph (graph gain)", ORIG, SEQ, 1, 20),
             ("q vs gwnet", Q, seeds("gwnet_mta"), 1, 20), ("q vs gwnet_q", Q, seeds("gwnet_mta_q"), 1, 20),
             ("q vs L1 (quantile head)", Q, ORIG, 1, 20), ("q vs dcrnn", Q, seeds("dcrnn_mta"), 1, 20),
             ("q vs lgbm", Q, ["lgbm_mta"], 1, 20), ("q vs lgbm [h1]", Q, ["lgbm_mta"], 1, 1),
             ("hist_avg vs mta_cal", ["hist_avg"], ["mta_cal"], 1, 20),
             ("shared vs per-route graph (L1)", ORIG, A("stgnn_mta_routegraph"), 1, 20)]
    allm = list(dict.fromkeys([m for c in comps for m in c[1] + c[2]] + ["mta"]))
    df = load_common(allm)
    print(f"rows {df.height:,}")
    for label, a, b, lo, hi in comps:
        dd = daily_mae(df.filter(pl.col("h").is_between(lo, hi)), list(dict.fromkeys(a + b)))
        d = dd.select(a).to_numpy().mean(1) - dd.select(b).to_numpy().mean(1)
        report(label, dd["service_date"], d)
    del df
    cold = load_common(list(dict.fromkeys(A("stgnn_mta_v2ind_ho_abl") + A("seq_mta_ho_abl") + ["mta"])), HO)
    dd = daily_mae(cold, A("stgnn_mta_v2ind_ho_abl") + A("seq_mta_ho_abl"))
    report("cold: inductive vs no graph (held-out routes)", dd["service_date"],
           dd.select(A("stgnn_mta_v2ind_ho_abl")).to_numpy().mean(1) - dd.select(A("seq_mta_ho_abl")).to_numpy().mean(1))

if "labels" in SECTIONS:
    head("labels: main comparisons on targets whose arrival was interpolated over a ping gap <= G")
    start, end = SPLITS["test"]
    arr = pl.concat([pl.read_parquet(INTERIM / "arrivals" / f"{d.isoformat()}.parquet",
                                     columns=["trip_id", "start_date", "stop_idx", "arr_gap_s"])
                     for d in day_range(start, end) if (INTERIM / "arrivals" / f"{d.isoformat()}.parquet").exists()])
    arr = arr.unique(["trip_id", "start_date", "stop_idx"])
    models = Q + SEQ + ORIG + seeds("gwnet_mta") + ["lgbm_mta", "mta", "mta_cal"]
    df = load_common(models).with_columns((pl.col("k") + pl.col("h")).cast(pl.Int32).alias("stop_idx"))
    df = df.join(arr, on=["trip_id", "start_date", "stop_idx"], how="left")
    print(f"rows {df.height:,}; without a gap value {df['arr_gap_s'].null_count():,}; gap quantiles p50 "
          f"{df['arr_gap_s'].quantile(.5):.0f} p90 {df['arr_gap_s'].quantile(.9):.0f} p99 {df['arr_gap_s'].quantile(.99):.0f} s")
    groups = {"ours": Q, "no graph": SEQ, "L1 graph": ORIG, "gwnet": seeds("gwnet_mta"), "lgbm": ["lgbm_mta"],
              "mta": ["mta"], "mta_cal": ["mta_cal"]}
    for g in (30, 45, 60, 90):
        sub = df.filter(pl.col("arr_gap_s") <= g)
        lv = {k: np.mean([(sub[m] - sub["y"]).abs().mean() for m in v]) for k, v in groups.items()}
        print(f"gap <= {g} s: {sub.height:,} targets ({sub.height / df.height:.1%}); MAE "
              + " ".join(f"{k} {v:.2f}" for k, v in lv.items()), flush=True)
        dd = daily_mae(sub, list(dict.fromkeys(models)))
        for label, a, b in [("ours vs mta", Q, ["mta"]), ("ours vs mta_cal", Q, ["mta_cal"]),
                            ("graph gain (L1 vs no graph)", ORIG, SEQ), ("ours vs gwnet", Q, seeds("gwnet_mta")),
                            ("ours vs lgbm", Q, ["lgbm_mta"])]:
            d = dd.select(a).to_numpy().mean(1) - dd.select(b).to_numpy().mean(1)
            print(f"  [gap <= {g}] {label}: pooled d {lv[[k for k, v in groups.items() if v == a][0]] - lv[[k for k, v in groups.items() if v == b][0]]:+.3f}"
                  f" | daily d {d.mean():+.3f} better {np.mean(d < 0):.1%} p={wilcoxon(d).pvalue:.2g}", flush=True)

if "coverage" in SECTIONS:
    head("coverage: nominal 90% (q5, q95), main model, mean over seeds; conformal from val or from cal")
    truth = unique_keys(pl.read_parquet(PREDS / "_truth.parquet", columns=KEY + ["y", "tod_hour", "service_date"]))
    school = date(2026, 9, 10)
    rows = []
    for m in Q:
        val = unique_keys(pl.read_parquet(PREDS / "analysis" / f"{m}_val.parquet")).drop_nulls().filter(pl.col("y").is_not_nan())
        cal = unique_keys(pl.read_parquet(PREDS / "analysis" / f"{m}_cal.parquet")).drop_nulls().filter(pl.col("y").is_not_nan())
        print(f"{m}: val targets {val.height:,}, cal targets {cal.height:,}; overlap of keys "
              f"{val.join(cal, on=KEY, how='inner').height:,}")
        ov, oc = offsets(val, "q5", "q95", 0.1), offsets(cal, "q5", "q95", 0.1)
        print(f"  mean offset over h: val {np.mean(list(ov.values())):+.1f} s, cal {np.mean(list(oc.values())):+.1f} s")
        t = (unique_keys(pl.read_parquet(PREDS / f"{m}.parquet", columns=KEY + ["q5", "q95"])).join(truth, on=KEY)
             .with_columns(pl.col("h").replace_strict(ov, return_dtype=pl.Float64).alias("ov"),
                           pl.col("h").replace_strict(oc, return_dtype=pl.Float64).alias("oc")))
        hr = pl.col("tod_hour")
        t = t.with_columns(
            pl.when(pl.col("h") <= 5).then(pl.lit("h1-5")).when(pl.col("h") <= 10).then(pl.lit("h6-10"))
            .otherwise(pl.lit("h11-20")).alias("band"),
            pl.when(hr.is_between(7, 10, closed="left")).then(pl.lit("AM peak 7-10"))
            .when(hr.is_between(16, 19, closed="left")).then(pl.lit("PM peak 16-19")).otherwise(pl.lit("off-peak")).alias("period"),
            pl.when(pl.col("service_date") < school).then(pl.lit("before Sep 10")).otherwise(pl.lit("from Sep 10")).alias("term"),
            pl.col("y").is_between(pl.col("q5"), pl.col("q95")).alias("raw"),
            pl.col("y").is_between(pl.col("q5") - pl.col("ov"), pl.col("q95") + pl.col("ov")).alias("conf_val"),
            pl.col("y").is_between(pl.col("q5") - pl.col("oc"), pl.col("q95") + pl.col("oc")).alias("conf_cal"),
            (pl.col("q95") - pl.col("q5") + 2 * pl.col("ov")).alias("w_val"),
            (pl.col("q95") - pl.col("q5") + 2 * pl.col("oc")).alias("w_cal"))
        for by in ([], ["band"], ["period"], ["term"], ["band", "period"], ["band", "term"]):
            g = (t.group_by(by) if by else t.group_by(pl.lit("all").alias("all")))
            r = g.agg(pl.len().alias("n"), *[(100 * pl.col(c).mean()).alias(c) for c in ("raw", "conf_val", "conf_cal")],
                      pl.col("w_val").mean(), pl.col("w_cal").mean())
            rows.append(r.with_columns(pl.lit("+".join(by) or "all").alias("by"), pl.lit(m).alias("model"),
                                       pl.concat_str([pl.col(c).cast(pl.String) for c in (by or ["all"])], separator=" / ").alias("cell"))
                        .select("by", "cell", "model", "n", "raw", "conf_val", "conf_cal", "w_val", "w_cal"))
    res = (pl.concat(rows).group_by("by", "cell", maintain_order=True)
           .agg(pl.col("n").first(), pl.col("raw", "conf_val", "conf_cal", "w_val", "w_cal").mean()))
    with pl.Config(tbl_rows=100, tbl_width_chars=200, float_precision=1):
        print(res)
