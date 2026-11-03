"""Revision analyses from saved predictions (Manhattan, full test; no training).

  timing    MTA with a grace window of 30 / 60 s after the issue time (bus_eta.mta_grace)
  grace_excl  the same, without targets that arrive within the grace window
  flag      MTA availability look-ahead on all test days; comparisons on the causal-flag rows
  nomta     the graph model without MTA input, against the operator
  routes    held-out routes one by one (cold start)
  sign      early / late shares and signed errors (e = prediction - observed; e > 0: the bus
            arrives earlier than predicted)
  excluded  rows without an MTA prediction, which the main table leaves out
  seeds     close comparisons seed by seed
  holm      Holm correction over every paired test in the verification logs
  quantile  crossing of the predicted quantiles
  coverage  90% interval coverage by hour and route type, raw and conformal
  segments  per-segment graph gain with a day-bootstrap interval
  labels    stop visits without a GPS label, by route, hour, alert and position in the trip

    BUS_ETA_EVAL_FRAC=1 python analysis/revision_cpu.py [section ...]
"""
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import wilcoxon

from bus_eta.config import EVAL_FRAC, INTERIM, SPLITS, TIMEZONE
from bus_eta.conformal import offsets
from bus_eta.evaluate import KEY, PREDS, load_common, unique_keys
from bus_eta.parallel import day_range
from paired_paper_lib import A, BANDS, HO, run, seeds

assert EVAL_FRAC == 1.0, "run with BUS_ETA_EVAL_FRAC=1"
VERIFY = Path(__file__).parent
M = seeds("stgnn_mta_q")
SECTIONS = sys.argv[1:] or ["timing", "flag", "nomta", "routes", "sign", "excluded", "seeds", "holm",
                            "quantile", "coverage", "segments", "labels"]


def head(s):
    print(f"\n===== {s}", flush=True)


def pooled(df, ms):
    """Seed-averaged pooled MAE of a list of seed columns."""
    return float(np.mean([(df[m] - df["y"]).abs().mean() for m in ms]))


def daily(df, a, b):
    """Daily MAE difference a - b (seed-averaged): mean, share of days a is better, Wilcoxon p."""
    d = df.group_by("service_date").agg(*[(pl.col(m) - pl.col("y")).abs().mean().alias(m) for m in a + b])
    diff = d.select(a).to_numpy().mean(1) - d.select(b).to_numpy().mean(1)
    p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    return diff.mean(), np.mean(diff < 0), p, len(diff)


if "timing" in SECTIONS:
    head("timing: MTA's latest prediction published by t + G (G = 30, 60 s)")
    t = pl.read_parquet(PREDS / "analysis" / "_mta_timing.parquet")
    issue = t.unique(["trip_id", "start_date", "k"])
    for c, df in (("mta_age_s (t - publication of the MTA value used)", t), ("mta_next_update_s (per departure)", issue)):
        q = df[c.split()[0]].drop_nulls()
        print(f"{c}: n={len(q):,} p10 {q.quantile(.1):.0f} p50 {q.quantile(.5):.0f} p90 {q.quantile(.9):.0f} "
              f"p99 {q.quantile(.99):.0f} s; share <= 30 s {np.mean(q.to_numpy() <= 30):.1%}, <= 60 s {np.mean(q.to_numpy() <= 60):.1%}")
    for g in (30, 60):
        run(f"q vs mta_g{g}", M, [f"analysis/mta_g{g}"], bands=True)
        run(f"q vs mta_cal_g{g}", M, [f"analysis/mta_cal_g{g}"], bands=True)
        df = load_common(M + ["mta", "mta_cal", f"analysis/mta_g{g}", f"analysis/mta_cal_g{g}"])
        print(f"  rows with an MTA value at t + {g} s: {df.height:,}; on them: ours {pooled(df, M):.3f}, mta at t "
              f"{pooled(df, ['mta']):.3f}, mta_cal at t {pooled(df, ['mta_cal']):.3f}, mta at t+{g} "
              f"{pooled(df, [f'analysis/mta_g{g}']):.3f}, mta_cal at t+{g} {pooled(df, [f'analysis/mta_cal_g{g}']):.3f}")

if "grace_excl" in SECTIONS:
    # a target that arrives within the grace window would let MTA "predict" an arrival at or before
    # its own publication: drop targets with y <= G (y = arrival - t) and rescore
    head("grace_excl: grace window G = 30 / 60 s, targets arriving within t + G excluded")
    for g in (30, 60):
        ref = load_common(M + ["mta", "mta_cal"])
        df = load_common(M + ["mta", "mta_cal", f"analysis/mta_g{g}", f"analysis/mta_cal_g{g}"])
        keep = df.filter(pl.col("y") > g)
        print(f"G={g}: rows with an MTA value at t+G {df.height:,}; arriving within t+G {df.height - keep.height:,} "
              f"({1 - keep.height / df.height:.2%}); of the main rows {ref.height:,}")
        for bn, lo, hi in BANDS:
            sub = keep.filter(pl.col("h").is_between(lo, hi))
            nb = df.filter(pl.col("h").is_between(lo, hi)).height
            for lab, b in (("mta", [f"analysis/mta_g{g}"]), ("mta_cal", [f"analysis/mta_cal_g{g}"])):
                m, better, p, n = daily(sub, M, b)
                print(f"q vs {lab}_g{g} excl [{bn}] n={sub.height} (dropped {nb - sub.height:,}): pooled "
                      f"{pooled(sub, M):.3f} vs {pooled(sub, b):.3f} d={pooled(sub, M) - pooled(sub, b):+.3f} | "
                      f"better {better:.1%} of {n}d p={p:.2g}")

if "flag" in SECTIONS:
    head("flag: MTA availability look-ahead, all test days")
    t = pl.read_parquet(PREDS / "analysis" / "_mta_timing.parquet").drop_nulls("mta_age_s")
    tr = unique_keys(pl.read_parquet(PREDS / "_truth.parquet", columns=KEY + ["service_date"]))
    t = t.join(tr, on=KEY)
    per = t.group_by("service_date").agg((pl.col("mta_age_s") > 60).mean().alias("s"))
    for lim in (60, 120, 300):
        print(f"accepted MTA inputs (rows with a target) from a snapshot older than {lim} s: "
              f"{(t['mta_age_s'] > lim).mean():.2%} of {t.height:,}")
    print(f"per day (> 60 s): min {per['s'].min():.2%} median {per['s'].median():.2%} max {per['s'].max():.2%} over {per.height} days")
    df = load_common(["mta", "analysis/mta_causal"])
    print(f"main rows {pl.read_parquet(PREDS / 'mta.parquet')['pred'].is_not_null().sum():,}; rows with a causal-flag "
          f"MTA value {df.height:,}")
    for lab, b in [("mta", ["mta"]), ("mta_cal", ["mta_cal"]), ("seq", seeds("seq_mta")), ("gwnet", seeds("gwnet_mta")),
                   ("lgbm", ["lgbm_mta"])]:
        d = load_common(list(dict.fromkeys(M + b + ["mta", "analysis/mta_causal"])))
        m, better, p, n = daily(d, M, b)
        print(f"[causal-flag rows, n={d.height:,}] q vs {lab}: pooled {pooled(d, M):.3f} vs {pooled(d, b):.3f} "
              f"d={pooled(d, M) - pooled(d, b):+.3f} | better {better:.1%} of {n}d p={p:.2g}")

if "nomta" in SECTIONS:
    head("nomta: graph model without MTA input (L1)")
    N = seeds("stgnn_no_mta")
    for lab, b in [("mta", ["mta"]), ("mta_cal", ["mta_cal"]), ("lgbm_mta", ["lgbm_mta"]), ("gwnet", seeds("gwnet_mta"))]:
        run(f"stgnn_no_mta vs {lab}", N, b, bands=lab == "mta_cal")
    df = load_common(N + ["mta", "mta_cal"])
    print(f"stgnn_no_mta per seed: " + ", ".join(f"{(df[m] - df['y']).abs().mean():.3f}" for m in N)
          + f"; seed sd {np.std([(df[m] - df['y']).abs().mean() for m in N], ddof=1):.3f}")
    for m in N:
        e = df[m] - df["y"]
        print(f"  {m}: RMSE {np.sqrt((e ** 2).mean()):.1f} within60 {100 * (e.abs() <= 60).mean():.1f}")
    print(f"reduction vs published MTA: {100 * (1 - pooled(df, N) / pooled(df, ['mta'])):.1f}%; skill vs calibrated "
          f"{100 * (1 - pooled(df, N) / pooled(df, ['mta_cal'])):.1f}%")

if "routes" in SECTIONS:
    head("routes: the six held-out routes one by one")
    cols = {"ours, trained with": M, "no graph, trained with": seeds("seq_mta"),
            "inductive": A("stgnn_mta_v2ind_ho_abl"), "ind+q+drop": A("stgnn_mta_v2indqsd_ho_abl"),
            "no graph": A("seq_mta_ho_abl"), "no graph, ind. inputs": A("seq_mta_v2_ho_abl"),
            "transductive": A("stgnn_mta_ho_abl"), "gwnet": A("gwnet_mta_ho_abl"),
            "lgbm": ["analysis/lgbm_mta_ho"], "mta_cal": ["mta_cal"]}
    allm = [m for v in cols.values() for m in v]
    df = load_common(list(dict.fromkeys(allm + ["mta"])), HO)
    rows = []
    for (r,), g in df.group_by("route_id", maintain_order=True):
        row = {"route": r, "n": g.height}
        row |= {k: round(pooled(g, v), 2) for k, v in cols.items()}
        m, better, p, n = daily(g, cols["inductive"], cols["no graph, ind. inputs"])
        row |= {"ind-nograph": round(m, 2), "days_better": f"{better:.0%}", "p": f"{p:.2g}"}
        rows.append(row)
    with pl.Config(tbl_rows=20, tbl_cols=20, tbl_width_chars=300):
        print(pl.DataFrame(rows).sort("route"))

if "sign" in SECTIONS:
    head("sign: e = prediction - observed (e > 0: bus arrives earlier than predicted)")
    ms = {"ours": M, "lgbm": ["lgbm_mta"], "hist_avg": ["hist_avg"], "mta": ["mta"], "mta_cal": ["mta_cal"]}
    df = load_common(M + ["lgbm_mta", "hist_avg", "mta", "mta_cal"])
    for bn, lo, hi in BANDS:
        sub = df.filter(pl.col("h").is_between(lo, hi))
        for lab, v in ms.items():
            e = np.stack([(sub[m] - sub["y"]).to_numpy() for m in v])
            r = lambda x: 100 * np.mean([np.mean(x[i]) for i in range(len(v))])  # noqa: E731
            print(f"[{bn}] {lab}: mean {e.mean():+.2f} median {np.mean([np.median(x) for x in e]):+.2f} | "
                  f"early>60 {r(e > 60):.2f}% early>120 {r(e > 120):.2f}% | late>60 {r(e < -60):.2f}% late>120 {r(e < -120):.2f}%")
    # calibration is a least-squares fit, so it removes the mean error, not the median one
    from bus_eta.features import load
    tr = load("train", issue_frac=0.05, columns=["h", "y", "mta"]).drop_nulls("mta")
    print(f"train (5% sample used for the fit): y - mta mean {(tr['y'] - tr['mta']).mean():+.2f} median "
          f"{(tr['y'] - tr['mta']).median():+.2f} (y - mta > 0: MTA predicts earlier than the GPS arrival)")

if "excluded" in SECTIONS:
    head("excluded: rows without MTA's published prediction")
    ms = M + seeds("seq_mta") + ["lgbm_mta", "hist_avg", "rt"]
    df = load_common(ms)
    has = (unique_keys(pl.read_parquet(PREDS / "mta.parquet")).filter(pl.col("pred").is_not_null())
           .select(KEY).with_columns(pl.lit(True).alias("has_mta")))
    df = df.join(has, on=KEY, how="left").with_columns(pl.col("has_mta").fill_null(False))
    print(f"rows with every model {df.height:,}; without MTA {(~df['has_mta']).sum():,} ({(~df['has_mta']).mean():.2%})")
    for flag in (True, False):
        g = df.filter(pl.col("has_mta") == flag)
        print(f"has_mta={flag}: n={g.height:,} h mean {g['h'].mean():.2f}; ours {pooled(g, M):.2f} no graph "
              f"{pooled(g, seeds('seq_mta')):.2f} lgbm {pooled(g, ['lgbm_mta']):.2f} hist_avg {pooled(g, ['hist_avg']):.2f} "
              f"rt {pooled(g, ['rt']):.2f}")
        for bn, lo, hi in BANDS[1:]:
            s = g.filter(pl.col("h").is_between(lo, hi))
            print(f"   [{bn}] n={s.height:,} ours {pooled(s, M):.2f} no graph {pooled(s, seeds('seq_mta')):.2f}")
    no = df.filter(~pl.col("has_mta"))
    print("without MTA, by route type:", no.group_by(pl.col("route_id").str.ends_with("+").alias("SBS")).len().rows())
    print("without MTA, top routes by share of their rows:")
    print(df.group_by("route_id").agg((~pl.col("has_mta")).mean().alias("share"), pl.len()).sort("share", descending=True).head(8))
    m, better, p, n = daily(no, M, seeds("seq_mta"))
    print(f"without MTA: ours vs no graph d={m:+.3f} better {better:.1%} of {n}d p={p:.2g}")

if "seeds" in SECTIONS:
    head("seeds: close comparisons, seed i vs seed i")
    pairs = [("q", "gwnet", "stgnn_mta_q", "gwnet_mta"), ("q", "gwnet_q", "stgnn_mta_q", "gwnet_mta_q"),
             ("orig", "gwnet", "stgnn_mta", "gwnet_mta"), ("staeformer", "seq", "staeformer_mta", "seq_mta"),
             ("q", "orig", "stgnn_mta_q", "stgnn_mta"), ("orig", "seq", "stgnn_mta", "seq_mta"),
             ("q", "qsdrop", "stgnn_mta_q", "stgnn_mta_qsdrop"), ("q", "dcrnn", "stgnn_mta_q", "dcrnn_mta")]
    allm = list(dict.fromkeys(m for _, _, a, b in pairs for m in seeds(a) + seeds(b)))
    df = load_common(allm + ["mta"])
    for la, lb, a, b in pairs:
        for i, (x, z) in enumerate(zip(seeds(a), seeds(b))):
            m, better, p, n = daily(df, [x], [z])
            print(f"{la} vs {lb}, seed {i}: pooled {pooled(df, [x]):.3f} vs {pooled(df, [z]):.3f} d={pooled(df, [x]) - pooled(df, [z]):+.3f} "
                  f"| better {better:.1%} of {n}d p={p:.2g}")
        m, better, p, n = daily(df, seeds(a), seeds(b))
        print(f"{la} vs {lb}, seed-averaged: d={pooled(df, seeds(a)) - pooled(df, seeds(b)):+.3f} better {better:.1%} p={p:.2g}")

if "holm" in SECTIONS:
    # family: every paired test in the full-test verification logs (paired_*, revision_*), plus the
    # random-split tests, which are scored on the 25% sample (revision_split_*)
    head("holm: every paired test in the verification logs (full test, both boroughs; split tests on the 25% sample)")
    tests = []
    logs = sorted(VERIFY.glob("*_full.log")) + sorted(VERIFY.glob("*_full_*.log")) + sorted(VERIFY.glob("revision_split_*.log"))
    logs = [f for f in logs if not f.stem.endswith("_holm")]
    for f in logs:
        for line in f.read_text().splitlines():
            m = re.search(r"p=([0-9.e+-]+)\s*$", line)
            if "DM-fs" in line:      # revision3 "dependence": robustness re-tests of tests already in the family
                continue
            if m and ("[" in line or re.search(r", seed \d+:", line)):   # band tests and seed-pair tests
                tests.append((f.stem.replace("_full", ""), line.split(" n=")[0], float(m.group(1))))
    p = np.array([t[2] for t in tests])
    order = np.argsort(p)
    adj = np.empty_like(p)
    run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run_max
    print(f"{len(p)} tests; raw p < 0.05: {(p < 0.05).sum()}; Holm-adjusted p < 0.05: {(adj < 0.05).sum()}")
    for i in order:
        if 1e-6 < p[i] < 0.2:
            flip = " <- no longer < 0.05" if p[i] < 0.05 <= adj[i] else ""
            print(f"  {tests[i][0]} | {tests[i][1]}: p={p[i]:.2g} Holm {adj[i]:.2g}{flip}")

if "quantile" in SECTIONS:
    head("quantile: crossing of the predicted quantiles (main model)")
    qc = ["q5", "q10", "q25", "q50", "q75", "q90", "q95"]
    for m in M:
        q = pl.read_parquet(PREDS / f"{m}.parquet", columns=qc).to_numpy()
        d = np.diff(q, axis=1)
        cross = (d < 0).any(1)
        print(f"{m}: {len(q):,} rows; any adjacent pair crossed {cross.mean():.3%}; per pair "
              + " ".join(f"{qc[j]}>{qc[j + 1]} {np.mean(d[:, j] < 0):.3%}" for j in range(len(qc) - 1))
              + f"; median size of a crossing {np.median(-d[d < 0]) if (d < 0).any() else 0:.2f} s; q5 > q95 {np.mean(q[:, 0] > q[:, -1]):.4%}")

if "coverage" in SECTIONS:
    head("coverage: nominal 90% interval (q5, q95) by hour and route type, mean over seeds")
    truth = unique_keys(pl.read_parquet(PREDS / "_truth.parquet", columns=KEY + ["y", "route_id", "tod_hour"]))
    parts = []
    for m in M:
        val = unique_keys(pl.read_parquet(PREDS / "analysis" / f"{m}_val.parquet")).drop_nulls().filter(pl.col("y").is_not_nan())
        off = offsets(val, "q5", "q95", 0.1)
        t = (unique_keys(pl.read_parquet(PREDS / f"{m}.parquet", columns=KEY + ["q5", "q95"])).join(truth, on=KEY)
             .with_columns(pl.col("h").replace_strict(off, return_dtype=pl.Float64).alias("o")))
        parts.append(t.select(
            pl.col("tod_hour").floor().cast(pl.Int8).alias("hour"),
            pl.when(pl.col("route_id").str.ends_with("+")).then(pl.lit("SBS")).otherwise(pl.lit("local")).alias("type"),
            pl.col("h"),
            pl.col("y").is_between(pl.col("q5"), pl.col("q95")).alias("raw"),
            pl.col("y").is_between(pl.col("q5") - pl.col("o"), pl.col("q95") + pl.col("o")).alias("conf"),
            (pl.col("q95") - pl.col("q5") + 2 * pl.col("o")).alias("width")).with_columns(pl.lit(m).alias("model")))
    c = pl.concat(parts)
    agg = lambda by: (c.group_by(by + ["model"]).agg(pl.len().alias("n"), (100 * pl.col("raw").mean()).alias("raw"),  # noqa: E731
                                                     (100 * pl.col("conf").mean()).alias("conf"), pl.col("width").mean())
                      .group_by(by).agg(pl.col("n").first(), pl.col("raw", "conf", "width").mean()).sort(by))
    with pl.Config(tbl_rows=60, float_precision=1):
        print(agg(["type"]))
        print(agg(["hour"]))
        print(c.with_columns(pl.when(pl.col("h") <= 5).then(pl.lit("h1-5")).when(pl.col("h") <= 10).then(pl.lit("h6-10"))
                             .otherwise(pl.lit("h11-20")).alias("band")).group_by("type", "band", "model")
              .agg((100 * pl.col("conf").mean()).alias("conf")).group_by("type", "band").agg(pl.col("conf").mean()).sort("type", "band"))
        cc = agg(["hour"])
        print(f"conformal coverage over hours: min {cc['conf'].min():.1f}% max {cc['conf'].max():.1f}%")

if "segments" in SECTIONS:
    head("segments: graph gain per segment (L1 without minus with graph), day bootstrap")
    from bus_eta.features import stop_segments
    from bus_eta.figures import MIN_N_SEG
    G, S = seeds("stgnn_mta"), seeds("seq_mta")
    df = load_common(G + S + ["mta"]).with_columns(
        pl.mean_horizontal([(pl.col(s) - pl.col("y")).abs() for s in G]).alias("g"),
        pl.mean_horizontal([(pl.col(s) - pl.col("y")).abs() for s in S]).alias("s"))
    seg = stop_segments().with_columns(pl.col("stop_idx").cast(pl.Int32)).collect()
    d = (df.with_columns((pl.col("k") + pl.col("h")).cast(pl.Int32).alias("stop_idx"))
         .select("trip_id", "stop_idx", "service_date", "g", "s").join(seg, on=["trip_id", "stop_idx"]))
    per_day = d.group_by("node", "service_date").agg(pl.len().alias("n"), (pl.col("s") - pl.col("g")).sum().alias("gs"))
    tot = per_day.group_by("node").agg(pl.col("n").sum()).filter(pl.col("n") >= MIN_N_SEG)
    days = per_day["service_date"].unique().sort().to_list()
    nodes = tot["node"].to_list()
    idx = {n: i for i, n in enumerate(nodes)}
    di = {x: i for i, x in enumerate(days)}
    N = np.zeros((len(nodes), len(days))); GS = np.zeros_like(N)
    pd_ = per_day.filter(pl.col("node").is_in(nodes))
    ni = np.array([idx[x] for x in pd_["node"]]); dj = np.array([di[x] for x in pd_["service_date"]])
    N[ni, dj] = pd_["n"].to_numpy(); GS[ni, dj] = pd_["gs"].to_numpy()
    gain = GS.sum(1) / N.sum(1)
    rng = np.random.default_rng(0)
    boot = np.stack([(lambda c: (GS[:, c].sum(1) / np.maximum(N[:, c].sum(1), 1)))(rng.integers(0, len(days), len(days)))
                     for _ in range(1000)], 1)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=1)
    print(f"{len(nodes)} segments with >= {MIN_N_SEG} predictions; gain > 0: {np.mean(gain > 0):.1%}; > 0.5 s: "
          f"{np.mean(gain > 0.5):.1%}; > 1 s: {np.mean(gain > 1):.1%}; median {np.median(gain):+.2f} s")
    print(f"95% day-bootstrap interval above 0: {np.mean(lo > 0):.1%}; below 0: {np.mean(hi < 0):.1%}; "
          f"includes 0: {np.mean((lo <= 0) & (hi >= 0)):.1%}")

if "labels" in SECTIONS:
    head("labels: scheduled stop visits of reconstructed trips without a GPS arrival, all study days")
    from bus_eta.error_analysis import alert_windows
    days = day_range(SPLITS["train"][0], SPLITS["test"][1])
    files = [str(INTERIM / "arrivals" / f"{d.isoformat()}.parquet") for d in days
             if (INTERIM / "arrivals" / f"{d.isoformat()}.parquet").exists()]
    a = (pl.scan_parquet(files).select("trip_id", "start_date", "route_id", "stop_idx", "sched_arr", "t_arr")
         .with_columns(pl.col("stop_idx").max().over("trip_id", "start_date").alias("last"))
         .collect(engine="streaming"))
    a = a.with_columns(
        pl.col("t_arr").is_null().alias("miss"),
        pl.from_epoch(pl.col("sched_arr").cast(pl.Int64), time_unit="s").dt.replace_time_zone("UTC")
          .dt.convert_time_zone(TIMEZONE).dt.hour().alias("hour"),
        pl.when(pl.col("stop_idx") == 0).then(pl.lit("first stop"))
          .when(pl.col("stop_idx") == pl.col("last")).then(pl.lit("last stop"))
          .otherwise(pl.lit("intermediate")).alias("pos"))
    print(f"{a.height:,} scheduled visits of reconstructed trips; without a label {a['miss'].mean():.2%}")
    print(a.group_by("pos").agg(pl.len(), pl.col("miss").mean()).sort("pos"))
    by_r = a.group_by("route_id").agg(pl.len(), pl.col("miss").mean()).sort("miss")
    print(f"by route ({by_r.height}): min {by_r['miss'].min():.2%} median {by_r['miss'].median():.2%} max {by_r['miss'].max():.2%}")
    print(by_r.head(3)); print(by_r.tail(3))
    with pl.Config(tbl_rows=30):
        print(a.group_by("hour").agg(pl.len(), pl.col("miss").mean()).sort("hour"))
    # the first stop has no arrival label by construction (the bus starts there)
    print(f"without the first stop: {a.filter(pl.col('pos') != 'first stop')['miss'].mean():.2%} unlabelled")
    inter = a.filter(pl.col("pos") == "intermediate")
    trip_miss = inter.group_by("trip_id", "start_date").agg(pl.col("miss").mean().alias("m"))
    print(f"trips with every intermediate stop labelled {np.mean(trip_miss['m'].to_numpy() == 0):.1%}; share of unlabelled "
          f"intermediate visits in trips missing > 50% of them: "
          f"{inter.join(trip_miss, on=['trip_id', 'start_date']).filter(pl.col('miss'))['m'].gt(0.5).mean():.1%}")
    # service alert live for the route at the scheduled arrival: union of the route's alert windows,
    # then an interval lookup per visit
    al = alert_windows(days)
    inter = inter.with_columns(pl.col("sched_arr").cast(pl.Int64), pl.lit(False).alias("alert"))
    flags = []
    for (r,), g in inter.group_by("route_id"):
        w = al.filter(pl.col("route_id") == r).sort("first_seen")
        s, e, merged = w["first_seen"].to_numpy(), w["last_seen"].to_numpy(), []
        for x, z in zip(s, e):
            if merged and x <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], z)
            else:
                merged.append([x, z])
        t = g["sched_arr"].to_numpy()
        if merged:
            m = np.array(merged)
            i = np.searchsorted(m[:, 0], t, side="right") - 1
            hit = (i >= 0) & (t <= m[np.maximum(i, 0), 1])
        else:
            hit = np.zeros(len(t), bool)
        flags.append(g.with_columns(pl.Series("alert", hit)))
    inter = pl.concat(flags)
    print("intermediate stops, by service alert live for the route at the scheduled arrival:")
    print(inter.group_by("alert").agg(pl.len(), pl.col("miss").mean()).sort("alert"))
