"""Recompute every paired-day number cited in the paper from the saved predictions.

Every comparison is restricted to rows where MTA's published prediction exists, so all numbers
are on the same support as the main results table (25.6M Manhattan / 53.8M Brooklyn rows).
Levels are pooled MAE (as in the table); differences, share of days better and the Wilcoxon p
are on daily MAE (seed-averaged). Brooklyn: BUS_ETA_BOROUGH=brooklyn.
"""
import numpy as np, polars as pl
from scipy.stats import wilcoxon
from bus_eta.config import BOROUGH, EVAL_FRAC
from bus_eta.evaluate import load_common
HO = ["M102", "M7", "M14D+", "M5", "M15+", "M42"]
BANDS = [("all",1,20),("h1",1,1),("h2-5",2,5),("h6-10",6,10),("h11-15",11,15),("h16-20",16,20)]
def seeds(m, n=3): return [m] + [f"{m}_s{k}" for k in range(1, n)]
A = lambda m, n=3: [f"analysis/{x}" for x in seeds(m, n)]
def run(label, a, b, routes=None, bands=False):
    df = load_common(list(dict.fromkeys(a + b + ["mta"])), routes)
    for bn, lo, hi in (BANDS if bands else BANDS[:1]):
        sub = df.filter(pl.col("h").is_between(lo, hi))
        d = sub.group_by("service_date").agg(*[(pl.col(m) - pl.col("y")).abs().mean().alias(m) for m in a + b]).sort("service_date")
        da = d.select(a).to_numpy().mean(1); db = d.select(b).to_numpy().mean(1); diff = da - db
        pa = np.mean([np.abs(sub[m].to_numpy() - sub["y"].to_numpy()).mean() for m in a])
        pb = np.mean([np.abs(sub[m].to_numpy() - sub["y"].to_numpy()).mean() for m in b])
        print(f"{label} [{bn}] n={sub.height}: daily {da.mean():.2f} vs {db.mean():.2f} d={diff.mean():+.3f} | pooled {pa:.3f} vs {pb:.3f} d={pa-pb:+.3f} "
              f"| better {np.mean(diff<0):.1%} of {len(diff)}d p={wilcoxon(diff).pvalue:.2g}", flush=True)
M = seeds("stgnn_mta_q")
if BOROUGH == "brooklyn":
    for lab, b in [("orig", seeds("stgnn_mta")), ("qsdrop", seeds("stgnn_mta_qsdrop")), ("gwnet", seeds("gwnet_mta")), ("seq", seeds("seq_mta")),
                   ("lgbm", ["lgbm_mta"]), ("hist_avg", ["hist_avg"]), ("mta", ["mta"]), ("mta_cal", ["mta_cal"])]:
        run(f"q vs {lab}", M, b)
    run("q vs seq", M, seeds("seq_mta"), bands=True)
    run("lgbm_mta vs lgbm_no_mta", ["lgbm_mta"], ["lgbm_no_mta"])
    if EVAL_FRAC == 0.25:   # the random-split model trained on the rest of the test period
        run("randsplit lgbm vs lgbm", ["analysis/lgbm_mta_randsplit"], ["lgbm_mta"])
        run("randsplit lgbm vs q", ["analysis/lgbm_mta_randsplit"], M)
    XI, XQ, XS = A("xfer_stgnn_mta_v2ind_ho_abl"), A("xfer_stgnn_mta_v2indqsd_ho_abl"), A("xfer_seq_mta_ho_abl")
    run("xfer: ind vs seq", XI, XS)
    run("xfer: indqsd vs ind", XQ, XI)
    for lab, b in [("mta", ["mta"]), ("mta_cal", ["mta_cal"]), ("lgbm", ["lgbm_mta"]), ("q", M)]:
        for xl, x in [("seq", XS), ("ind", XI), ("indqsd", XQ)]:
            run(f"xfer: {xl} vs {lab}", x, b)
    raise SystemExit
# vs the operator, published and calibrated
for lab, m in [("q", M), ("orig", seeds("stgnn_mta")), ("qsdrop", seeds("stgnn_mta_qsdrop")), ("gwnet", seeds("gwnet_mta")),
               ("gwnet_q", seeds("gwnet_mta_q")), ("dcrnn", seeds("dcrnn_mta")), ("a3tgcn", seeds("a3tgcn_mta")), ("tgcn", seeds("tgcn_mta")),
               ("seq", seeds("seq_mta")), ("staeformer", seeds("staeformer_mta")), ("convlstm", seeds("convlstm_mta_e20")),
               ("lgbm", ["lgbm_mta"]), ("hist_avg", ["hist_avg"]), ("mta_cal", ["mta_cal"])]:
    run(f"{lab} vs mta", m, ["mta"])
run("q vs mta_cal", M, ["mta_cal"], bands=True)
run("hist_avg vs mta_cal", ["hist_avg"], ["mta_cal"])
# graph, encoders
run("q vs seq", M, seeds("seq_mta"), bands=True)
run("orig vs seq", seeds("stgnn_mta"), seeds("seq_mta"), bands=True)
run("stgnn_no_mta vs seq_no_mta", seeds("stgnn_no_mta"), seeds("seq_no_mta"))
run("stgnn_mta vs stgnn_no_mta", seeds("stgnn_mta"), seeds("stgnn_no_mta"))
run("seq_mta vs seq_no_mta", seeds("seq_mta"), seeds("seq_no_mta"))
run("lgbm_mta vs lgbm_no_mta", ["lgbm_mta"], ["lgbm_no_mta"])
for lab, b in [("gwnet", seeds("gwnet_mta")), ("gwnet_q", seeds("gwnet_mta_q")), ("dcrnn", seeds("dcrnn_mta")), ("a3tgcn", seeds("a3tgcn_mta")),
               ("tgcn", seeds("tgcn_mta")), ("staeformer", seeds("staeformer_mta")), ("convlstm", seeds("convlstm_mta_e20")), ("lgbm", ["lgbm_mta"]),
               ("orig", seeds("stgnn_mta")), ("qsdrop", seeds("stgnn_mta_qsdrop"))]:
    run(f"q vs {lab}", M, b)
run("q vs lgbm", M, ["lgbm_mta"], bands=True)
run("stgnn_mta vs gwnet", seeds("stgnn_mta"), seeds("gwnet_mta"))
run("stgnn_mta vs dcrnn", seeds("stgnn_mta"), seeds("dcrnn_mta"))
run("gwnet vs dcrnn", seeds("gwnet_mta"), seeds("dcrnn_mta"))
run("staeformer vs seq", seeds("staeformer_mta"), seeds("seq_mta"))
# pitfall: random split (scored on its own 25% only: it trained on the rest of the test period)
if EVAL_FRAC == 0.25:
    run("randsplit lgbm vs lgbm", ["analysis/lgbm_mta_randsplit"], ["lgbm_mta"], bands=True)
    run("randsplit lgbm vs mta_cal", ["analysis/lgbm_mta_randsplit"], ["mta_cal"])
    run("randsplit lgbm vs q", ["analysis/lgbm_mta_randsplit"], M)
    run("randsplit lgbm vs orig", ["analysis/lgbm_mta_randsplit"], seeds("stgnn_mta"))
    run("randsplit lgbm vs qsdrop", ["analysis/lgbm_mta_randsplit"], seeds("stgnn_mta_qsdrop"))
# cold start (held-out routes)
I = A("stgnn_mta_v2ind_ho_abl")
for lab, b in [("seq_ho", A("seq_mta_ho_abl")), ("lgbm_ho", ["analysis/lgbm_mta_ho"]), ("stgnn_ho", A("stgnn_mta_ho_abl")),
               ("gwnet_ho", A("gwnet_mta_ho_abl")), ("indqsd", A("stgnn_mta_v2indqsd_ho_abl")), ("mta_cal", ["mta_cal"]), ("q trained", M),
               ("indnone", ["analysis/stgnn_mta_v2indnone_ho_abl"]), ("indlen", ["analysis/stgnn_mta_v2indlen_ho_abl"])]:
    run(f"cold: ind vs {lab}", I, b, HO)
run("cold: indnone vs seq_ho", ["analysis/stgnn_mta_v2indnone_ho_abl"], A("seq_mta_ho_abl"), HO)
run("cold: gwnet_ho vs stgnn_ho", A("gwnet_mta_ho_abl"), A("stgnn_mta_ho_abl"), HO)
