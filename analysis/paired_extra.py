"""Paired comparisons added while drafting (2026-10-31), same conventions as paired_paper.py:
Brooklyn graph gain like for like (L1 with vs without graph, by band), and the Manhattan
cold-start no-graph control with the inductive model's inputs (nn_v2, job 28161)."""
from bus_eta.config import BOROUGH
from paired_paper_lib import run, seeds, A, HO
if BOROUGH == "brooklyn":
    run("orig vs seq", seeds("stgnn_mta"), seeds("seq_mta"), bands=True)
    run("hist_avg vs mta", ["hist_avg"], ["mta"])
    run("qsdrop: 90% hidden vs complete (seed 0)", ["analysis/stgnn_mta_qsdrop_drop90"], ["analysis/stgnn_mta_qsdrop_drop0"])
else:
    S2 = A("seq_mta_v2_ho_abl")
    run("cold: seq_v2 vs seq_ho", S2, A("seq_mta_ho_abl"), HO)
    run("cold: ind vs seq_v2", A("stgnn_mta_v2ind_ho_abl"), S2, HO)
    run("cold: indnone vs seq_v2", ["analysis/stgnn_mta_v2indnone_ho_abl"], S2, HO)
    run("cold: indlen vs seq_v2", ["analysis/stgnn_mta_v2indlen_ho_abl"], S2, HO)
    run("cold: indqsd vs seq_v2", A("stgnn_mta_v2indqsd_ho_abl"), S2, HO)
    # levels for Table 4 (pooled over the held-out routes, seeds averaged as in coldstart_final_seeds.csv)
    import numpy as np
    from bus_eta.evaluate import load_common
    df = load_common(S2 + ["mta"], HO)
    y = df["y"].to_numpy(); cal = None
    maes = [np.abs(df[m].to_numpy() - y).mean() for m in S2]
    rmses = [np.sqrt(((df[m].to_numpy() - y) ** 2).mean()) for m in S2]
    print(f"seq_v2 held out: n={df.height} MAE {np.mean(maes):.2f} +- {np.std(maes, ddof=1):.2f} RMSE {np.mean(rmses):.1f}")
