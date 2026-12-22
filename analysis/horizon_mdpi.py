"""MAE by number of stops ahead for the Urban Science figures: ours, no graph, LightGBM, historical
average, MTA published and calibrated, and the L1 model (graph gain). Seed-averaged absolute errors.

    BUS_ETA_EVAL_FRAC=1 [BUS_ETA_BOROUGH=brooklyn] python analysis/horizon_mdpi.py
"""
import polars as pl

from bus_eta.evaluate import RESULTS, load_common
from paired_paper_lib import seeds

M = {"ours": seeds("stgnn_mta_q"), "l1": seeds("stgnn_mta"), "nograph": seeds("seq_mta"), "lgbm": ["lgbm_mta"],
     "hist": ["hist_avg"], "mta": ["mta"], "mta_cal": ["mta_cal"]}
df = load_common([c for v in M.values() for c in v])
out = (df.lazy().with_columns(pl.mean_horizontal([(pl.col(c) - pl.col("y")).abs() for c in v]).alias(k)
                              for k, v in M.items())
       .group_by("h").agg(pl.len().alias("n"), *[pl.col(k).mean() for k in M]).sort("h").collect())
f = RESULTS / "figdata" / "horizon_mdpi.csv"
f.parent.mkdir(parents=True, exist_ok=True)
out.write_csv(f)
pl.Config.set_tbl_rows(30); pl.Config.set_tbl_cols(12)
print(out)
print("all:", {k: round((out[k] * out["n"]).sum() / out["n"].sum(), 3) for k in M})
