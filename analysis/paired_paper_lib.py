"""Helpers for the paired-day comparisons (paired_paper.py, paired_extra.py).

Every comparison is restricted to rows where MTA's published prediction exists, so all numbers
are on the same support as the main results table (full test: 102.4M Manhattan / 215.1M Brooklyn
rows with BUS_ETA_EVAL_FRAC=1; 25.6M / 53.8M on the 25% sample).
Levels are pooled MAE (as in the table); differences, share of days better and the Wilcoxon p
are on daily MAE (seed-averaged). Brooklyn: BUS_ETA_BOROUGH=brooklyn.
"""
import numpy as np, polars as pl
from scipy.stats import wilcoxon
from bus_eta.config import BOROUGH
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
