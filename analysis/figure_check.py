"""Second, separate computation of every plotted value in the Urban Science figures.

Uses neither evaluate.load_common nor its hashed keys: predictions are joined day by day on the four
key columns, and the pooled values are built from daily sums. The result is compared with the figure
data. Also gives the days with a gain from the graph and a 7-day block-bootstrap interval by hour.

    python analysis/figure_check.py manhattan|brooklyn
"""
import sys
import numpy as np, polars as pl
B = sys.argv[1]
P = "data/processed" if B == "manhattan" else "data/brooklyn/processed"
KEY = ["trip_id", "start_date", "k", "h"]
s3 = lambda m: [m, m + "_s1", m + "_s2"]
G = {"ours": s3("stgnn_mta_q"), "l1": s3("stgnn_mta"), "nograph": s3("seq_mta"), "lgbm": ["lgbm_mta"],
     "hist": ["hist_avg"], "mta": ["mta"], "mta_cal": ["mta_cal"]}
if B == "manhattan":
    G |= {"nograph_seed0": ["seq_mta"]}
    G |= {f"{m}|{d}": [f"analysis/{m}_drop{d}"] for m in ("stgnn_mta_q", "gwnet_mta", "stgnn_mta_qsdrop") for d in (0, 25, 50, 75, 90)}
files = list(dict.fromkeys(f for v in G.values() for f in v))
scan = lambda f: pl.scan_parquet(f"{P}/preds_full/{f}.parquet")
days = scan("_truth").select(pl.col("start_date").unique()).collect()["start_date"].sort().to_list()
parts = []
for day in days:
    one = lambda f: scan(f).filter(pl.col("start_date") == day)
    df = one("_truth").collect()
    df = df.join(df.group_by(KEY).len().filter(pl.col("len") > 1), on=KEY, how="anti")
    for f in files:
        p = one(f).select(*KEY, pl.col("pred").cast(pl.Float64).alias(f)).collect()
        df = df.join(p.unique(KEY, keep="none"), on=KEY, how="inner")
    df = df.drop_nulls(files)
    parts.append(df.with_columns(pl.col("tod_hour").floor().cast(pl.Int64).alias("hour"))
                 .group_by("service_date", "h", "hour")
                 .agg(pl.len().alias("n"), *[(sum((pl.col(f) - pl.col("y")).abs() for f in v) / len(v)).sum().alias(k) for k, v in G.items()]))
    print(day, df.height, flush=True)
D = pl.concat(parts)
K = list(G)
pool = lambda by: D.group_by(by).agg(pl.col("n").sum(), *[pl.col(k).sum() / pl.col("n").sum() for k in K]).sort(by)
fig = f"{P}/results_full/figdata"
worst = lambda a, b: float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())
H, f = pool("h"), pl.read_csv(f"{fig}/horizon_mdpi.csv")
print("rows", D["n"].sum(), "| by stops ahead: n equal", H["n"].to_list() == f["n"].to_list(),
      "| largest difference (s)", {k: round(worst(H[k], f[k]), 6) for k in ("ours", "l1", "nograph", "lgbm", "hist", "mta", "mta_cal")})
print("gain by stops ahead", [round(x, 2) for x in (H["nograph"] - H["l1"]).to_list()])
if B == "manhattan":
    T, f = pool("hour"), pl.read_csv(f"{fig}/tod.csv")
    print("by hour: n equal", T["n"].to_list() == f["n"].to_list(), "| largest difference (s)",
          worst(T["l1"], f["stgnn_mta"]), worst(T["nograph"], f["seq_mta"]))
    f = pl.read_csv(f"{fig}/robustness.csv")
    tot = D["n"].sum()
    for m in ("stgnn_mta_q", "gwnet_mta", "stgnn_mta_qsdrop"):
        for d in (0, 25, 50, 75, 90):
            v = D[f"{m}|{d}"].sum() / tot
            print(f"hidden {m} {d}: {v:.3f}, figure {f.filter(pl.col('model') == m, pl.col('hidden') == d)['MAE'][0]:.3f}")
    print(f"without graph: mean of three seeds {D['nograph'].sum() / tot:.3f}, seed 0 {D['nograph_seed0'].sum() / tot:.3f}")
    rng = np.random.default_rng(0)
    d = D.group_by("service_date", "hour").agg(pl.col("n").sum(), (pl.col("nograph") - pl.col("l1")).sum().alias("g"))
    ds = d["service_date"].unique().sort().to_list(); L = len(ds)
    idx = [(rng.integers(0, L, L // 7 + 1)[:, None] + np.arange(7)).ravel()[:L] % L for _ in range(5000)]
    for h in range(24):
        x = dict((r[0], (r[1], r[2])) for r in d.filter(pl.col("hour") == h).select("service_date", "n", "g").iter_rows())
        n = np.array([x.get(s, (0, 0))[0] for s in ds], float); g = np.array([x.get(s, (0, 0))[1] for s in ds], float)
        lo, hi = np.percentile([g[i].sum() / n[i].sum() for i in idx], [2.5, 97.5])
        print(f"hour {h:2d}: n {int(n.sum()):8d} gain {g.sum() / n.sum():+.2f} s [{lo:+.2f}, {hi:+.2f}] days with a gain {(g > 0).sum()}/{(n > 0).sum()}")
