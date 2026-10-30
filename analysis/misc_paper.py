"""Robustness on common rows (incl. L1 model), Rashvand pitfall, pooled seed-mean bias / within-120."""
import numpy as np, polars as pl
from bus_eta.evaluate import load_common
def seeds(m, n=3): return [m] + [f"{m}_s{k}" for k in range(1, n)]
D = [0, 25, 50, 75, 90]
ms = [f"analysis/{m}_drop{d}" for m in ["stgnn_mta", "stgnn_mta_q", "gwnet_mta", "stgnn_mta_qsdrop"] for d in D] + ["seq_mta", "mta_cal"]
df = load_common(ms); y = df["y"].to_numpy()
print("robustness rows", df.height)
for m in ms: print(f"  {m}: {np.abs(df[m].to_numpy() - y).mean():.3f}")
df = load_common(["analysis/rashvand_mlp", "analysis/rashvand_mlp_mtalabel", "mta"]).filter(pl.col("h") == 1)
y = df["y"].to_numpy(); mta = df["mta"].to_numpy()
for m in ["analysis/rashvand_mlp", "analysis/rashvand_mlp_mtalabel"]:
    p = df[m].to_numpy()
    print(f"{m} (h1, n={df.height}): vs GPS MAE {np.abs(p-y).mean():.2f} RMSE {np.sqrt(((p-y)**2).mean()):.2f} | vs MTA MAE {np.abs(p-mta).mean():.2f} RMSE {np.sqrt(((p-mta)**2).mean()):.2f}")
M = seeds("stgnn_mta_q")
df = load_common(M + ["mta", "mta_cal", "hist_avg", "lgbm_mta"]); y = df["y"].to_numpy()
for m in M + ["mta", "mta_cal", "hist_avg", "lgbm_mta"]:
    e = df[m].to_numpy() - y
    print(f"{m}: n={df.height} MAE {np.abs(e).mean():.3f} median bias {np.median(e):+.2f} within60 {np.mean(np.abs(e)<=60)*100:.2f} within120 {np.mean(np.abs(e)<=120)*100:.2f}")
print("test days", df["service_date"].n_unique(), df["service_date"].min(), df["service_date"].max())
