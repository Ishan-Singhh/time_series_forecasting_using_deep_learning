# Extra decimals for values that round ambiguously at the printed precision (full test, Manhattan).
import numpy as np, polars as pl
from bus_eta.evaluate import load_common
df = load_common(["mta_cal", "stgnn_mta_q", "stgnn_mta_q_s1", "stgnn_mta_q_s2", "lgbm_mta"])
y = df["y"].to_numpy()
print(f"mta_cal median bias {np.median(df['mta_cal'].to_numpy() - y):+.4f}")
h1 = df.filter(pl.col("h") == 1); y1 = h1["y"].to_numpy()
print(f"h1 n={h1.height}: q MAE (mean over seeds) {np.mean([np.abs(h1[m].to_numpy() - y1).mean() for m in ['stgnn_mta_q','stgnn_mta_q_s1','stgnn_mta_q_s2']]):.4f}; "
      f"lgbm {np.abs(h1['lgbm_mta'].to_numpy() - y1).mean():.4f}")
