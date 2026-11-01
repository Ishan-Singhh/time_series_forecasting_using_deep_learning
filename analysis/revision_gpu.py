"""Revision: results of the new GPU runs, full test (BUS_ETA_EVAL_FRAC=1).

  routegraph  L1 model on the per-route graph (no shared segments, no cross-route edges, adaptive
              adjacency within a route) against the shared graph and no graph; overall, by horizon,
              and by whether the target's segment is shared by several routes
  coldstart   transductive encoders with unknown-segment vectors on the six held-out routes
  tgcn        T-GCN with three seeds
"""
import numpy as np
import polars as pl

from bus_eta.config import EVAL_FRAC, INTERIM
from bus_eta.evaluate import load_common
from bus_eta.features import stop_segments
from paired_paper_lib import A, HO, run, seeds

assert EVAL_FRAC == 1.0, "run with BUS_ETA_EVAL_FRAC=1"
M, L1, SEQ, RG = seeds("stgnn_mta_q"), seeds("stgnn_mta"), seeds("seq_mta"), A("stgnn_mta_routegraph")

print("== routegraph")
run("shared graph vs per-route graph", L1, RG, bands=True)
run("per-route graph vs no graph", RG, SEQ, bands=True)
run("shared graph vs no graph", L1, SEQ)
df = load_common(L1 + RG + SEQ + ["mta"])
mae = lambda d, ms: float(np.mean([(d[m] - d["y"]).abs().mean() for m in ms]))  # noqa: E731
for m in RG:
    print(f"  {m}: {(df[m] - df['y']).abs().mean():.3f}")
s, r, n = mae(df, SEQ), mae(df, RG), mae(df, L1)
print(f"no graph {s:.3f}, per-route graph {r:.3f}, shared graph {n:.3f}: graph gain {s - n:.3f} s, of which "
      f"within-route {s - r:.3f} s and sharing across routes {r - n:.3f} s ({100 * (r - n) / (s - n):.0f}%)")
nodes = pl.read_parquet(INTERIM / "graph" / "nodes.parquet", columns=["node", "n_routes"])
seg = stop_segments().with_columns(pl.col("stop_idx").cast(pl.Int32)).collect().join(
    nodes.with_columns(pl.col("node").cast(pl.Int64)), on="node")
d = (df.with_columns((pl.col("k") + pl.col("h")).cast(pl.Int32).alias("stop_idx"))
     .join(seg, on=["trip_id", "stop_idx"], how="left")
     .with_columns(pl.when(pl.col("n_routes") > 1).then(pl.lit("shared segment")).otherwise(pl.lit("one-route segment"))
                   .alias("kind")))
for (k,), g in d.group_by("kind", maintain_order=True):
    s, r, n = mae(g, SEQ), mae(g, RG), mae(g, L1)
    print(f"  target reached through a {k} (n={g.height:,}): no graph {s:.2f}, per-route {r:.2f}, shared {n:.2f}; "
          f"gain per-route {s - r:+.2f}, shared {s - n:+.2f}")

print("\n== coldstart (held-out routes)")
U, GU = A("stgnn_mta_ho_ablunk"), A("gwnet_mta_ho_ablunk")
for lab, a in [("ours transductive + unknown", U), ("gwnet + unknown", GU)]:
    run(f"{lab} vs no graph", a, A("seq_mta_ho_abl"), routes=HO)
    run(f"{lab} vs no graph, inductive inputs", a, A("seq_mta_v2_ho_abl"), routes=HO)
    run(f"{lab} vs inductive", a, A("stgnn_mta_v2ind_ho_abl"), routes=HO)
run("ours transductive + unknown vs without", U, A("stgnn_mta_ho_abl"), routes=HO)
run("gwnet + unknown vs without", GU, A("gwnet_mta_ho_abl"), routes=HO)
df = load_common(U + GU + A("stgnn_mta_ho_abl") + A("gwnet_mta_ho_abl") + A("seq_mta_ho_abl") + ["mta", "mta_cal"], HO)
for lab, ms in [("ours + unknown", U), ("gwnet + unknown", GU), ("ours, no unknown", A("stgnn_mta_ho_abl")),
                ("gwnet, no unknown", A("gwnet_mta_ho_abl")), ("no graph", A("seq_mta_ho_abl")), ("mta_cal", ["mta_cal"])]:
    per = [(df[m] - df["y"]).abs().mean() for m in ms]
    e = df.select([((pl.col(m) - pl.col("y")) ** 2).mean().sqrt() for m in ms]).to_numpy().mean()
    print(f"  {lab}: MAE {np.mean(per):.2f} +- {np.std(per, ddof=1) if len(per) > 1 else 0:.2f} RMSE {e:.1f} "
          f"skill {100 * (1 - np.mean(per) / (df['mta_cal'] - df['y']).abs().mean()):.1f}% (n={df.height:,})")
for (r,), g in df.group_by("route_id", maintain_order=True):
    print(f"  {r}: ours+unk {mae(g, U):.2f} gwnet+unk {mae(g, GU):.2f} no graph {mae(g, A('seq_mta_ho_abl')):.2f}")

print("\n== tgcn, 3 seeds")
T = seeds("tgcn_mta")
run("tgcn vs mta", T, ["mta"])
run("q vs tgcn", M, T)
run("tgcn vs a3tgcn", T, seeds("a3tgcn_mta"))
df = load_common(T + ["mta", "mta_cal"])
per = [(df[m] - df["y"]).abs().mean() for m in T]
print(f"  tgcn per seed {', '.join(f'{x:.3f}' for x in per)}; mean {np.mean(per):.2f} +- {np.std(per, ddof=1):.2f}; "
      f"RMSE {df.select([((pl.col(m) - pl.col('y')) ** 2).mean().sqrt() for m in T]).to_numpy().mean():.1f}; "
      f"within60 {np.mean([100 * ((df[m] - df['y']).abs() <= 60).mean() for m in T]):.1f}; "
      f"skill {100 * (1 - np.mean(per) / (df['mta_cal'] - df['y']).abs().mean()):.1f}%")
