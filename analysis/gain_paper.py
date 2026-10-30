"""Graph gain by hour of day and by segment (L1 with vs without graph, seed-averaged), on the
main table's rows (MTA prediction present). Mirrors figures.build_tod / build_map."""
import numpy as np, polars as pl
from bus_eta.evaluate import load_common
def seeds(m, n=3): return [m] + [f"{m}_s{k}" for k in range(1, n)]
A, B = seeds("stgnn_mta"), seeds("seq_mta")
df = load_common(A + B + ["mta"]).with_columns(
    pl.mean_horizontal([(pl.col(s) - pl.col("y")).abs() for s in A]).alias("g"),
    pl.mean_horizontal([(pl.col(s) - pl.col("y")).abs() for s in B]).alias("s"))
print("rows", df.height)
tod = (df.with_columns(pl.col("tod_hour").floor().cast(pl.Int8).alias("hour")).group_by("hour")
       .agg(pl.len().alias("n"), (pl.col("s") - pl.col("g")).mean().alias("gain")).sort("hour"))
print(tod.to_pandas().to_string(index=False))
print(df.columns)
from bus_eta.features import stop_segments
from bus_eta.figures import MIN_N_SEG
d = df.with_columns((pl.col("k") + pl.col("h")).cast(pl.Int32).alias("stop_idx")).select("trip_id", "stop_idx", "g", "s")
seg = stop_segments().with_columns(pl.col("stop_idx").cast(pl.Int32)).collect()
per = d.join(seg, on=["trip_id", "stop_idx"], how="inner").group_by("node").agg(
    pl.len().alias("n"), (pl.col("s") - pl.col("g")).mean().alias("gain"))
ok = per.filter(pl.col("n") >= MIN_N_SEG)
print(f"segments with >= {MIN_N_SEG} predictions: {ok.height} of 2111; graph helps on {100*(ok['gain']>0).mean():.1f}%; "
      f"median gain {ok['gain'].median():+.2f} s; worse by > 1 s on {100*(ok['gain']<-1).mean():.1f}%")
