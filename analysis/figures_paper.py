"""Rebuild every paper figure's numbers on the main table's rows (figures.py), and print them
so the numbers quoted in the text can be checked against the figures."""
import sys
import polars as pl
from bus_eta import figures
from bus_eta.figures import CACHE
sys.argv = ["figures", "--recompute"]
figures.main()
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_cols(20)
for name in ["horizon", "robustness", "permutation", "tod"]:
    print(f"\n== {name}\n", pl.read_csv(CACHE / f"{name}.csv"))
m = pl.read_csv(CACHE / "map.csv").filter(pl.col("n") >= figures.MIN_N_SEG)
print(f"\n== map: {m.height} segments with >= {figures.MIN_N_SEG} predictions; graph helps on "
      f"{100 * (m['gain'] > 0).mean():.1f}%; median {m['gain'].median():+.2f} s; worse by > 1 s on "
      f"{100 * (m['gain'] < -1).mean():.1f}%")
print("\n== trip\n", pl.read_csv(CACHE / "trip.csv"))
