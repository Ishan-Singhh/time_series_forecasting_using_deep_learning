"""Revision: the split pitfall with every model split the same way (25% scoring sample).

  random    LightGBM (size-matched, 76.35M targets) and the L1 graph model (3 seeds, same size),
            both trained on departures drawn at random from all months except the scored 25%
  blocked   LightGBM trained on whole days: the scored days (every other test day) are never
            trained on, the other test days are; scored on the 25% sample of those days

Every comparison is on rows where MTA's published prediction exists; pairs that involve the
blocked model are restricted to its scored days.

    python analysis/revision_split.py          (BUS_ETA_EVAL_FRAC unset: the 25% sample)
"""
import polars as pl

from bus_eta.config import EVAL_FRAC
from bus_eta.features import BLOCKED_TEST_DAYS
from bus_eta.evaluate import load_common
from paired_paper_lib import A, run, seeds

assert EVAL_FRAC == 0.25, "the random-split models are scored on the 25% sample only"
M, L1, Q = seeds("stgnn_mta_q"), seeds("stgnn_mta"), seeds("stgnn_mta_qsdrop")
RL, RG, BL, OLD = ["analysis/lgbm_mta_randsplit_m"], A("stgnn_mta_randsplit"), ["analysis/lgbm_mta_blocked"], ["analysis/lgbm_mta_randsplit"]
CH = ["lgbm_mta"]

print("== random split, size-matched: inflation of each model, and the ranking under each split")
run("lgbm random(matched) vs lgbm chrono", RL, CH, bands=True)
run("lgbm random(old, 80.5M) vs lgbm random(matched)", OLD, RL)
run("graph L1 random vs graph L1 chrono", RG, L1, bands=True)
run("[chrono] graph L1 vs lgbm", L1, CH)
run("[random] graph L1 vs lgbm", RG, RL, bands=True)
run("[mixed, as in the paper] lgbm random vs graph L1 chrono", RL, L1)
run("graph L1 random vs mta_cal", RG, ["mta_cal"])
df = load_common(RL + RG + CH + L1 + ["mta", "mta_cal"])
for lab, ms in [("lgbm chrono", CH), ("lgbm random", RL), ("graph L1 chrono", L1), ("graph L1 random", RG), ("mta_cal", ["mta_cal"])]:
    mae = sum((df[m] - df["y"]).abs().mean() for m in ms) / len(ms)
    print(f"  {lab}: pooled MAE {mae:.3f} on {df.height:,} rows")

print("\n== blocked by whole days (scored days only)")
print(f"scored days: {len(BLOCKED_TEST_DAYS)} ({BLOCKED_TEST_DAYS[0]} .. {BLOCKED_TEST_DAYS[-1]}, every other test day)")
# run() scores the rows common to its models; the blocked model only predicts its scored days
run("lgbm blocked vs lgbm chrono", BL, CH, bands=True)
run("lgbm random vs lgbm blocked", RL, BL, bands=True)
run("graph L1 random vs lgbm blocked", RG, BL)
run("[blocked days] lgbm blocked vs graph L1 chrono", BL, L1)
run("[blocked days] lgbm blocked vs q chrono", BL, M)
run("[blocked days] lgbm chrono vs graph L1 chrono", CH, L1)
df = load_common(BL + RL + RG + CH + L1 + M + ["mta"])
assert set(df["service_date"].unique().to_list()) <= set(BLOCKED_TEST_DAYS), "blocked rows outside the scored days"
for lab, ms in [("lgbm chrono", CH), ("lgbm blocked", BL), ("lgbm random", RL), ("graph L1 chrono", L1),
                ("graph L1 random", RG), ("q chrono", M)]:
    mae = sum((df[m] - df["y"]).abs().mean() for m in ms) / len(ms)
    print(f"  {lab}: pooled MAE {mae:.3f} on {df.height:,} rows of {df['service_date'].n_unique()} days")
