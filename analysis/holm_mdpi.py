"""Holm correction over every paired test behind the Urban Science manuscript: the family of the
earlier version (revision_cpu.py "holm") plus the arrival-definition, delay and rider tests.

    python analysis/holm_mdpi.py > analysis/holm_mdpi.log
"""
import re
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent
NEW = ("arrival_point_manhattan_full", "delay_manhattan_full", "rider_manhattan_full", "rider_manhattan_full_publish")
tests = []
old = sorted(V.glob("*_full.log")) + sorted(V.glob("*_full_*.log")) + sorted(V.glob("revision_split_*.log"))
for f in old:
    if f.stem in NEW or f.stem.endswith("_holm"):
        continue
    for line in f.read_text().splitlines():
        m = re.search(r"p=([0-9.e+-]+)\s*$", line)
        if m and "DM-fs" not in line and ("[" in line or re.search(r", seed \d+:", line)):
            tests.append((f.stem, line.split(" n=")[0], float(m[1])))
print(f"earlier family: {len(tests)} tests")
for s in NEW:
    n0, sec, band = len(tests), "", ""
    for line in (V / f"{s}.log").read_text().splitlines():
        if line.startswith("###"):
            sec = line[4:].split(":")[0]
        if m := re.match(r"\[(h?\S+)\] (without|with)", line):
            band = f"[{m[1]}] {m[2]}"
        if s.startswith("rider"):
            if m := re.match(r"(h=\d vs \w+): (.*)", line):
                tests += [(s, f"{m[1]} {c}", float(p)) for c, p in re.findall(r"(\w+) [+-][\d.]+ \(\d+%, ([\d.e+-]+)\)", m[2])]
        elif s.startswith("arrival"):
            tests += [(s, f"{line.split(' n=')[0].strip()} {c}", float(p)) for c, p in re.findall(r"\| (\S+) [^|]*? p=([\d.e+-]+)", line)]
        elif m := re.match(r"\s+(.*) p=([\d.e+-]+)\s*$", line):
            tests.append((s, f"{sec} {band} {m[1]}", float(m[2])))
    print(f"{s}: {len(tests) - n0} tests")
p = np.array([t[2] for t in tests])
order = np.argsort(p, kind="stable")
adj = np.empty_like(p)
adj[order] = np.maximum.accumulate(np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order]))
print(f"{len(p)} tests; raw p < 0.05: {(p < 0.05).sum()}; Holm-adjusted p < 0.05: {(adj < 0.05).sum()}")
for i in order:
    if 1e-6 < p[i]:
        print(f"  {tests[i][0]} | {tests[i][1]}: p={p[i]:.2g} Holm {adj[i]:.2g}" + (" <- no longer < 0.05" if p[i] < 0.05 <= adj[i] else ""))
