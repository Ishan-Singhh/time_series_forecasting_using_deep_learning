"""Deployment cost of the main model (stgnn_mta_q): inference time per 5-minute bin, split into
the graph encoder (once per bin, whole network) and the trip decoder (all departures of the bin),
on the GPU and on 4 CPU threads; plus training time and memory from the training logs.

Timings are wall-clock medians over 200 test bins with at least 100 departures. The GPU is shared
with other users' jobs, so GPU times are upper bounds.

    python analysis/latency.py      (on a GPU node)
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

import bus_eta.models.stgnn as S

NAME = "stgnn_mta_q"


def timed(fn, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - t


@torch.no_grad()
def bench(device, threads=4, n_bins=200):
    torch.set_num_threads(threads)
    src = json.loads((S.MODELS / f"{NAME}.json").read_text())["args"]
    meta = json.loads((S.NN / "stats.json").read_text())
    test = S.Split("test", src["no_mta"], meta["tok_num"])
    state = S.NetworkState(device)
    n_nodes = state.n_nodes
    model = S.STETA(n_nodes, len(meta["route_map"]), test.issue_x.shape[1], test.tok_x.shape[2], S.load_supports(device),
                    use_graph=True, quantiles=src["quantiles"]).to(device)
    model.load_state_dict(torch.load(S.MODELS / f"{NAME}.pt", map_location=device))
    model.eval()
    sizes = test.bin_ranges[:, 1] - test.bin_ranges[:, 0]
    pick = np.random.default_rng(0).choice(np.flatnonzero(sizes >= 100), n_bins, replace=False)
    enc, full, n_iss = [], [], []
    for j, i in enumerate(pick):
        s, e = test.bin_ranges[i]
        b = S.to_device(test, np.arange(s, e), device)
        w = state.window(b["bin"][:1])
        _, te = timed(lambda: model.graph(w), device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, tf = timed(lambda: model(b, state), device)
        if j >= 5:   # warm-up
            enc.append(te); full.append(tf); n_iss.append(e - s)
    enc, full, n_iss = map(np.array, (enc, full, n_iss))
    dec = np.maximum(full - enc, 0)
    print(f"{device.type} ({threads} threads): departures per bin median {np.median(n_iss):.0f}; per bin: encoder "
          f"{1e3 * np.median(enc):.1f} ms, encoder + decoder {1e3 * np.median(full):.1f} ms (p90 {1e3 * np.percentile(full, 90):.1f}); "
          f"decoder per departure {1e3 * np.median(dec / n_iss):.3f} ms", flush=True)


def training_cost():
    for f in sorted(Path("jobs/logs").glob("stgnn_*.log")):
        txt = f.read_text(errors="ignore")
        m = re.search(rf"^{NAME}: ([\d,]+) params.*$", txt, re.M)
        if not m:
            continue
        part = txt[m.start():].split("wrote test predictions")[0]
        ep = [float(x) for x in re.findall(r"^epoch\s+\d+ .*\((\d+)s", part, re.M)]
        gpu = re.findall(r"GPU peak ([\d.]+) GiB", part)
        print(f"{f.name}: {m.group(1)} parameters; {len(ep)} epochs, {sum(ep) / 3600:.2f} h in all "
              f"(median epoch {np.median(ep):.0f} s); GPU peak {max(map(float, gpu)) if gpu else float('nan')} GiB")
        break


if __name__ == "__main__":
    training_cost()
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))
        bench(torch.device("cuda"))
    bench(torch.device("cpu"), threads=4, n_bins=60)
