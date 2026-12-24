# Every bus a traffic probe: multi-step bus arrival prediction on the MTA network

When a bus leaves a stop, we predict its arrival time at each of the next 20 stops. We then
score those predictions against the arrivals the buses actually made, and against the
predictions MTA Bus Time published at the same moment. The data covers all Manhattan bus
routes from 1 March to 11 October 2026 (225 service days). Brooklyn is used as a
replication borough. All inputs are open data.

The model treats every bus as a traffic probe. Its graph nodes are stop-to-stop road
segments, shared by every route that drives them. A graph encoder summarises the last
hour of network state. A Transformer over the bus's downstream stops then predicts
quantiles of a correction to a real-time profile estimate.

## Main results (Manhattan, full test period)

The test period is 1 September to 11 October 2026 (41 days). All models are scored on the
same 102.4M predictions. Neural models show the mean ± sd over 3 seeds.

| Model | MAE (s) |
|---|---|
| **Ours** (segment graph + Transformer decoder, quantile head) | **96.73 ± 0.11** |
| Graph WaveNet, same decoder | 96.96 ± 0.06 |
| DCRNN / T-GCN / A3T-GCN, same decoder | 97.71 / 97.88 / 97.99 |
| Ours without the graph | 98.96 ± 0.12 |
| LightGBM | 99.16 |
| Historical average | 115.43 |
| MTA's prediction, recalibrated on the training data | 116.22 |
| MTA's prediction, as published | 117.96 |

Source: `data/processed/results_full/final_seeds.csv`.

- **Against MTA:** 18% lower MAE than MTA's published predictions, better on all 41 test
  days (paired daily Wilcoxon tests, Holm-corrected).
- **Graph:** the segment graph adds 2.0 s. At least 0.5 s of that comes from sharing
  segments across routes; the rest is the bus's own route (per-route graph control).
- **Against Graph WaveNet:** our model matches it or does slightly better. The 0.23 s lead
  is significant on paired daily tests, but not under a Diebold–Mariano test that allows
  for correlation between days (p = 0.07).
- **Missing data:** the variant trained with hidden observations loses only 1.4 s with 90%
  of network observations missing.
- **Unseen routes:** an inductive encoder that uses physical segment attributes works on
  routes with no training labels.
- **Prediction intervals:** after split-conformal recalibration on a held-out late-August
  sample, nominal 90% intervals cover 89.3% of arrivals.
- **Brooklyn:** the results replicate, at 17.0% lower MAE than MTA's published predictions.
- **Evaluation pitfalls:**
  - Scoring against the feed's own predicted arrival times understates the error by 9.8 s.
  - A random train–test split overstates accuracy by 2.6 s, mostly because it trains on
    the test days themselves.

The scripts in [`analysis/`](analysis) recompute these numbers from the saved predictions; their
logs are next to them.

## Data

| Source | Use |
|---|---|
| MTA Bus Time GTFS-realtime archive ([parquet.gtfsrt.io](http://parquet.gtfsrt.io)): vehicle positions, trip updates, alerts | GPS tracks, ground truth, MTA's published predictions |
| MTA static GTFS, one version per schedule pick (A6–D6) | trips, shapes, stop patterns, schedules |
| Open-Meteo hourly weather; school and holiday calendar; major events | context features |
| OpenStreetMap traffic signals; NYC DOT bus lanes | segment attributes (inductive encoder) |

**Ground truth comes from GPS, not from the feed.**
- Each position is projected onto the trip's shape. The time the bus crossed a point 10 m
  before each stop is interpolated between the two positions on either side of it.
- Crossings interpolated over gaps longer than 90 s are discarded.
- The feed's own "arrival" times are partly MTA predictions, so they are not used as labels
  (see the evaluation pitfalls above).

**Causal inputs only.** The issue time is the timestamp of the GPS position that revealed
the departure. Every input, including the network state and MTA's prediction, is what a
real-time system had at that moment.

**Fixed chronological split** (`config.SPLITS`):

| Split | Dates | Use |
|---|---|---|
| Train | 1 March – 31 July | model training (20% hash sample of departures, 76.4M targets) |
| Validation | 1–31 August | early stopping (10% hash sample) |
| Calibration | 16–31 August | conformal calibration (a further, disjoint 20% hash sample) |
| Test | 1 September – 11 October | scoring only; never used for early stopping or tuning |

The raw and processed data live under `data/`, which is not tracked in git. Everything can be
rebuilt from the public sources with the commands below.

## Repository layout

```
src/bus_eta/
  config.py          paths, borough, split dates, H = 20, scoring fraction, n_cpus()
  parallel.py        per-day process pool sized to the PBS allocation
  fetch_rt.py        GTFS-RT download from the archive (resumable)               [login node]
  fetch_static.py    static GTFS: current snapshot or archived versions          [login node]
  context.py         hourly weather and daily calendar                           [login node]
  segment_attrs.py   traffic signals (OSM) and bus lanes (NYC DOT) per segment   [login node]
  geo.py             local projection, numba kernels for distance along a shape
  static_gtfs.py     trips, stop patterns, stop distances, service dates per pick
  graph.py           shared-segment graph: flow and corridor edges (--per-route control)
  arrivals.py        observed stop arrivals and departures from GPS (ground truth)
  samples.py         one row per observed departure: targets for the next 20 stops, MTA
                     prediction in force, real-time profile estimate, bus state
  network_state.py   (5-minute bin, segment, feature) tensor, filed by when each traversal was revealed
  features.py        long (issue x horizon) table for the tree models
  data_check.py      data-quality report for a borough (run before training a new one)
  evaluate.py        common-support scoring by horizon band, day-bootstrap intervals
  paired.py          paired daily-MAE Wilcoxon tests between seed-averaged models
  uncertainty.py     interval coverage, width, pinball loss
  conformal.py       split conformal recalibration of the quantile intervals (CQR)
  error_analysis.py  error by time of day, day type, rain, SBS vs local, alerts, route
  mta_grace.py       MTA comparison with 30 / 60 s grace windows
  figures.py         result figures -> docs/figures/
  models/
    baselines.py     schedule, real-time profile, MTA, recalibrated MTA
    hist_avg.py      historical average (no live information)
    lgbm.py          LightGBM over all horizons (with / without MTA input; split pitfalls)
    rashvand_mlp.py  re-implementation of a published next-stop NYC model
    stgnn_data.py    dense per-issue packs for the neural models (nn/, nn_v2/)
    stgnn.py         our model and the encoder baselines (no graph, DCRNN, Graph WaveNet,
                     T-GCN, A3T-GCN, STAEformer, ConvLSTM), training and evaluation
jobs/                PBS scripts (usage notes at the top of each) and GPU run plans (plans/)
analysis/            statistical tests and extra analyses behind the reported numbers, with their logs
```

## Setup

```bash
source /apps/anaconda3/bin/activate bus_eta     # Python >= 3.11
pip install -e .
```

Compute nodes have no internet access, so downloads run on the login node. Everything else
runs as PBS jobs, submitted from the repository root. Each script lists its options in its
header comment.

## Reproducing the results

The default borough is Manhattan. To run any step on Brooklyn, prefix it with
`BUS_ETA_BOROUGH=brooklyn` (or pass it with `qsub -v`). Brooklyn data goes to
`data/brooklyn/`.

**1. Download (login node).**

```bash
nohup python -m bus_eta.fetch_rt --start 2026-03-01 --end 2026-10-12 > jobs/logs/fetch.log 2>&1 &
python -m bus_eta.fetch_static     # snapshot of the current schedule; rerun after each new pick
python -m bus_eta.context --start 2026-03-01 --end 2026-10-11
python -m bus_eta.segment_attrs --fetch
```

MTA serves only its current static GTFS, so the Manhattan picks A6–D6 are the snapshots
kept in `data/raw/gtfs_static/`. For Brooklyn, `fetch_static --archived` rebuilds every
version listed in `config.py` from the archive.

**2. Static tables, graph and segment attributes (CPU node).**

```bash
qsub -v MOD=static_gtfs jobs/cpu.pbs
qsub -v MOD=graph jobs/cpu.pbs
qsub -v MOD=segment_attrs jobs/cpu.pbs
```

**3. Ground truth, samples, network state and neural packs.**

```bash
qsub jobs/rebuild.pbs               # arrivals -> samples -> network_state -> packs (nn, nn_v2)
```

**4. Baselines and LightGBM.**

```bash
qsub jobs/lgbm.pbs
```

**5. Neural models (GPU).** Each plan file lists runs, one per line, and `stgnn.pbs` skips
runs that are already done. The final Manhattan runs are in `jobs/plans/final_*.txt`.

```bash
qsub -v PLAN=jobs/plans/final_a.txt jobs/stgnn.pbs
qsub -v VARIANTS="stgnn_mta_q",SEEDS="0 1 2" jobs/stgnn.pbs      # a single model, 3 seeds
```

**6. Scoring on the full test period.**

```bash
qsub -v PART=packs jobs/rescore_full.pbs       # ground truth, baselines, test packs
qsub -v PART=models jobs/rescore_full.pbs      # historical average, LightGBM, MLP
qsub -v PLAN=jobs/plans/full_manhattan.txt jobs/stgnn.pbs
qsub jobs/post_full.pbs                        # tables, paired tests, intervals, figures
```

Results go to `data/processed/results_full/` and figures to `docs/figures/`.

**7. Reported numbers.** Each script in `analysis/` recomputes one part of the reported numbers
and writes the log next to it:

```bash
qsub -v SCRIPT=paired_paper,BUS_ETA_EVAL_FRAC=1 analysis/verify.pbs
```

**8. Publication delay (Manhattan).** The same pipeline with every bus position known only from
the moment the feed published it (data in `data/publish/`):

```bash
qsub jobs/variant.pbs                                      # data, packs and baselines
qsub -v STEPS="hist lgbm" jobs/variant.pbs                 # historical average, LightGBM
```

Then train with `jobs/plans/publish_*.txt` and score with `jobs/plans/publish_full_*.txt`.
`analysis/delay.py` compares both settings, `analysis/arrival_point.py` tests other definitions
of arrival, and `analysis/rider.py` computes missed buses and waiting times.

`jobs/submit_seq.sh` submits a queue of jobs one at a time, without dependency chains.
