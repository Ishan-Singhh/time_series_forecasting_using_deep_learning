#!/bin/bash
# Submit PBS jobs one at a time: each is submitted only after the previous one has left the queue
# (no held jobs, no -W depend chains). Runs on the login node, detached:
#   setsid nohup bash jobs/submit_seq.sh gpu [job id to wait for first] > jobs/logs/submit_seq_gpu.log 2>&1 &
#   setsid nohup bash jobs/submit_seq.sh cpu [job id to wait for first] > jobs/logs/submit_seq_cpu.log 2>&1 &
# Bash reads a script while running it, so run a copy if this file may be edited meanwhile
# (REPO=$PWD bash <copy> ...).
# A training plan is resubmitted (up to 3 times) until all its runs have predictions; plan runs that
# are already done are skipped by stgnn.pbs.
cd "${REPO:-$(dirname "$0")/..}"
say() { echo "$(date '+%F %T') $*"; }
wait_job() { while qstat "$1" > /dev/null 2>&1; do sleep 300; done; say "job $1 left the queue"; }
submit() { local id; id=$(qsub "$@") || { say "qsub failed: $*"; return 1; }; say "submitted ${id%%.*}: $*"; wait_job "${id%%.*}"; }
plan_done() {   # plan_done <plan> <preds dir>: every run in the plan has predictions
  local name rest
  while read -r name rest; do
    [[ -z "$name" || $name == \#* ]] && continue
    [[ -f $2/$name.parquet || -f $2/analysis/$name.parquet ]] || return 1
  done < "$1"
}
run_plan() {    # run_plan <plan> <preds dir> [extra -v vars]
  for try in 1 2 3; do
    plan_done "$1" "$2" && { say "$1: all runs done"; return 0; }
    submit -v "PLAN=$1,MIN_FREE_GB=16,WAIT_H=12,RETRIES=4${3:+,$3}" jobs/stgnn.pbs
  done
  plan_done "$1" "$2" || { say "$1: still incomplete after 3 submissions, stopping"; exit 1; }
}
P=data/processed/preds
case "$1" in
  cpu)   # LightGBM split comparison, after the random-split LightGBM job (28231)
    wait_job ${2:-28231}
    for try in 1 2 3; do   # the booster is saved: if the job ran out of time while predicting, only rescore it
      [[ -f $P/analysis/lgbm_mta_randsplit_m.parquet ]] && break
      submit -v PART=lgbm_rand_pred jobs/revision_cpu.pbs
    done
    [[ -f $P/analysis/lgbm_mta_randsplit_m.parquet ]] || { say "lgbm_mta_randsplit_m missing, stopping"; exit 1; }
    submit -v SCRIPT=revision_split,ARGS=lgbm,LOGTAG=lgbm analysis/verify.pbs ;;
  gpu)   # GPU work one job at a time, then the result scripts that need it
    # two lanes in parallel (one per GPU): cold start after job $2, and part 2 right away
    ( wait_job ${2:-28235}; run_plan jobs/plans/rev_coldstart.txt $P ) &
    ( run_plan jobs/plans/rev_gpu2.txt $P ) &
    wait
    for p in rev_coldstart rev_gpu2; do
      plan_done jobs/plans/$p.txt $P || { say "$p incomplete, stopping"; exit 1; }
    done
    run_plan jobs/plans/rev_full.txt ${P}_full BUS_ETA_EVAL_FRAC=1
    submit jobs/latency.pbs
    submit -v SCRIPT=revision_gpu,BUS_ETA_EVAL_FRAC=1 analysis/verify.pbs
    submit -v SCRIPT=revision_split,ARGS=graph,LOGTAG=graph analysis/verify.pbs ;;
esac
say "sequence $1 finished"
