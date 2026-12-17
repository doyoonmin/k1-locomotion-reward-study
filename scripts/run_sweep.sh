#!/usr/bin/env bash
# Sequential sweep after baseline. No source edits: all changes are CLI overrides.
cd /workspace/cyclo_mjlab
L=logs/sweep_runs; Q=$L/queue.log
RUNROOT=logs/rsl_rl/k1_rev2_velocity
TASK=Cyclo-Velocity-Flat-K1-Rev2-v0
B_OPT="--env.rewards.action-rate-l2.weight -0.02"
log(){ echo "[queue] $(date '+%F %T') $*" | tee -a $Q; }

# Saved weight of action_rate_l2 in a run's params/env.yaml
saved_weight(){ awk '/^  action_rate_l2:/{f=1} f&&/weight:/{print $2; exit}' "$1/params/env.yaml" 2>/dev/null; }
saved_seed(){ awk '/^seed:/{print $2; exit}' "$1/params/agent.yaml" 2>/dev/null; }
run_dir(){ ls -d $RUNROOT/*_"$1" 2>/dev/null | tail -1; }

train(){ # name iters seed extra...
  local name=$1 it=$2 seed=$3; shift 3
  log "START $name (iters=$it seed=$seed $*)"
  python scripts/reinforcement_learning/train.py $TASK \
    --env.scene.num-envs 4096 --agent.max-iterations $it --agent.seed $seed \
    --agent.run-name $name --agent.logger tensorboard "$@" > $L/$name.log 2>&1
  local rc=$?
  local d; d=$(run_dir $name)
  log "END   $name exit=$rc dir=$d saved_weight=$(saved_weight $d) saved_seed=$(saved_seed $d)"
  return $rc
}

# 1) Wait for baseline launcher to finish
log "waiting for baseline to finish"
while pgrep -f "^bash logs/baseline_runs/run_baseline.sh" >/dev/null; do sleep 60; done
log "baseline finished: $(tail -1 logs/baseline_runs/launcher.log)"

# 2) 10-iteration B smoke test; gate the sweep on the saved weight
train test_B_arate-0.02_s42_10it 10 42 $B_OPT
w=$(saved_weight "$(run_dir test_B_arate-0.02_s42_10it)")
if [ "$w" != "-0.02" ]; then
  log "ABORT: B smoke test saved weight='$w' (expected -0.02). Sweep not started."
  exit 1
fi
log "B smoke test OK: saved action_rate_l2 weight=$w"

# 3) Sweep: continue even if one run fails
train A_default_s43 3000 43
train A_default_s44 3000 44
for s in 42 43 44; do
  train B_arate-0.02_s$s 3000 $s $B_OPT
  w=$(saved_weight "$(run_dir B_arate-0.02_s$s)")
  [ "$w" = "-0.02" ] && log "CHECK B_arate-0.02_s$s weight OK ($w)" || log "CHECK B_arate-0.02_s$s weight MISMATCH ($w)"
done
log "ALL DONE"
