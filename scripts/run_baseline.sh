#!/usr/bin/env bash
# Baseline training launcher: try 4096 envs, fall back to 2048 on CUDA OOM.
cd /workspace/cyclo_mjlab
LOGDIR=logs/baseline_runs
run() {
  local n=$1 log=$LOGDIR/baseline_n$1.log
  echo "[launcher] $(date '+%F %T') start num-envs=$n" | tee -a $LOGDIR/launcher.log
  python scripts/reinforcement_learning/train.py Cyclo-Velocity-Flat-K1-Rev2-v0 \
    --env.scene.num-envs $n --agent.max-iterations 3000 --agent.seed 42 \
    --agent.run-name baseline --agent.logger tensorboard 2>&1 | tee $log
  local rc=${PIPESTATUS[0]}
  echo "[launcher] $(date '+%F %T') num-envs=$n exit=$rc" | tee -a $LOGDIR/launcher.log
  if [ $rc -ne 0 ] && grep -qiE "out of memory|OutOfMemory|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation" $log; then
    return 2
  fi
  return $rc
}
run 4096; rc=$?
if [ $rc -eq 2 ]; then echo "[launcher] OOM at 4096 -> retry 2048" | tee -a $LOGDIR/launcher.log; run 2048; fi
