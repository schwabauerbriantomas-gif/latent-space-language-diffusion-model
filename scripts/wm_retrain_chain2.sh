#!/usr/bin/env bash
# wm_retrain_chain2.sh — seeds 1 and 2 for the three reference checkpoints whose first retraining (2026-12-02) came out
# below the paper: E3 tp35 (decode planning fell into the weak basin — held-out proxy 0.14 vs the paper's 0.86) and the
# rolled-head backbones of Push and Door (44 % / 73 % vs the paper's 87 % / 100 % — run-to-run variance the paper could
# not see with n = 1). Runs after wm_demos_chain.sh (waits for its end marker; ONE GPU process at a time). Same rules as
# chain 1: persistent checkpoints/worldmodel/, *_r2 tags, never overwrites the paper's receipts.
PY=/home/schwabauer/.venvs/embed-server/bin/python
CK=checkpoints/worldmodel
cd "$(dirname "$0")/.." || exit 1

run() {  # run <name> <cmd...>
  local name=$1; shift
  echo "[$(date -u +%H:%M:%SZ)] START $name"
  "$@" > "results/wm_r2_${name}.log" 2>&1; local rc=$?
  echo "[$(date -u +%H:%M:%SZ)] END   $name — exit $rc"
  return $rc
}

while ! grep -q "WM_DEMOS_DONE" results/wm_demos_chain.log 2>/dev/null; do sleep 60; done
echo "[$(date -u +%H:%M:%SZ)] ===== wm_retrain_chain2 (seeds): demos finished, GPU free ====="

# ---- trainings (seed 1 and 2 of each)
for s in 1 2; do
  run train_E3_tp35_s$s $PY -u scripts/gridworld_hier.py --steps 3000 --mask-mode planner2 --anneal 0.3 --dyn-w 10 \
      --env fourroom --distractor-tp 0.35 --seed $s --variants none --configs 1 --budget 1 \
      --tag E3_tp35_s${s}_r2 --save $CK/gwh_E3_tp35_s${s}_r2.pt
  run train_G8_push2_s$s $PY -u scripts/gridworld_hier.py --steps 6000 --mask-mode planner2 --anneal 0.3 --dyn-w 10 \
      --dyn-head mean --dyn-joint --dyn-fullmask --env push --distractor-tp 0.05 --seed $s --variants none --configs 1 --budget 1 \
      --tag G8_push2_s${s}_r2 --save $CK/gwh_G8_push2_s${s}_r2.pt
  run train_G8_door4_s$s $PY -u scripts/gridworld_hier.py --steps 6000 --mask-mode planner2 --anneal 0.3 --dyn-w 10 \
      --dyn-head mean --dyn-joint --dyn-fullmask --env door --distractor-tp 0.05 --seed $s --variants none --configs 1 --budget 1 \
      --tag G8_door4_s${s}_r2 --save $CK/gwh_G8_door4_s${s}_r2.pt
done

# ---- training episode pools for the new seeds (re-exports all pools; deterministic)
run export_pools $PY -u scripts/wm_export_pools.py

# ---- rolled-head planning on the new Push / Door backbones
for s in 1 2; do
  run eval_head_push2_s${s}_r2 $PY -u scripts/gridworld_hier.py --steps 0 --load $CK/gwh_G8_push2_s${s}_r2.pt --dyn-head mean \
      --env push --distractor-tp 0.05 --configs 100 --budget 30 --variants hier --score dyn --dyn-roll --path-w 0.3 \
      --tag head_push2_s${s}_r2_roll_pw0.3
  run eval_head_door4_s${s}_r2 $PY -u scripts/gridworld_hier.py --steps 0 --load $CK/gwh_G8_door4_s${s}_r2.pt --dyn-head mean \
      --env door --distractor-tp 0.05 --configs 100 --budget 25 --variants hier --score dyn --dyn-roll --path-w 0.3 \
      --tag head_door4_s${s}_r2_roll_pw0.3
done

# ---- decode planning on the new E3 tp35 backbones (slow: ~40 min each)
for s in 1 2; do
  run eval_E3_tp35_s${s}_r2 $PY -u scripts/gridworld_hier.py --steps 0 --load $CK/gwh_E3_tp35_s${s}_r2.pt \
      --env fourroom --distractor-tp 0.35 --configs 100 --budget 25 --variants hier --score exp --path-w 0.3 \
      --tag E3_tp35_s${s}_r2_pw_exp
done

run summary $PY -u scripts/wm_retrain_summary.py
echo "[$(date -u +%H:%M:%SZ)] ===== WM_RETRAIN_CHAIN2_DONE ====="
