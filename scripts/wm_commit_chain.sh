#!/usr/bin/env bash
# wm_commit_chain.sh — measure --commit-steps 6 (Brian, 2026-12-02: "si son válidos hasta el paso 6 que simplemente ejecute
# la secuencia completa y la re evaluación sea al llegar a ese punto"): the chosen plan is executed open loop up to its imagined
# length, every executed step is checked against the imagined agent cell (a mismatch aborts the sequence and replans).
# Same 100 configs as the receipts on the three retrained tp05 backbones WITH --agent-mask --adaptive, NEW tags *_am_ad_c6.
# Pauses the Doom job of the other session for the duration (ONE GPU process at a time) and resumes it at the end.
PY=/home/schwabauer/.venvs/embed-server/bin/python
CK=checkpoints/worldmodel
cd "$(dirname "$0")/.." || exit 1
PAUSED=()
resume() { for p in "${PAUSED[@]}"; do kill -CONT "$p" 2>/dev/null && echo "[$(date -u +%H:%M:%SZ)] SIGCONT $p"; done; }
trap resume EXIT
for p in $(cat results/wm_retrain_paused_pids.txt 2>/dev/null); do
  if ps -o stat= -p "$p" 2>/dev/null | grep -q "^[RS]"; then kill -STOP "$p" && PAUSED+=("$p") && echo "[$(date -u +%H:%M:%SZ)] SIGSTOP $p (Doom, other session)"; fi
done
sleep 3
for s in "" _s1 _s2; do
  tag=E3_tp05${s}_r2
  echo "[$(date -u +%H:%M:%SZ)] START eval_${tag}_am_ad_c6"
  $PY -u scripts/gridworld_hier.py --steps 0 --load $CK/gwh_${tag}.pt --env fourroom --distractor-tp 0.05 --configs 100 --budget 25 \
      --variants hier --score exp --path-w 0.3 --agent-mask --adaptive --commit-steps 6 --tag ${tag}_pw_exp_am_ad_c6 > results/wm_r2_eval_${tag}_am_ad_c6.log 2>&1
  echo "[$(date -u +%H:%M:%SZ)] END   eval_${tag}_am_ad_c6 — exit $?"
done
echo "[$(date -u +%H:%M:%SZ)] ===== WM_COMMIT_DONE ====="
