#!/usr/bin/env bash
# wm_agentmask_chain.sh — the "cheap experiment" (approved 2026-12-02): does forbidding imagined TELEPORTS fix the decode arm?
# Diagnosis (scripts/wm_teleport_diag.py): with decoded observations 21 % of the imagined transitions put the agent on a
# non-adjacent cell (goalward, at t+2 after no-op actions); the planner trusts them, picks wall-bump chunks and loops.
# --agent-mask (gridworld_hier.py) restricts the agent cell of every decoded future frame to the cells reachable in one
# step from the previous frame (support of the dynamics only; WHERE the agent goes stays the model's decision).
# Same eval as the receipts (100 configs, hier, --score exp --path-w 0.3) on the three retrained tp05 backbones; NEW tags
# *_am, the receipts are never touched. Also: the decode demo video with the mask + its teleport diagnostic.
# Waits for chain 2 (ONE GPU process at a time).
PY=/home/schwabauer/.venvs/embed-server/bin/python
CK=checkpoints/worldmodel
cd "$(dirname "$0")/.." || exit 1
LOG=results/wm_retrain_chain2.log
[ -z "$SKIP_WAIT" ] && until grep -q "WM_RETRAIN_CHAIN2_DONE" $LOG 2>/dev/null; do sleep 60; done
echo "[$(date -u +%H:%M:%SZ)] chain 2 done — agent-mask experiment starts"
for s in "" _s1 _s2; do
  tag=E3_tp05${s}_r2
  echo "[$(date -u +%H:%M:%SZ)] START eval_${tag}_am"
  $PY -u scripts/gridworld_hier.py --steps 0 --load $CK/gwh_${tag}.pt --env fourroom --distractor-tp 0.05 --configs 100 --budget 25 \
      --variants hier --score exp --path-w 0.3 --agent-mask --tag ${tag}_pw_exp_am > results/wm_r2_eval_${tag}_am.log 2>&1
  echo "[$(date -u +%H:%M:%SZ)] END   eval_${tag}_am — exit $?"
done
echo "[$(date -u +%H:%M:%SZ)] START demo_decode_am (data stage, ~70 s)"
$PY -u scripts/gridworld_hier_video2.py --stage data --models $CK/gwh_E3_tp05_r2.pt --score exp --path-w 0.3 --agent-mask \
    --caption "decode t+1..t+6 desde el backbone tokens-only · sin teletransportes (--agent-mask)" \
    --json $CK/demos/decode_fourroom_am.json --out $CK/demos/decode_fourroom_am.mp4 > results/wm_r2_demo2_decode_am_data.log 2>&1
echo "[$(date -u +%H:%M:%SZ)] END   demo_decode_am — exit $?"
$PY scripts/wm_teleport_diag.py > results/wm_teleport_diag_am.txt 2>&1
echo "[$(date -u +%H:%M:%SZ)] ===== WM_AGENTMASK_DONE ====="
