#!/usr/bin/env bash
# wm_adaptive_chain.sh — measure --adaptive (Brian, 2026-12-02: "si alcanza el goal detenga los pasos... es cómputo
# desperdiciado"): level 1 imagines min(3, distance-to-goal) frames and level 2 is skipped when a level-1 chunk already ends
# at the goal. Same 100 configs as the receipts, on the three retrained tp05 backbones WITH --agent-mask (the decode arm that
# works), NEW tags *_am_ad. Pauses the Doom job of the other session for the duration (same GPU policy as the retraining
# chains: ONE GPU process at a time) and resumes it at the end. Also the adaptive demo video + the teleport diagnostic.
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
  echo "[$(date -u +%H:%M:%SZ)] START eval_${tag}_am_ad"
  $PY -u scripts/gridworld_hier.py --steps 0 --load $CK/gwh_${tag}.pt --env fourroom --distractor-tp 0.05 --configs 100 --budget 25 \
      --variants hier --score exp --path-w 0.3 --agent-mask --adaptive --tag ${tag}_pw_exp_am_ad > results/wm_r2_eval_${tag}_am_ad.log 2>&1
  echo "[$(date -u +%H:%M:%SZ)] END   eval_${tag}_am_ad — exit $?"
done
echo "[$(date -u +%H:%M:%SZ)] START demo_decode_am_ad (data stage)"
$PY -u scripts/gridworld_hier_video2.py --stage data --models $CK/gwh_E3_tp05_r2.pt --score exp --path-w 0.3 --agent-mask --adaptive \
    --caption "decode t+1..t+k desde el backbone tokens-only · sin teletransportes · horizonte adaptativo (--agent-mask --adaptive)" \
    --json $CK/demos/decode_fourroom_am_ad.json --out $CK/demos/decode_fourroom_am_ad.mp4 > results/wm_r2_demo2_decode_am_ad_data.log 2>&1
echo "[$(date -u +%H:%M:%SZ)] END   demo_decode_am_ad — exit $?"
$PY scripts/wm_teleport_diag.py > results/wm_teleport_diag_am_ad.txt 2>&1
echo "[$(date -u +%H:%M:%SZ)] ===== WM_ADAPTIVE_DONE ====="
