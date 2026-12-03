#!/usr/bin/env bash
# wm_demos_v2_chain.sh — runs AFTER wm_retrain_chain2.sh (waits for its end-of-chain marker; ONE GPU process at a time):
# re-render the three demo videos with the v2 generator (scripts/gridworld_hier_video2.py: numbered plan instead of fat
# arrows, the imagined rollout t+1..t+6 animated as a ghost agent + the model's imagined observation per step, an execution
# frame comparing the imagined t+1 with the real move, an info column and the two level-1 alternatives).
# Same episode configs as v1 (rng seed 5), same planner arguments; output names overwrite the v1 files so the HF card links stay valid.
PY=/home/schwabauer/.venvs/embed-server/bin/python      # torch + CUDA (data stage)
PYR=/home/schwabauer/.venvs/trading/bin/python          # matplotlib (render stage) + /usr/bin/ffmpeg
CK=checkpoints/worldmodel
FR=~/.hermes/profiles/deepharness/cache/scratch/gwh_v2_frames   # PNG frames on ext4, removed after each video
cd "$(dirname "$0")/.." || exit 1
LOG=results/wm_retrain_chain2.log

run() {  # run <name> <cmd...>
  local name=$1; shift
  echo "[$(date -u +%H:%M:%SZ)] START $name"
  "$@" > "results/wm_r2_${name}.log" 2>&1; local rc=$?
  echo "[$(date -u +%H:%M:%SZ)] END   $name — exit $rc"
  return $rc
}

while [ -z "$SKIP_WAIT" ] && ! grep -q "WM_RETRAIN_CHAIN2_DONE" "$LOG" 2>/dev/null; do sleep 60; done   # SKIP_WAIT=1 -> run now
echo "[$(date -u +%H:%M:%SZ)] ===== wm_demos_v2_chain: ${SKIP_WAIT:+SKIP_WAIT set — running alongside chain 2 by explicit request; }GPU stage starts ====="
mkdir -p $CK/demos

vid() {  # vid <name> <planner args...>
  local name=$1; shift
  run demo2_${name}_data   $PY  -u scripts/gridworld_hier_video2.py --stage data   --json $CK/demos/${name}.json "$@"
  run demo2_${name}_render $PYR -u scripts/gridworld_hier_video2.py --stage render --json $CK/demos/${name}.json --out $CK/demos/${name}.mp4 --frames $FR --fps 5
  rm -rf $FR
}
[ -f $CK/gwh_G8_tp05_r2.pt ] && vid rolled_head_fourroom --models $CK/gwh_G8_tp05_r2.pt --score dyn --dyn-roll --dyn-head mean --path-w 0.3 \
    --caption "MDLM como world model jerárquico (estilo H-JEPA, FourRoom tp05) · cabeza rodable conjunta · ckpt de referencia reentrenado 2026-12-02"
[ -f $CK/gwh_E3_tp05_r2.pt ] && vid decode_fourroom --models $CK/gwh_E3_tp05_r2.pt --score exp --path-w 0.3 \
    --caption "MDLM como world model jerárquico (estilo H-JEPA, FourRoom tp05) · observaciones decodificadas, backbone tokens-only · ckpt de referencia 2026-12-02"
[ -f $CK/gwh_G8_tp05_s1_r2.pt ] && vid rolled_head_fourroom_seed1 --models $CK/gwh_G8_tp05_s1_r2.pt --score dyn --dyn-roll --dyn-head mean --path-w 0.3 \
    --caption "MDLM como world model jerárquico (estilo H-JEPA, FourRoom tp05) · cabeza rodable conjunta, semilla 1 · ckpt de referencia reentrenado 2026-12-02"

ls -la $CK/demos/*.mp4 2>/dev/null
echo "[$(date -u +%H:%M:%SZ)] ===== WM_DEMOS_V2_DONE ====="
