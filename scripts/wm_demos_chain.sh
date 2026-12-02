#!/usr/bin/env bash
# wm_demos_chain.sh — runs AFTER wm_retrain_chain.sh (waits for its end-of-chain marker; ONE GPU process at a time):
#   1. export the training episode pools of every published backbone   -> checkpoints/worldmodel/data/*.npz
#   2. render the demo videos of the retrained reference checkpoints    -> checkpoints/worldmodel/demos/*.mp4 (+ .json)
# Videos are FourRoom only: scripts/gridworld_hier_video.py hardcodes the FourRoom walls and V = 15.
# Nothing here goes through git (checkpoints/**/ is ignored); the whole checkpoints/worldmodel/ folder is what
# gets uploaded to the Hugging Face repo under worldmodel/.
PY=/home/schwabauer/.venvs/embed-server/bin/python      # torch + CUDA (data stage)
PYR=/home/schwabauer/.venvs/trading/bin/python          # matplotlib (render stage) + /usr/bin/ffmpeg
CK=checkpoints/worldmodel
cd "$(dirname "$0")/.." || exit 1
CHAIN_LOG=results/wm_retrain_chain.log

run() {  # run <name> <cmd...>
  local name=$1; shift
  echo "[$(date -u +%H:%M:%SZ)] START $name"
  "$@" > "results/wm_r2_${name}.log" 2>&1; local rc=$?
  echo "[$(date -u +%H:%M:%SZ)] END   $name — exit $rc"
  return $rc
}

while ! grep -q "WM_RETRAIN_CHAIN_DONE" "$CHAIN_LOG" 2>/dev/null; do sleep 60; done
echo "[$(date -u +%H:%M:%SZ)] ===== wm_demos_chain: retrain chain finished, GPU free ====="

# 1) training episode pools (exact data per backbone; deterministic from env + distractor_tp + seed)
run export_pools $PY -u scripts/wm_export_pools.py

# 2) demo videos: 3 episodes (short / mid / long) each, 4 fps
mkdir -p $CK/demos
vid() {  # vid <name> <planner args...>
  local name=$1; shift
  run demo_${name}_data   $PY  -u scripts/gridworld_hier_video.py --stage data   --out $CK/demos/${name}.mp4 --json $CK/demos/${name}.json "$@"
  run demo_${name}_render $PYR -u scripts/gridworld_hier_video.py --stage render --out $CK/demos/${name}.mp4 --json $CK/demos/${name}.json "$@"
}
[ -f $CK/gwh_G8_tp05_r2.pt ] && vid rolled_head_fourroom --models $CK/gwh_G8_tp05_r2.pt --score dyn --dyn-roll --dyn-head mean --path-w 0.3 \
    --caption "MDLM world model - rolled joint head (FourRoom tp05, reference ckpt retrained 2026-12-02)"
[ -f $CK/gwh_E3_tp05_r2.pt ] && vid decode_fourroom --models $CK/gwh_E3_tp05_r2.pt --score exp --path-w 0.3 \
    --caption "MDLM world model - decoded observations, tokens-only backbone (FourRoom tp05, reference ckpt retrained 2026-12-02)"
[ -f $CK/gwh_G8_tp05_s1_r2.pt ] && vid rolled_head_fourroom_seed1 --models $CK/gwh_G8_tp05_s1_r2.pt --score dyn --dyn-roll --dyn-head mean --path-w 0.3 \
    --caption "MDLM world model - rolled joint head (FourRoom tp05, seed 1, reference ckpt retrained 2026-12-02)"

ls -la $CK/demos/*.mp4 2>/dev/null
echo "[$(date -u +%H:%M:%SZ)] ===== WM_DEMOS_DONE ====="
