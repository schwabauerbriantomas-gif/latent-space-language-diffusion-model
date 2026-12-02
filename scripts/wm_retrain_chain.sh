#!/usr/bin/env bash
# wm_retrain_chain.sh — retrain every world model of the paper "Reading a Masked Diffusion Language Model as
# a World Model" (gridworld line) for the Hugging Face release, and re-evaluate it with the paper's planner settings.
#
# What these checkpoints ARE: reference weights retrained on 2026-12-02 from the released scripts with the recorded
# arguments (results/*.json "args"). What they are NOT: the exact weights behind Tables 1-2 (those were not kept);
# re-training lands in different basins (paper, Section 5), so every re-evaluated number is written to NEW tags
# (*_r2) next to the paper's receipt, never over it.
#
# Rules (skills wsl-gpu-jobs / lsdm-mdlm): ONE GPU process at a time (sequential chain); checkpoints go to a
# persistent directory (checkpoints/worldmodel/, git-ignored: checkpoints/**/ never via git — HF for public ones),
# never to the Hermes cache scratch (24 h pruning deleted the original weights); never edit this file while it runs.
PY=/home/schwabauer/.venvs/embed-server/bin/python
CK=checkpoints/worldmodel
mkdir -p "$CK"
cd "$(dirname "$0")/.." || exit 1

run() {  # run <name> <cmd...>  -> results/wm_r2_<name>.log, prints START/END with exit code
  local name=$1; shift
  echo "[$(date -u +%H:%M:%SZ)] START $name"
  "$@" > "results/wm_r2_${name}.log" 2>&1; local rc=$?
  echo "[$(date -u +%H:%M:%SZ)] END   $name — exit $rc"
  return $rc
}

# environment table: tag | env | distractor_tp | budget   (paper: FourRoom tp05 / tp35, Push (data v2 = current recipe), Door)
ENVS=(
  "tp05 fourroom 0.05 25"
  "tp35 fourroom 0.35 25"
  "push2 push 0.05 30"
  "door4 door 0.05 25"
)

echo "[$(date -u +%H:%M:%SZ)] ===== wm_retrain_chain: $(hostname) $(date -u +%Y-%m-%d) ====="

# ---------------- Phase A1: tokens-only backbones (E3 recipe: planner2 + anneal 0.3 + dyn-w 10, 3,000 steps)
for row in "${ENVS[@]}"; do set -- $row; e=$1; env=$2; tp=$3; b=$4
  run train_E3_$e $PY -u scripts/gridworld_hier.py --steps 3000 --mask-mode planner2 --anneal 0.3 --dyn-w 10 \
      --env $env --distractor-tp $tp --seed 0 --variants none --configs 1 --budget 1 \
      --tag E3_${e}_r2 --save $CK/gwh_E3_${e}_r2.pt
done
# multi-seed row of Table 2 (FourRoom tp05): seeds 1 and 2
for s in 1 2; do
  run train_E3_tp05_s$s $PY -u scripts/gridworld_hier.py --steps 3000 --mask-mode planner2 --anneal 0.3 --dyn-w 10 \
      --env fourroom --distractor-tp 0.05 --seed $s --variants none --configs 1 --budget 1 \
      --tag E3_tp05_s${s}_r2 --save $CK/gwh_E3_tp05_s${s}_r2.pt
done

# ---------------- Phase A2: joint-head backbones (G8 recipe: + dyn-head mean + dyn-joint + dyn-fullmask, 6,000 steps)
for row in "${ENVS[@]}"; do set -- $row; e=$1; env=$2; tp=$3; b=$4
  run train_G8_$e $PY -u scripts/gridworld_hier.py --steps 6000 --mask-mode planner2 --anneal 0.3 --dyn-w 10 \
      --dyn-head mean --dyn-joint --dyn-fullmask --env $env --distractor-tp $tp --seed 0 --variants none --configs 1 --budget 1 \
      --tag G8_${e}_r2 --save $CK/gwh_G8_${e}_r2.pt
done
run train_G8_tp05_s1 $PY -u scripts/gridworld_hier.py --steps 6000 --mask-mode planner2 --anneal 0.3 --dyn-w 10 \
    --dyn-head mean --dyn-joint --dyn-fullmask --env fourroom --distractor-tp 0.05 --seed 1 --variants none --configs 1 --budget 1 \
    --tag G8_tp05_s1_r2 --save $CK/gwh_G8_tp05_s1_r2.pt

# ---------------- Phase A3: JEPA baselines (jepa2 trains and evaluates in one run; readouts sym + sym_exp, path-w 0.3)
for row in "${ENVS[@]}"; do set -- $row; e=$1; env=$2; tp=$3; b=$4
  run jepa_$e $PY -u scripts/gridworld_hier_jepa2.py --steps 3000 --env $env --distractor-tp $tp \
      --configs 100 --budget $b --path-w 0.3 --variants jepa_hier_sym,jepa_hier_sym_exp \
      --tag jepa_${e}_r2 --save $CK/gwj2_${e}_r2.pt
done
for s in 1 2; do
  run jepa_tp05_s$s $PY -u scripts/gridworld_hier_jepa2.py --steps 3000 --env fourroom --distractor-tp 0.05 \
      --configs 100 --budget 25 --path-w 0.3 --variants jepa_hier_sym,jepa_hier_sym_exp --seed $s \
      --tag jepa_tp05_s${s}_r2 --save $CK/gwj2_tp05_s${s}_r2.pt
done

# ---------------- Phase A4: latent predictors on the frozen backbones (train + evaluate; .pt moved to $CK)
pred() {  # pred <name> <backbone.pt> <env> <tp> <budget> <ctx>
  local name=$1 bb=$2 env=$3 tp=$4 b=$5 ctx=$6
  [ -f "$bb" ] || { echo "[$(date -u +%H:%M:%SZ)] SKIP $name — missing $bb"; return 1; }
  run pred_$name $PY -u scripts/gridworld_hier_mdlm_pred.py --load "$bb" --env $env --distractor-tp $tp --ctx $ctx \
      --steps 3000 --configs 100 --budget $b --path-w 0.3 --tag $name
  [ -f "results/gridworld_hier_${name}.pt" ] && mv -f "results/gridworld_hier_${name}.pt" "$CK/${name}.pt"
}
for row in "${ENVS[@]}"; do set -- $row; e=$1; env=$2; tp=$3; b=$4
  pred mdlm_pred3_${e}_r2 $CK/gwh_G8_${e}_r2.pt $env $tp $b 3      # Table 2 latent arm (3-frame regime)
done
pred mdlm_pred_tp05_r2      $CK/gwh_G8_tp05_r2.pt    fourroom 0.05 25 1   # Table 1: joint-head backbone, 1-frame regime
pred mdlm_pred3_E3s1_r2     $CK/gwh_E3_tp05_s1_r2.pt fourroom 0.05 25 3   # Table 1: tokens-only backbone, 3-frame regime
pred mdlm_pred_E3s1_r2      $CK/gwh_E3_tp05_s1_r2.pt fourroom 0.05 25 1   # Table 1: tokens-only backbone, 1-frame regime

# ---------------- Phase B1: imagination proxy for every backbone (held-out pipeline, ~1 min each)
for f in $CK/gwh_*_r2.pt; do n=$(basename "$f" .pt); run diag_$n $PY -u scripts/gridworld_wm_diag.py --model "$f"; done

# ---------------- Phase B2: rolled-head planning (G8 backbones, ~10 min each)
for row in "${ENVS[@]}"; do set -- $row; e=$1; env=$2; tp=$3; b=$4
  [ -f $CK/gwh_G8_${e}_r2.pt ] && run eval_head_${e}_r2 $PY -u scripts/gridworld_hier.py --steps 0 --load $CK/gwh_G8_${e}_r2.pt \
      --dyn-head mean --env $env --distractor-tp $tp --configs 100 --budget $b --variants hier --score dyn --dyn-roll \
      --path-w 0.3 --tag head_${e}_r2_roll_pw0.3
done
run eval_head_tp05_s1_r2 $PY -u scripts/gridworld_hier.py --steps 0 --load $CK/gwh_G8_tp05_s1_r2.pt --dyn-head mean \
    --env fourroom --distractor-tp 0.05 --configs 100 --budget 25 --variants hier --score dyn --dyn-roll --path-w 0.3 \
    --tag head_tp05_s1_r2_roll_pw0.3

# ---------------- Phase C: decode planning on the tokens-only backbones (7,500 forwards/decision — the slow one, last)
for row in "${ENVS[@]}"; do set -- $row; e=$1; env=$2; tp=$3; b=$4
  [ -f $CK/gwh_E3_${e}_r2.pt ] && run eval_E3_${e}_r2 $PY -u scripts/gridworld_hier.py --steps 0 --load $CK/gwh_E3_${e}_r2.pt \
      --env $env --distractor-tp $tp --configs 100 --budget $b --variants hier --score exp --path-w 0.3 \
      --tag E3_${e}_r2_pw_exp
done
for s in 1 2; do
  run eval_E3_tp05_s${s}_r2 $PY -u scripts/gridworld_hier.py --steps 0 --load $CK/gwh_E3_tp05_s${s}_r2.pt \
      --env fourroom --distractor-tp 0.05 --configs 100 --budget 25 --variants hier --score exp --path-w 0.3 \
      --tag E3_tp05_s${s}_r2_pw_exp
done

# ---------------- Summary: retrained numbers next to the paper's
run summary $PY -u scripts/wm_retrain_summary.py
echo "[$(date -u +%H:%M:%SZ)] ===== WM_RETRAIN_CHAIN_DONE ====="
