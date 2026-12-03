#!/usr/bin/env bash
# Push, tokens-only backbones: does weighting the BLOCK cell in the token loss teach the generative readout to imagine pushes?
#   baseline = the E3 r2 recipe (planner2 + anneal 0.3 + dyn-w 10, 3,000 steps) at seeds 1, 2 (seed 0 exists: gwh_E3_push2_r2.pt)
#   weighted = the same + --dist-w 10 (the AGENT cell already weighs 10 through --dyn-w; the block cell weighed 1) at seeds 0, 1, 2
# Then (a) push-conditional imagination (wm_push_cond.py: block cell on the transitions where the block moves) and
#      (b) the paper's decode planning protocol in Push (100 configs, budget 30, --score exp --path-w 0.3).
# One GPU process at a time. Markers: WM_PUSHW_TRAIN_DONE, WM_PUSHW_DONE.
set -u
cd /mnt/d/latent-space-language-diffusion-model
PY=/home/schwabauer/.venvs/embed-server/bin/python; CK=checkpoints/worldmodel; L=results/wm_pushw_chain.log
run() { name=$1; shift; echo "[$(date -u +%H:%M:%SZ)] $name" | tee -a $L; "$@" > results/wm_pushw_$name.log 2>&1; echo "[$(date -u +%H:%M:%SZ)] $name exit $?" | tee -a $L; }
for s in 1 2; do
  run train_E3_push2_s$s $PY -u scripts/gridworld_hier.py --steps 3000 --mask-mode planner2 --anneal 0.3 --dyn-w 10 \
      --env push --distractor-tp 0.05 --seed $s --variants none --configs 1 --budget 1 \
      --tag E3_push2_s${s}_r2 --save $CK/gwh_E3_push2_s${s}_r2.pt
done
for s in 0 1 2; do
  run train_E3_push2_s${s}_dw10 $PY -u scripts/gridworld_hier.py --steps 3000 --mask-mode planner2 --anneal 0.3 --dyn-w 10 --dist-w 10 \
      --env push --distractor-tp 0.05 --seed $s --variants none --configs 1 --budget 1 \
      --tag E3_push2_s${s}_r2_dw10 --save $CK/gwh_E3_push2_s${s}_r2_dw10.pt
done
echo "===== WM_PUSHW_TRAIN_DONE ====="
run pushcond $PY -u scripts/wm_push_cond.py --readout decode --n-ep 1200 --out results/wm_push_cond_decode_pushw.json \
    --models $CK/gwh_E3_push2_r2.pt $CK/gwh_E3_push2_s1_r2.pt $CK/gwh_E3_push2_s2_r2.pt \
             $CK/gwh_E3_push2_s0_r2_dw10.pt $CK/gwh_E3_push2_s1_r2_dw10.pt $CK/gwh_E3_push2_s2_r2_dw10.pt
for m in "s0 $CK/gwh_E3_push2_r2.pt" "s1 $CK/gwh_E3_push2_s1_r2.pt" "s2 $CK/gwh_E3_push2_s2_r2.pt" \
         "s0dw10 $CK/gwh_E3_push2_s0_r2_dw10.pt" "s1dw10 $CK/gwh_E3_push2_s1_r2_dw10.pt" "s2dw10 $CK/gwh_E3_push2_s2_r2_dw10.pt"; do set -- $m; tag=$1; ck=$2
  run eval_E3_push2_$tag $PY -u scripts/gridworld_hier.py --steps 0 --load $ck --env push --distractor-tp 0.05 --configs 100 --budget 30 \
      --variants hier --score exp --path-w 0.3 --tag E3_push2_${tag}_pw_exp
done
echo "===== WM_PUSHW_DONE ====="
