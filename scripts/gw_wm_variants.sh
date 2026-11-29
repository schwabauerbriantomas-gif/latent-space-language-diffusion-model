#!/usr/bin/env bash
# World-model training variants for the FourRoom MDLM (same 3000 steps, same data seed), evaluated by the held-out pipeline
# proxy (sequential decode of 4 future frames, agent-cell hit) printed at the end of training. Then the hierarchical planner
# (100 configs, budget 25) runs on the models listed in EVAL (space-separated tags).
set -u
cd /mnt/d/latent-space-language-diffusion-model
PY=/home/schwabauer/.venvs/embed-server/bin/python
S=/home/schwabauer/.hermes/profiles/deepharness/cache/scratch
EVAL=${EVAL:-"A_plannerMask B_anneal AB_planner_anneal"}
while IFS='|' read -r tag opts; do
  [ -z "$tag" ] && continue
  echo "=== train $tag : $opts  ($(date -u +%H:%M))"
  $PY -u scripts/gridworld_hier.py --steps 3000 --configs 1 --budget 1 --variants hier --tag "$tag" --save "$S/gwh_$tag.pt" $opts > results/gw_wm_$tag.log 2>&1
  echo "exit $? $(grep -E 'held-out pipeline' results/gw_wm_$tag.log | tail -1 | cut -c1-160)"
done <<EOF
A_plannerMask|--mask-mode planner
B_anneal|--anneal 0.3
C_dynw10|--dyn-w 10
AB_planner_anneal|--mask-mode planner --anneal 0.3
ABC_all|--mask-mode planner --anneal 0.3 --dyn-w 10
EOF
for tag in $EVAL; do
  echo "=== eval hier $tag  ($(date -u +%H:%M))"
  $PY -u scripts/gridworld_hier.py --load "$S/gwh_$tag.pt" --configs 100 --variants hier --tag "${tag}_hier" > results/gridworld_hier_${tag}_hier.log 2>&1
  echo "exit $? $(grep -E 'hier \{' results/gridworld_hier_${tag}_hier.log | tail -1 | cut -c1-240)"
done
echo "WM VARIANTS DONE $(date -u +%H:%M)"
