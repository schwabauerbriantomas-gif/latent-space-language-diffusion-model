#!/usr/bin/env bash
# Second batch of world-model variants: planner2 masking (cell-wise partial frames, what the unmasking shows), anneal,
# agent-only loss weight. Same 3000 steps / data seed; proxy = held-out pipeline agent-cell hit.
set -u
cd /mnt/d/latent-space-language-diffusion-model
PY=/home/schwabauer/.venvs/embed-server/bin/python
S=/home/schwabauer/.hermes/profiles/deepharness/cache/scratch
while IFS='|' read -r tag opts; do
  [ -z "$tag" ] && continue
  echo "=== train $tag : $opts  ($(date -u +%H:%M))"
  $PY -u scripts/gridworld_hier.py --steps 3000 --configs 1 --budget 1 --variants hier --tag "$tag" --save "$S/gwh_$tag.pt" $opts > results/gw_wm_$tag.log 2>&1
  echo "exit $? $(grep -E 'held-out pipeline' results/gw_wm_$tag.log | tail -1 | cut -c1-160)"
done <<EOF
D_planner2_anneal|--mask-mode planner2 --anneal 0.3
E_planner2_anneal_agentw10|--mask-mode planner2 --anneal 0.3 --dyn-w 10
F_anneal_agentw10|--anneal 0.3 --dyn-w 10
EOF
for tag in ${EVAL:-ABC_all D_planner2_anneal E_planner2_anneal_agentw10 F_anneal_agentw10}; do
  [ -f "$S/gwh_$tag.pt" ] || { echo "no model $tag"; continue; }
  echo "=== eval hier $tag  ($(date -u +%H:%M))"
  $PY -u scripts/gridworld_hier.py --load "$S/gwh_$tag.pt" --configs 100 --variants hier --tag "${tag}_hier" > results/gridworld_hier_${tag}_hier.log 2>&1
  echo "exit $? $(grep -E 'hier \{' results/gridworld_hier_${tag}_hier.log | tail -1 | cut -c1-240)"
done
echo "WM VARIANTS 2 DONE $(date -u +%H:%M)"
