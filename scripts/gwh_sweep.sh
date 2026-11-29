#!/usr/bin/env bash
# Sweep of the imaginary context windows of the hierarchical MDLM planner (same trained world model, no retraining).
# 40 configs (seed 123, first 40 of the 100) x budget 25. Each line: tag | options. Results -> results/gridworld_hier_<tag>.json/.log
set -u
cd /mnt/d/latent-space-language-diffusion-model
PY=/home/schwabauer/.venvs/embed-server/bin/python
S=/home/schwabauer/.hermes/profiles/deepharness/cache/scratch
MODEL=${MODEL:-$S/gwh_v4t.pt}
N=${N:-40}
while IFS='|' read -r tag opts; do
  [ -z "$tag" ] && continue
  echo "=== $tag : $opts  ($(date -u +%H:%M))"
  $PY -u scripts/gridworld_hier.py --load "$MODEL" --configs $N --budget 25 --variants hier --tag "$tag" $opts > results/gridworld_hier_$tag.log 2>&1
  echo "exit $? $(grep -E 'hier \{' results/gridworld_hier_$tag.log | tail -1 | cut -c1-240)"
done <<EOF
s0_base|--
s1_k1|--k-top 1
s8_r2|--rounds-ar 2
s3_w0|--subgoal-w 0
s4_w1|--subgoal-w 1.0
s2_k5|--k-top 5
s5_final5|--commit final --H2 5
s7_ctx2_h4|--ctx-f 2 --commit all --H2 4
s6_ctx2_final6|--ctx-f 2 --commit final --H2 6
EOF
echo "SWEEP DONE $(date -u +%H:%M)"
