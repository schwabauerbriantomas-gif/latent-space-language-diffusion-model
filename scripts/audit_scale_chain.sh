#!/usr/bin/env bash
# Scale run after the r45 chain: best recipe x 60K optimizer steps (~1B tokens seen, ~5.6 h at 3.0 opt/s).
# Waits for the running `audit_ab_chain.sh r45` (by its log's "chain done" line) so nothing overlaps on the GPU.
# Recipe = R4 (v6 intra-doc, u uniform, dropout 0, no WD on 1-d params, specials protected).
# --epochs 8 so that 60K opt steps fit (v6 has ~8.5K opt steps per epoch).
set -u
cd /mnt/d/latent-space-language-diffusion-model
PY=/home/schwabauer/.venvs/embed-server/bin/python
export HF_HOME=/mnt/c/Users/Brian/.cache/huggingface HF_HUB_OFFLINE=1
while ! grep -q "chain done" results/audit_chain_r45.log 2>/dev/null; do sleep 120; done
echo "### $(date -u +%FT%TZ) train r6_scale (60K steps)"
$PY -u scripts/train_v5.py --tag r6_scale --max-steps 60000 --epochs 8 --eval-every 2000 --batch-size 32 --accum 4 \
    --t-dist uniform --dropout 0.0 --no-wd-1d --data data/train_tokens_v6_128.npy > results/audit_train_r6_scale.log 2>&1
echo "### $(date -u +%FT%TZ) eval_ce r6_scale"
$PY -u scripts/eval_ce.py --ckpt checkpoints/r6_scale_best.pt --tag r6_scale > results/audit_ce_r6_scale.log 2>&1
$PY -u scripts/eval_ce.py --ckpt checkpoints/r6_scale_best.pt --tag r6_scale_v6heldout --data data/train_tokens_v6_128.npy > results/audit_ce_r6_scale_v6heldout.log 2>&1
echo "### $(date -u +%FT%TZ) eval_gen r6_scale"
$PY -u scripts/eval_sampler_ab.py --ckpt checkpoints/r6_scale_best.pt --tag gen_r6_scale --configs C > results/audit_gen_r6_scale.log 2>&1
echo "### $(date -u +%FT%TZ) scale chain done"
