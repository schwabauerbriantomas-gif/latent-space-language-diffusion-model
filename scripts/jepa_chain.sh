#!/usr/bin/env bash
# JEPA-vs-ELBO smoke chain (sequential, GPU/RAM safe). Waits for the 1.5K-step MDLM baseline checkpoint.
set -u
cd /mnt/d/latent-space-language-diffusion-model
PY=/home/schwabauer/.venvs/embed-server/bin/python
for i in $(seq 1 60); do [ -f checkpoints/ts_mdlm_1k5_best.pt ] && break; sleep 10; done
sleep 5
$PY -u scripts/train_jepa_smoke.py --steps 0 --tag rand        > results/jepa_rand.log 2>&1
$PY -u scripts/train_jepa_smoke.py --steps 1500 --tag jepa     > results/jepa_train.log 2>&1
$PY -u scripts/train_jepa_smoke.py --steps 0 --init-from checkpoints/ts_mdlm_1k5_best.pt --tag mdlm1k5 > results/jepa_mdlm1k5.log 2>&1
echo "jepa chain done"
