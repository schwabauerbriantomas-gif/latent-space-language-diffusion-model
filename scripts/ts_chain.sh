#!/usr/bin/env bash
# TinyStories chain: MDLM (fixed recipe) then the AR control — same data, tokenizer, tokens/step, steps, LR.
# ~29M params each (MDLM d_ff 768 -> 28.9M; AR GELU d_ff 2048 -> 27.3M), 20K opt steps x 32,768 tokens = 655M tokens.
set -u
cd /mnt/d/latent-space-language-diffusion-model
PY=/home/schwabauer/.venvs/embed-server/bin/python
export HF_HOME=/mnt/c/Users/Brian/.cache/huggingface HF_HUB_OFFLINE=1
TOK=tokenizer/bpe_tokenizer_stories_4096.json
# token files live on ext4 scratch (1.2 GB train npy; /mnt/d writes at ~2.5 MB/s over 9p)
SD=/home/schwabauer/.hermes/profiles/deepharness/cache/scratch
COMMON="--data $SD/ts_train_256.npy --val-data $SD/ts_valid_256.npy --tokenizer $TOK --seq-len 256 --max-seq-len 256 \
  --d-model 512 --n-layers 8 --n-heads 8 --max-steps ${STEPS:-20000} --batch-size ${BS:-128} --accum ${ACC:-1} --lr 3e-4 \
  --dropout 0.0 --eval-every 1000 --seed 42"
case "${1:-all}" in
  # --compile-mode default: max-autotune hangs after the 9th autotune pass on this 29M/seq-256 shape (futex wait, GPU idle);
  # measured 3.49 opt/s = 114K tok/s with 'default' (2.8-4.9 GB VRAM) -> 20K steps ≈ 1.6 h.
  mdlm)  $PY -u scripts/train_v5.py --tag ts_mdlm --compile-mode default --d-ff 768 --t-dist uniform --no-wd-1d --mask-specials --mask-pad-input $COMMON \
           > results/ts_train_mdlm.log 2>&1 ;;
  ar)    $PY -u scripts/train_ar_v2.py --tag ts_ar $COMMON > results/ts_train_ar.log 2>&1 ;;
  eval)  $PY -u scripts/eval_stories.py --ckpt checkpoints/ts_mdlm_best.pt --kind mdlm --tag ts_mdlm --steps 128 --data $SD/ts_valid_256.npy > results/ts_eval_mdlm.log 2>&1
         $PY -u scripts/eval_stories.py --ckpt checkpoints/ts_ar_best.pt --kind ar --tag ts_ar --data $SD/ts_valid_256.npy > results/ts_eval_ar.log 2>&1 ;;
  all)   bash "$0" mdlm; bash "$0" ar; bash "$0" eval; echo "### $(date -u +%FT%TZ) ts chain done" ;;
esac
