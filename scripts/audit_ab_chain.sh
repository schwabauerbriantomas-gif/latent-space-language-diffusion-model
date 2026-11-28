#!/usr/bin/env bash
# A/B chain for the MDLM audit (2026-11-27). Each run: 20K optimizer steps = budget of the
# published v4.1 checkpoint (54.1 @ t=0.5 on the v4 held-out). After each run: CE curve +
# generation metrics (v5 sampler, clean prompt, T0.7/64 steps, eval_r10 judges).
set -u
cd /mnt/d/latent-space-language-diffusion-model
PY=/home/schwabauer/.venvs/embed-server/bin/python
export HF_HOME=/mnt/c/Users/Brian/.cache/huggingface HF_HUB_OFFLINE=1
STEPS=${STEPS:-20000}
BS=${BS:-32}; ACC=${ACC:-4}

run () {  # tag, extra train flags
  local tag=$1; shift
  echo "### $(date -u +%FT%TZ) train $tag"
  $PY -u scripts/train_v5.py --tag "$tag" --max-steps "$STEPS" --batch-size "$BS" --accum "$ACC" "$@" \
      > "results/audit_train_${tag}.log" 2>&1
  echo "### $(date -u +%FT%TZ) eval_ce $tag"
  $PY -u scripts/eval_ce.py --ckpt "checkpoints/${tag}_best.pt" --tag "$tag" \
      > "results/audit_ce_${tag}.log" 2>&1
  $PY -u scripts/eval_ce.py --ckpt "checkpoints/${tag}_best.pt" --tag "${tag}_v6heldout" \
      --data data/train_tokens_v6_128.npy > "results/audit_ce_${tag}_v6heldout.log" 2>&1
  echo "### $(date -u +%FT%TZ) eval_gen $tag"
  $PY -u scripts/eval_sampler_ab.py --ckpt "checkpoints/${tag}_best.pt" --tag "gen_${tag}" --configs C \
      > "results/audit_gen_${tag}.log" 2>&1
}
# baseline numbers under the SAME v5 sampler (training-independent part of the A/B)
run_ce_gen_only () {
  local ck=$1 tag=$2
  $PY -u scripts/eval_ce.py --ckpt "$ck" --tag "$tag" > "results/audit_ce_${tag}.log" 2>&1
  $PY -u scripts/eval_sampler_ab.py --ckpt "$ck" --tag "gen_${tag}" --configs C > "results/audit_gen_${tag}.log" 2>&1
}

case "${1:-all}" in
  base)  run_ce_gen_only checkpoints/mdlm_v4.1_published.pt v41 ;;
  r1)    run r1_fixed   --t-dist uniform --dropout 0.0 --mask-specials --no-wd-1d --data data/train_tokens_v6_128.npy ;;
  r2)    run r2_data    --t-dist logitnormal --dropout 0.1 --data data/train_tokens_v6_128.npy ;;
  r3)    run r3_loss    --t-dist uniform --dropout 0.0 --no-wd-1d --data data/train_tokens_v4_128.npy ;;
  r4)    run r4_best    --t-dist uniform --dropout 0.0 --no-wd-1d --data data/train_tokens_v6_128.npy ;;
  r5)    run r5_eos     --t-dist uniform --dropout 0.0 --no-wd-1d --mask-specials --mask-pad-input --data data/train_tokens_v6_128.npy ;;
  r45)   run r4_best    --t-dist uniform --dropout 0.0 --no-wd-1d --data data/train_tokens_v6_128.npy
         run r5_eos     --t-dist uniform --dropout 0.0 --no-wd-1d --mask-specials --mask-pad-input --data data/train_tokens_v6_128.npy ;;
  all)   run r1_fixed   --t-dist uniform --dropout 0.0 --mask-specials --no-wd-1d --data data/train_tokens_v6_128.npy
         run r2_data    --t-dist logitnormal --dropout 0.1 --data data/train_tokens_v6_128.npy
         run r3_loss    --t-dist uniform --dropout 0.0 --no-wd-1d --data data/train_tokens_v4_128.npy ;;
esac
echo "### $(date -u +%FT%TZ) chain done"
