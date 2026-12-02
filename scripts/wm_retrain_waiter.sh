#!/usr/bin/env bash
# wm_retrain_waiter.sh — launch wm_retrain_chain.sh ONLY when the GPU is free, per Brian (2026-12-02): "wait for
# the other job to finish using it". Condition, two consecutive polls 120 s apart: no Doom-line process alive
# (other session's training/eval chain, incl. its wrapper PID), >= 3 GB RAM available (wsl-gpu-jobs rule 4b),
# and < 12 GB VRAM in use (nothing else large on the 3090). Logs every poll to results/wm_retrain_waiter.log.
cd /mnt/d/latent-space-language-diffusion-model || exit 1
WRAPPER_PID=2268   # the other session's `bash -lic` chain wrapper (doom_real_train -> heads -> evals)
quiet=0
while true; do
  doom=$(pgrep -f 'doom_real_(t)rain|doom_real_(e)val|doom_real_(d)ata|doom_(s)tage|[v]izdoom' | wc -l)
  wrapper=$(ps -p "$WRAPPER_PID" -o pid= 2>/dev/null | wc -l)
  avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  vram=$(/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  echo "[$(date -u +%H:%M:%SZ)] doom_procs=$doom wrapper=$wrapper ram_avail_mb=$avail vram_used_mb=${vram:-?} quiet_streak=$quiet"
  if [ "$doom" = "0" ] && [ "$wrapper" = "0" ] && [ "$avail" -ge 3000 ] && [ "${vram:-99999}" -lt 12000 ]; then
    quiet=$((quiet+1))
  else
    quiet=0
  fi
  if [ "$quiet" -ge 2 ]; then
    echo "[$(date -u +%H:%M:%SZ)] GPU free (2 quiet polls) — launching scripts/wm_retrain_chain.sh"
    bash scripts/wm_retrain_chain.sh > results/wm_retrain_chain.log 2>&1
    rc=$?
    echo "[$(date -u +%H:%M:%SZ)] chain finished — exit $rc (see results/wm_retrain_chain.log)"
    exit $rc
  fi
  sleep 120
done
