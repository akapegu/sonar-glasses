#!/usr/bin/env bash
# 40-epoch dev check of SoniGAN's extra real data on our best recipe: build crossCon targets that
# include training sessions 141-160, then the standard ablation runner (scores val + test, stops the pod).
#   tmux new-session -d -s fd "bash experiments/08_sonigan_data/run_dev_check.sh"
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=/workspace/cache/crosscon_h9_s160
if [ ! -f $OUT/targets.csv ]; then
  /workspace/venv/bin/python experiments/07_transformer_crosscon/make_targets.py --split dev --sessions-to 160 \
    --cache /workspace/cache/v1 --audio /workspace/cache/audio16k --out $OUT \
    --align-run /workspace/runs/baseline_vs_dev --layer 9 || { echo "targets failed"; exit 1; }
fi
AUTO_STOP=${AUTO_STOP:-1} bash experiments/02_ablations/ablate.sh experiments/08_sonigan_data/configs/faulty_vs.yaml "fd|train.seed=0"
