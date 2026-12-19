#!/usr/bin/env bash
# 40-epoch dev check of an auxiliary phoneme CTC head on our best recipe (faulty_vs: crossCon + sessions
# up to 160 + channel duplication; reference faulty_vs_dev_fd = 29.0% mean val WER at epoch 39).
# Two weights, one after the other on all GPUs; the ablation runner scores val + test and stops the pod.
#   tmux new-session -d -s ph "bash experiments/09_phoneme_ctc/run_dev_check.sh 2>&1 | tee -a /workspace/logs/phoneme.log"
set -uo pipefail
cd "$(dirname "$0")/../.."
/workspace/venv/bin/python -c "import g2p_en" 2>/dev/null || /workspace/venv/bin/pip install -q g2p_en==2.1.0
/workspace/venv/bin/python -c "import nltk; [nltk.download(p, quiet=True) for p in ('averaged_perceptron_tagger_eng', 'cmudict')]"
AUTO_STOP=${AUTO_STOP:-1} bash experiments/02_ablations/ablate.sh experiments/08_sonigan_data/configs/faulty_vs.yaml \
  "ph03|phoneme.weight=0.3" "ph10|phoneme.weight=1.0"
