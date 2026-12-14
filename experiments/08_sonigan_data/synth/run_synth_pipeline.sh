#!/usr/bin/env bash
# SoniGAN synthetic data, end to end on one 2-GPU pod (both GPUs used in parallel), then stops the pod.
#   tmux new-session -d -s synth "bash experiments/08_sonigan_data/synth/run_synth_pipeline.sh 2>&1 | tee -a /workspace/logs/synth.log"
# Env: N_SENT (default 17000, about 26 h at one profile per sentence), AUTO_STOP (default 1), CHECK_ONLY=1
# stops after the readability check (generation is skipped).
# Stages (each skipped if its output exists, so the script can be rerun after a failure):
#   GPU 0: real units -> silent/voiced DTW maps -> stage-2 GAN -> TTS shard 0
#   GPU 1: envelope judge (recognizer on envelopes) -> stage-1 GAN -> TTS shard 1
#   CPU:   sentence selection
#   then:  synthetic units, readability check, generation of the synthetic cache
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=/workspace/venv/bin/python; S=experiments/08_sonigan_data/synth; C=experiments/08_sonigan_data/configs
W=/workspace/synth; mkdir -p $W /workspace/logs
N_SENT=${N_SENT:-17000}
[ -f /etc/rp_environment ] && source /etc/rp_environment
stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }
say() { echo "[$(stamp)] $*"; }
git pull -q || true
say "synthetic pipeline at $(git rev-parse --short HEAD), $N_SENT sentences"

# TTS environment on the container disk, pinned to the image's torch so CUDA keeps working
if [ ! -x /root/venv-tts/bin/python ]; then
  python -m venv --system-site-packages /root/venv-tts
  python -c "import torch, torchaudio; print(f'torch=={torch.__version__}'); print(f'torchaudio=={torchaudio.__version__}')" > /root/torch-pin.txt
  /root/venv-tts/bin/pip install -q f5-tts soundfile -c /root/torch-pin.txt || { say "f5-tts install failed"; exit 1; }
fi
$PY -c "import sentencepiece, jiwer" 2>/dev/null || /workspace/venv/bin/pip install -q jiwer

gpu0() {
  export CUDA_VISIBLE_DEVICES=0
  [ -f $W/units_real/.done ] || { $PY $S/units.py real --cache /workspace/cache/v1 --audio /workspace/cache/audio16k \
      --out $W/units_real --sessions-to 160 && touch $W/units_real/.done; } || return 1
  [ -f $W/prep/maps.npz ] || $PY $S/gan.py prep || return 1
  [ -f $W/gan/g2.pt ] || $PY $S/gan.py stage2 || return 1
  until [ -f $W/sentences.txt ]; do sleep 30; done
  /root/venv-tts/bin/python $S/tts.py --sentences $W/sentences.txt --cache /workspace/cache/v1 \
      --audio /workspace/cache/audio16k --out $W/audio --shard 0 --nshards 2
}
gpu1() {
  export CUDA_VISIBLE_DEVICES=1
  [ -f /workspace/runs/env_judge_final/last.pt ] || $PY scripts/train.py --config $C/env_judge.yaml || return 1
  until [ -f $W/prep/maps.npz ] && [ -f $W/units_real/.done ]; do sleep 30; done
  [ -f $W/gan/g1.pt ] || $PY $S/gan.py stage1 || return 1
  until [ -f $W/sentences.txt ]; do sleep 30; done
  /root/venv-tts/bin/python $S/tts.py --sentences $W/sentences.txt --cache /workspace/cache/v1 \
      --audio /workspace/cache/audio16k --out $W/audio --shard 1 --nshards 2
}
[ -f $W/sentences.txt ] || $PY $S/select_text.py --cache /workspace/cache/v1 \
    --text /workspace/lm/external/cornell.txt /workspace/lm/external/soda.txt --n $N_SENT --out $W/sentences.txt &
gpu0 > /workspace/logs/synth_gpu0.log 2>&1 & P0=$!
gpu1 > /workspace/logs/synth_gpu1.log 2>&1 & P1=$!
wait $P0; E0=$?; wait $P1; E1=$?
say "GPU 0 exited $E0, GPU 1 exited $E1"
[ $E0 = 0 ] && [ $E1 = 0 ] || { say "a GPU stage failed; see synth_gpu0.log / synth_gpu1.log"; exit 1; }

$PY $S/units.py synth --audio $W/audio --out $W/units_synth || exit 1
$PY $S/gan.py check --units $W/units_real || exit 1
say "readability check: $(cat $W/gan/check.json | python -c 'import json,sys; d=json.load(sys.stdin); print({m: (round(v["wer_real"],3), round(v["wer_synthetic"],3)) for m, v in d.items()})')"
if [ "${CHECK_ONLY:-0}" != 1 ]; then
  $PY $S/gan.py generate --units $W/units_synth || exit 1
fi
say "synthetic pipeline done"
if [ "${AUTO_STOP:-1}" = 1 ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  say "stopping pod $RUNPOD_POD_ID"; sync
  runpodctl stop pod "$RUNPOD_POD_ID" || curl -fsS -X POST -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" \
    "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" || say "could not stop the pod"
fi
