#!/usr/bin/env python3
"""SoniGAN 3.1.1: read the selected sentences in the corpus speaker's voice with F5-TTS.

  pip install f5-tts            # in /root/venv-tts (system site packages for torch)
  CUDA_VISIBLE_DEVICES=0 /root/venv-tts/bin/python experiments/08_sonigan_data/synth/tts.py \
      --sentences /workspace/synth/sentences.txt --cache /workspace/cache/v1 --audio /workspace/cache/audio16k \
      --out /workspace/synth/audio --shard 0 --nshards 2

Voice: zero-shot cloning from reference clips of the SoniSpeech speaker's own voiced recordings
(4 clean 6-10 s training utterances from different sessions, rotated per sentence). SoniGAN cloned
on 11.7 h; zero-shot is the cheaper first step.
Speaking rate: per sentence a target rate is drawn from N(2.71, 0.37) words/s (the real corpus,
SoniGAN 3.1.1), clipped to 1.8-3.8, and F5-TTS is given the matching total duration.
Output: <out>/<idx:06d>.npy, float16 at 16 kHz, plus <out>/index_<shard>.csv (idx, text, seconds,
words_per_s, ref). Resumable: existing files are skipped.
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np


def pick_refs(cache, audio_dir, n=4):
    rows = [r for r in csv.DictReader(open(Path(cache) / "manifest.csv"))
            if r["mode"] == "voiced" and r["final_split"] == "train" and r["path"]
            and 6.0 <= int(r["n_frames"]) / 200 <= 10.0 and 10 <= len(r["text"].split()) <= 25]
    rng = random.Random(1)
    rng.shuffle(rows)
    refs, sessions = [], set()
    for r in rows:
        if r["session"] in sessions:
            continue
        y = np.load(Path(audio_dir) / r["path"]).astype(np.float32)
        peak = np.abs(y).max()
        if peak < 0.05 or peak > 0.99:  # skip near-silent or clipped clips
            continue
        sessions.add(r["session"])
        refs.append((r, y))
        if len(refs) == n:
            break
    return refs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--audio", required=True, help="16 kHz voiced audio from extract_audio.py (reference clips)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many sentences (testing)")
    ap.add_argument("--reverse", action="store_true",
                    help="work through the shard from its end (a second GPU helping; existing clips are skipped)")
    a = ap.parse_args()
    import soundfile as sf
    from scipy.signal import resample_poly
    from f5_tts.api import F5TTS
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    refdir = out / "refs"
    refdir.mkdir(exist_ok=True)
    refs = []
    for r, y in pick_refs(a.cache, a.audio):
        f = refdir / f"{r['session']}_{r['utt_id']}.wav"
        if not f.exists():
            sf.write(f, y, 16000)
        refs.append((str(f), r["text"], len(y) / 16000))
    print("references:", [(Path(f).name, round(d, 1)) for f, _, d in refs], flush=True)
    tts = F5TTS()
    sents = [l.strip() for l in open(a.sentences) if l.strip()]
    idxs = [i for i in range(len(sents)) if i % a.nshards == a.shard]
    if a.reverse:
        idxs = idxs[::-1]
    if a.limit:
        idxs = idxs[: a.limit]
    log = open(out / f"index_{a.shard}{'r' if a.reverse else ''}.csv", "a", newline="")
    w = csv.writer(log)
    for k, i in enumerate(idxs):
        f = out / f"{i:06d}.npy"
        if f.exists():
            continue
        text = sents[i]
        rng = random.Random(i)
        rate = min(3.8, max(1.8, rng.gauss(2.71, 0.37)))
        ref_file, ref_text, ref_dur = refs[i % len(refs)]
        gen_dur = len(text.split()) / rate
        wav, sr, _ = tts.infer(ref_file=ref_file, ref_text=ref_text, gen_text=text, nfe_step=a.nfe,
                               fix_duration=ref_dur + gen_dur, seed=i, show_info=lambda *x: None)
        y = resample_poly(np.asarray(wav, np.float32), 2, 3) if sr == 24000 else resample_poly(np.asarray(wav, np.float32), 16000, sr)
        tmp = f.with_suffix(".tmp.npy")
        np.save(tmp, y.astype(np.float16))
        tmp.rename(f)
        w.writerow([i, text, round(len(y) / 16000, 3), round(len(text.split()) / (len(y) / 16000), 3), Path(ref_file).name])
        if k % 200 == 0:
            log.flush()
            print(f"  shard {a.shard}: {k + 1}/{len(idxs)}", flush=True)
    log.close()
    print(f"shard {a.shard} done", flush=True)


if __name__ == "__main__":
    main()
