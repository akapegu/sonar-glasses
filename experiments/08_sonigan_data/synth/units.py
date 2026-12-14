#!/usr/bin/env python3
"""SoniGAN 3.1.1: soft speech units (256-d every 20 ms) that keep what is said and drop the voice.

  /workspace/venv/bin/python experiments/08_sonigan_data/synth/units.py real --cache /workspace/cache/v1 \
      --audio /workspace/cache/audio16k --out /workspace/synth/units_real --sessions-to 160
  /workspace/venv/bin/python experiments/08_sonigan_data/synth/units.py synth --audio /workspace/synth/audio \
      --out /workspace/synth/units_synth

Model: the soft-unit HuBERT of van Niekerk et al. (torch.hub bshall/hubert, hubert_soft), the
reference SoniGAN cites. Real utterances: units of each voiced training utterance's own audio,
padded or trimmed to ceil(n_frames / 4) so one unit frame = 4 echo frames (200 Hz / 50 Hz).
Synthetic: units of every F5-TTS clip. Output: float16 (T, 256) .npy files mirroring the inputs.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch


def load_model(device):
    m = torch.hub.load("bshall/hubert:main", "hubert_soft", trust_repo=True).to(device).eval()
    return m


def units(model, y, device):
    x = torch.from_numpy(y.astype(np.float32))[None, None].to(device)
    with torch.no_grad():
        return model.units(x)[0].float().cpu().numpy()  # (T50, 256)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["real", "synth"])
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache")
    ap.add_argument("--sessions-to", type=int, default=160)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    out = Path(a.out)
    if a.which == "real":
        rows = [r for r in csv.DictReader(open(Path(a.cache) / "manifest.csv"))
                if r["mode"] == "voiced" and r["path"] and
                (r["part"] == "eval" or (r["part"] == "train" and int(r["session"]) <= a.sessions_to))]
        # eval: only for gan.py check (generating test sentences to measure readability), never for training
        items = [(Path(a.audio) / r["path"], out / r["path"], math.ceil(int(r["n_frames"]) / 4)) for r in rows]
    else:
        items = [(f, out / f.name, None) for f in sorted(Path(a.audio).glob("[0-9]*.npy"))]
    done = 0
    for k, (src, dst, T) in enumerate(items):
        if dst.exists() or not src.exists():
            continue
        u = units(model, np.load(src), device)
        if T is not None:
            u = u[:T] if len(u) >= T else np.concatenate([u, np.repeat(u[-1:], T - len(u), 0)])
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(dst, u.astype(np.float16))
        done += 1
        if k % 2000 == 0:
            print(f"  {k + 1}/{len(items)}", flush=True)
    print(f"{done} new unit files -> {out}", flush=True)


if __name__ == "__main__":
    main()
