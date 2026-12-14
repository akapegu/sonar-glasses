#!/usr/bin/env python3
"""SoniGAN 3.1.2: synthesise echo profiles from soft speech units with two GANs.

Commands (run from the repo root, /workspace/venv/bin/python):
  prep    pair every silent training utterance with a voiced take of the same sentence and store
          the DTW map from silent CTC steps to voiced CTC steps (latent space of a frozen
          recognizer on real profiles)
  stage1  train G1: units + mode -> envelope (4 x 80 x T at 200 Hz), perceptual loss through a
          frozen recognizer trained on envelopes, patch + sequence least-squares critics per mode
  stage2  train G2: real envelope + units -> residual fringe structure, Hilbert-envelope L1,
          perceptual loss through a frozen recognizer on intact profiles, critics per mode
  check   generate profiles for real validation-free training sentences' units and report how a
          frozen recognizer reads them (the readability gate before paying for pretraining)
  generate  synthetic units -> silent and voiced profiles + a cache manifest for train.py

Simplifications against the paper (documented in the README): modulation is FiLM per time step
(the paper: StyleGAN2-style), silent windows are generated per sample at the voiced take's
timing and compared to the real silent window through the stored DTW map.
Profiles are handled in normalised space (the recognizers' statistics) and de-normalised on save.
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from model import build_model  # noqa: E402

W = 256          # training window, frames (1.28 s); 64 unit frames; 16 CTC steps
UNIT_DIM = 256


# ---------------------------------------------------------------- helpers
def hilbert_env(x):
    """|analytic signal| along the range axis (dim 2) of (B, C, R, T); matches scipy.signal.hilbert."""
    R = x.shape[2]
    X = torch.fft.fft(x.float(), dim=2)
    h = torch.zeros(R, device=x.device)
    if R % 2 == 0:
        h[0] = h[R // 2] = 1
        h[1:R // 2] = 2
    else:
        h[0] = 1
        h[1:(R + 1) // 2] = 2
    return torch.fft.ifft(X * h[None, None, :, None], dim=2).abs()


class Frozen(nn.Module):
    """A trained recognizer used only as a fixed feature extractor: z = encoder output per CTC step,
    p = CTC posteriors. Gradients flow to its input, never to its weights."""

    def __init__(self, ckpt, device):
        super().__init__()
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        self.m = build_model(ck["cfg"]["model"], ck["n_classes"]).to(device).eval()
        self.m.load_state_dict(ck["model"])
        for p in self.m.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        lp, h = self.m(x, return_hidden=True)
        return h.float(), lp.float()


def perceptual(z_hat, lp_hat, z, lp, logit_w=0.1):
    """||z(a_hat) - z(a)||_1 + logit_w * KL(p(a) || p(a_hat)), averaged over steps."""
    l1 = (z_hat - z).abs().mean()
    kl = (lp.exp() * (lp - lp_hat)).sum(-1).mean()
    return l1 + logit_w * kl


# ---------------------------------------------------------------- generators
class ResDil1d(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 3, padding=d, dilation=d)
        self.c2 = nn.Conv1d(c, c, 1)

    def forward(self, x):
        return x + self.c2(F.leaky_relu(self.c1(F.leaky_relu(x, 0.2)), 0.2))


class FiLMBlock(nn.Module):
    """Upsample range x2, conv, modulated per channel and time by the content code c (B, Cc, T)."""

    def __init__(self, cin, cout, cc):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.film = nn.Conv1d(cc, 4 * cout, 1)

    def forward(self, x, c):
        x = F.interpolate(x, scale_factor=(2, 1), mode="nearest")
        g1, b1, g2, b2 = self.film(c)[:, :, None, :].chunk(4, dim=1)
        x = F.leaky_relu(self.conv1(x) * (1 + g1) + b1, 0.2)
        return F.leaky_relu(self.conv2(x) * (1 + g2) + b2, 0.2)


class G1(nn.Module):
    """units (B, Tu, 256) + mode -> envelope (B, 4, 80, 4 * Tu)."""

    def __init__(self, cc=256):
        super().__init__()
        self.mode = nn.Embedding(2, UNIT_DIM)  # 0 = voiced, 1 = silent
        self.inp = nn.Conv1d(UNIT_DIM, cc, 1)
        self.enc = nn.Sequential(*[ResDil1d(cc, d) for d in (1, 2, 4, 8)])
        self.up = nn.Conv1d(cc, cc, 3, padding=1)
        self.seed = nn.Conv1d(cc, 128 * 5, 1)
        self.blocks = nn.ModuleList([FiLMBlock(128, 128, cc), FiLMBlock(128, 96, cc),
                                     FiLMBlock(96, 64, cc), FiLMBlock(64, 48, cc)])
        self.out = nn.Conv2d(48, 4, 3, padding=1)

    def forward(self, u, mode):
        x = u + self.mode(mode)[:, None, :]
        c = self.enc(self.inp(x.transpose(1, 2)))                     # (B, cc, Tu)
        c = F.leaky_relu(self.up(F.interpolate(c, scale_factor=4, mode="linear", align_corners=False)), 0.2)
        B, _, T = c.shape
        h = F.leaky_relu(self.seed(c), 0.2).view(B, 128, 5, T)        # 5-bin seed
        for blk in self.blocks:                                       # 5 -> 10 -> 20 -> 40 -> 80 bins
            h = blk(h, c)
        return F.softplus(self.out(h))                                # envelopes are non-negative


class G2(nn.Module):
    """envelope (B, 4, 80, T) + units (B, T/4, 256) -> profile = envelope + residual fringes."""

    def __init__(self, ch=64, cu=32):
        super().__init__()
        self.u = nn.Conv1d(UNIT_DIM, cu, 1)
        self.inp = nn.Conv2d(4 + cu, ch, 3, padding=1)
        self.body = nn.ModuleList([nn.Conv2d(ch, ch, 3, padding=d, dilation=d) for d in (1, 2, 4, 8, 1, 2, 4, 8)])
        self.out = nn.Conv2d(ch, 4, 3, padding=1)

    def forward(self, a, u):
        B, _, R, T = a.shape
        uu = F.interpolate(self.u(u.transpose(1, 2)), size=T, mode="nearest")[:, :, None, :].expand(-1, -1, R, -1)
        h = F.leaky_relu(self.inp(torch.cat([a, uu], 1)), 0.2)
        for conv in self.body:
            h = h + F.leaky_relu(conv(h), 0.2)
        return a + self.out(h)


# ---------------------------------------------------------------- critics (least squares)
class PatchD(nn.Module):
    """Scores local texture: receptive field about 34 range bins x 34 frames."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 64, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, 4, 1, 1), nn.GroupNorm(8, 128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 1, 3, 1, 1))

    def forward(self, x):
        return self.net(x)


class SeqD(nn.Module):
    """Pools over range and judges temporal structure."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4 * 2, 128, 5, padding=2), nn.LeakyReLU(0.2),
            nn.Conv1d(128, 128, 5, padding=4, dilation=2), nn.LeakyReLU(0.2),
            nn.Conv1d(128, 128, 5, padding=8, dilation=4), nn.LeakyReLU(0.2),
            nn.Conv1d(128, 1, 3, padding=1))

    def forward(self, x):
        return self.net(torch.cat([x.mean(2), x.std(2)], 1))


def critics():
    return nn.ModuleDict({f"{k}{m}": (PatchD() if k == "p" else SeqD()) for k in "pq" for m in "vs"})


def d_loss(D, real, fake, m):
    return sum(((D[f"{k}{m}"](real) - 1) ** 2).mean() + (D[f"{k}{m}"](fake.detach()) ** 2).mean() for k in "pq") / 2


def g_adv(D, fake, m):
    return sum(((D[f"{k}{m}"](fake) - 1) ** 2).mean() for k in "pq") / 2


# ---------------------------------------------------------------- data
class Real:
    """Real training profiles (normalised), voiced units, and the silent -> voiced DTW maps."""

    def __init__(self, cache, stats, units_dir, prep, sessions_to=140):
        rows = [r for r in csv.DictReader(open(Path(cache) / "manifest.csv"))
                if r["path"] and r["part"] == "train" and int(r["session"]) <= sessions_to and r["faulty_session"] != "1"]
        st = json.load(open(stats))
        self.mean = np.array(st["mean"], np.float32)[:, None, None]
        self.std = np.array(st["std"], np.float32)[:, None, None]
        self.cache, self.units_dir = Path(cache), Path(units_dir)
        pairs = json.load(open(Path(prep) / "pairs.json"))           # silent path -> voiced path
        self.maps = np.load(Path(prep) / "maps.npz")                    # key = silent path -> (T's,) voiced steps
        self.voiced = [r for r in rows if r["mode"] == "voiced" and (self.units_dir / r["path"]).exists()]
        self.silent = [(r, pairs[r["path"]]) for r in rows if r["mode"] == "silent" and r["path"] in pairs]
        self._x, self._u = {}, {}
        print(f"GAN data: {len(self.voiced)} voiced, {len(self.silent)} paired silent utterances", flush=True)

    def x(self, path):
        if path not in self._x:
            self._x[path] = ((np.load(self.cache / path).astype(np.float32) - self.mean) / self.std).astype(np.float16)
        return self._x[path].astype(np.float32)

    def u(self, path):
        if path not in self._u:
            self._u[path] = np.load(self.units_dir / path)
        return self._u[path].astype(np.float32)

    def voiced_window(self):
        r = random.choice(self.voiced)
        x, u = self.x(r["path"]), self.u(r["path"])
        n = min(x.shape[2] // 16, len(u) // 4)
        if n < W // 16:
            return self.voiced_window()
        s0 = random.randint(0, n - W // 16)
        return x[:, :, s0 * 16: s0 * 16 + W], u[s0 * 4: s0 * 4 + W // 4]

    def silent_window(self):
        r, vpath = random.choice(self.silent)
        x, u = self.x(r["path"]), self.u(vpath)
        m = self.maps[r["path"]]
        n = min(x.shape[2] // 16, len(m))
        if n < W // 16:
            return self.silent_window()
        s0 = random.randint(0, n - W // 16)
        steps = np.clip(m[s0: s0 + W // 16], 0, len(u) // 4 - 1)
        return x[:, :, s0 * 16: s0 * 16 + W], u, steps   # real window, voiced units, voiced step per silent step


def batch(items):
    return torch.from_numpy(np.stack(items))


# ---------------------------------------------------------------- commands
def cmd_prep(a, device):
    rows = [r for r in csv.DictReader(open(Path(a.cache) / "manifest.csv"))
            if r["path"] and r["part"] == "train" and int(r["session"]) <= a.sessions_to and r["faulty_session"] != "1"]
    voiced = {}
    for r in rows:
        if r["mode"] == "voiced":
            voiced.setdefault(r["text"], []).append(r)
    st = json.load(open(a.stats))
    mean = torch.tensor(st["mean"], device=device)[None, :, None, None]
    std = torch.tensor(st["std"], device=device)[None, :, None, None]
    rec = Frozen(a.profile_judge, device)
    sys.path.insert(0, str(ROOT / "experiments" / "07_transformer_crosscon"))
    from make_targets import dtw_path

    def enc(path):
        x = torch.from_numpy(np.load(Path(a.cache) / path).astype(np.float32))[None].to(device)
        with torch.no_grad():
            z, _ = rec((x - mean) / std)
        return F.normalize(z[0], dim=-1).cpu().numpy()
    pairs, maps, cache = {}, {}, {}
    sil = [r for r in rows if r["mode"] == "silent" and r["text"] in voiced]
    for i, r in enumerate(sil):
        v = min(voiced[r["text"]], key=lambda c: abs(int(c["session"]) - int(r["session"])))
        if v["path"] not in cache:
            cache[v["path"]] = enc(v["path"])
        idx, _ = dtw_path(enc(r["path"]), cache[v["path"]])
        pairs[r["path"]] = v["path"]
        maps[r["path"]] = idx.astype(np.int32)
        if (i + 1) % 1000 == 0:
            print(f"  prep {i + 1}/{len(sil)}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(pairs, open(out / "pairs.json", "w"))
    np.savez(out / "maps.npz", **maps)
    print(f"{len(pairs)} silent utterances paired -> {out}", flush=True)


def train_loop(a, device, stage):
    data = Real(a.cache, a.stats, a.units, a.prep)
    G = (G1() if stage == 1 else G2()).to(device)
    D = critics().to(device)
    judge = Frozen(a.env_judge if stage == 1 else a.profile_judge, device)
    og = torch.optim.AdamW(G.parameters(), lr=2e-4, betas=(0.5, 0.9), weight_decay=0)
    od = torch.optim.AdamW(D.parameters(), lr=2e-4, betas=(0.5, 0.9), weight_decay=0)
    lam = dict(v=0.04, s=0.20, adv=3.0) if stage == 1 else dict(env=1.0, perc=0.20, adv=3.0)
    steps_per_epoch = (len(data.voiced) + len(data.silent)) // (2 * a.batch)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0, log = time.time(), []
    for epoch in range(a.epochs):
        for it in range(steps_per_epoch):
            xs, us = zip(*[data.voiced_window() for _ in range(a.batch)])
            yv, uv = batch(xs).to(device), batch(us).to(device)
            av = hilbert_env(yv)
            sv = [data.silent_window() for _ in range(a.batch)]
            ys = batch([s[0] for s in sv]).to(device)
            as_ = hilbert_env(ys)
            if stage == 1:
                fake_v = G(uv, torch.zeros(a.batch, dtype=torch.long, device=device))
                # silent: generate each sample at the voiced take's timing, cut the steps the DTW map needs
                fake_s, perc_s = [], 0.0
                for (_, u_full, steps), real_env in zip(sv, as_):
                    lo, hi = int(steps.min()), int(steps.max()) + 1
                    u = torch.from_numpy(u_full[lo * 4: hi * 4])[None].to(device)
                    g = G(u, torch.ones(1, dtype=torch.long, device=device))
                    z_hat, lp_hat = judge(g)
                    z, lp = judge(real_env[None])
                    sel = torch.as_tensor(steps - lo, device=device)
                    perc_s = perc_s + perceptual(z_hat[:, sel], lp_hat[:, sel], z, lp)
                    # the critic sees a W-frame crop in the silent mode's own style
                    fake_s.append(g[..., :W] if g.shape[-1] >= W else F.pad(g, (0, W - g.shape[-1], 0, 0), mode="replicate"))
                fake_s = torch.cat(fake_s)
                zh, lh = judge(fake_v)
                z, lp = judge(av)
                loss_perc = lam["v"] * perceptual(zh, lh, z, lp) + lam["s"] * perc_s / a.batch
                real = {"v": av, "s": as_}
            else:
                uv_ = uv
                us_ = []
                for _, u_full, steps in sv:  # warp voiced units onto the silent clock
                    idx = (np.repeat(steps, 4) * 4 + np.tile(np.arange(4), len(steps))).clip(0, len(u_full) - 1)
                    us_.append(u_full[idx])
                us_ = batch(us_).to(device)
                fake_v, fake_s = G(av, uv_), G(as_, us_)
                zh, lh = judge(torch.cat([fake_v, fake_s]))
                z, lp = judge(torch.cat([yv, ys]))
                loss_env = (hilbert_env(fake_v) - av).abs().mean() + (hilbert_env(fake_s) - as_).abs().mean()
                loss_perc = lam["env"] * loss_env + lam["perc"] * perceptual(zh, lh, z, lp)
                real = {"v": yv, "s": ys}
            fake = {"v": fake_v, "s": fake_s}
            # critics
            od.zero_grad(set_to_none=True)
            ld = d_loss(D, real["v"], fake["v"], "v") + d_loss(D, real["s"], fake["s"], "s")
            ld.backward()
            od.step()
            # generator
            og.zero_grad(set_to_none=True)
            ladv = (g_adv(D, fake["v"], "v") + g_adv(D, fake["s"], "s")) / 4  # mean over the four critics
            lg = loss_perc + lam["adv"] * ladv
            lg.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0)
            og.step()
            if it % 100 == 0:
                rec = dict(epoch=epoch, it=it, g=float(lg), perc=float(loss_perc), adv=float(ladv), d=float(ld),
                           min=round((time.time() - t0) / 60, 1))
                log.append(rec)
                print(rec, flush=True)
        torch.save(dict(G=G.state_dict(), D=D.state_dict(), epoch=epoch), out / f"g{stage}.pt")
    json.dump(log, open(out / f"g{stage}_log.json", "w"))


def load_g(stage, path, device):
    G = (G1() if stage == 1 else G2()).to(device)
    G.load_state_dict(torch.load(path, map_location=device, weights_only=False)["G"])
    return G.eval()


def synth(g1, g2, u, mode, device):
    with torch.no_grad():
        u = torch.from_numpy(u.astype(np.float32))[None].to(device)
        a = g1(u, torch.full((1,), mode, dtype=torch.long, device=device))
        return g2(a, u)[0]


def cmd_check(a, device):
    """Readability gate (SoniGAN Table 3): generate profiles for test-set sentences from the units of
    their real voiced takes, decode them greedily with the frozen profile recognizer, and compare with
    its WER on the real test profiles of the same sentences. Test sentences are never used to train the
    GANs or the recognizer; this only measures, it trains nothing."""
    from decode import Tokenizer, greedy_decode
    import jiwer
    st = json.load(open(a.stats))
    mean = torch.tensor(st["mean"], device=device)[:, None, None]
    std = torch.tensor(st["std"], device=device)[:, None, None]
    g1, g2 = load_g(1, Path(a.out) / "g1.pt", device), load_g(2, Path(a.out) / "g2.pt", device)
    rec = Frozen(a.profile_judge, device)
    tok = Tokenizer(Path(a.profile_judge).parent / "tokenizer.model")
    rows = [r for r in csv.DictReader(open(Path(a.cache) / "manifest.csv"))
            if r["path"] and r["part"] == "eval"]
    random.Random(0).shuffle(rows)
    res = {}
    for mode_name, mode in (("voiced", 0), ("silent", 1)):
        refs, hyp_real, hyp_fake = [], [], []
        voiced_by_text = {r["text"]: r for r in rows if r["mode"] == "voiced" and (Path(a.units) / r["path"]).exists()}
        for r in [r for r in rows if r["mode"] == mode_name and r["text"] in voiced_by_text][: a.n]:
            u = np.load(Path(a.units) / voiced_by_text[r["text"]]["path"])
            y_fake = synth(g1, g2, u, mode, device)
            x = (torch.from_numpy(np.load(Path(a.cache) / r["path"]).astype(np.float32)).to(device) - mean) / std
            with torch.no_grad():
                for y, hyps in ((x, hyp_real), (y_fake, hyp_fake)):
                    _, lp = rec(y[None])
                    hyps.append(greedy_decode(lp, torch.tensor([lp.shape[1]]), tok)[0])
            refs.append(r["text"])
        res[mode_name] = dict(n=len(refs), wer_real=jiwer.wer(refs, hyp_real), wer_synthetic=jiwer.wer(refs, hyp_fake),
                              examples=list(zip(refs[:5], hyp_fake[:5])))
        print(mode_name, {k: v for k, v in res[mode_name].items() if k != "examples"}, flush=True)
    json.dump(res, open(Path(a.out) / "check.json", "w"), indent=1)


def cmd_generate(a, device):
    """Synthetic units -> one profile per sentence (silent for even indices, voiced for odd, as SoniGAN's
    104 h for 76k sentences implies about one profile each), de-normalised float16, and a cache manifest
    that train.py reads as an ordinary training split (final and dev split = train). Sentences too long
    for CTC at their synthetic duration are skipped."""
    from decode import Tokenizer
    tok = Tokenizer(Path(a.profile_judge).parent / "tokenizer.model")
    st = json.load(open(a.stats))
    mean = torch.tensor(st["mean"], device=device)[:, None, None]
    std = torch.tensor(st["std"], device=device)[:, None, None]
    g1, g2 = load_g(1, Path(a.out) / "g1.pt", device), load_g(2, Path(a.out) / "g2.pt", device)
    idx = {}
    for f in Path(a.tts_dir).glob("index_*.csv"):
        for row in csv.reader(open(f)):
            idx[int(row[0])] = row[1]
    cache = Path(a.synth_cache)
    rows = []
    hours = 0.0
    for k, (i, text) in enumerate(sorted(idx.items())):
        uf = Path(a.units) / f"{i:06d}.npy"
        if not uf.exists():
            continue
        u = np.load(uf)
        T = 4 * len(u)
        if math.ceil(T / 16) < len(tok.encode(text)) + 2:
            continue
        for mode_name, mode in ((("silent", 1),) if i % 2 == 0 else (("voiced", 0),)):
            rel = f"synth_{mode_name}/s{i // 1000:03d}/{i:06d}.npy"
            dst = cache / rel
            if not dst.exists():
                y = synth(g1, g2, u, mode, device) * std + mean
                dst.parent.mkdir(parents=True, exist_ok=True)
                np.save(dst, y.cpu().numpy().astype(np.float16))
            hours += T / 200 / 3600
            rows.append(dict(path=rel, split_name=f"synth_{mode_name}", mode=mode_name, part="train",
                             session=1000 + i // 1000, utt_id=f"synth_{i:06d}", dev_split="train", final_split="train",
                             faulty_session=0, dropped="", n_frames=T, start_s=0, end_s=T / 200, start_pos=0,
                             text_raw=text, text=text))
        if k % 2000 == 0:
            print(f"  generated {k + 1}/{len(idx)} sentences, {hours:.1f} h", flush=True)
    with open(cache / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(dict(crop=[226, 306], synthetic=True, sentences=len(idx), hours=round(hours, 1)),
              open(cache / "summary.json", "w"), indent=1)
    print(f"{len(rows)} synthetic utterances, {hours:.1f} h -> {cache}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "stage1", "stage2", "check", "generate"])
    ap.add_argument("--cache", default="/workspace/cache/v1")
    ap.add_argument("--stats", default="/workspace/runs/final_vs_final/stats.json")
    ap.add_argument("--units", default="/workspace/synth/units_real")
    ap.add_argument("--prep", default="/workspace/synth/prep")
    ap.add_argument("--profile-judge", default="/workspace/runs/final_vs_final/last.pt")
    ap.add_argument("--env-judge", default="/workspace/runs/env_judge_final/last.pt")
    ap.add_argument("--out", default="/workspace/synth/gan")
    ap.add_argument("--sessions-to", type=int, default=140)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--n", type=int, default=200, help="check: utterances per mode")
    ap.add_argument("--tts-dir", default="/workspace/synth/audio")
    ap.add_argument("--synth-cache", default="/workspace/synth/cache")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.cmd == "prep":
        a.out = a.prep
        cmd_prep(a, device)
    elif a.cmd in ("stage1", "stage2"):
        train_loop(a, device, 1 if a.cmd == "stage1" else 2)
    elif a.cmd == "check":
        cmd_check(a, device)
    else:
        cmd_generate(a, device)


if __name__ == "__main__":
    main()
