#!/usr/bin/env python3
"""SoniGAN 3.1.1: choose sentences to synthesise.

  /workspace/venv/bin/python experiments/08_sonigan_data/synth/select_text.py --cache /workspace/cache/v1 \
      --text /workspace/lm/external/cornell.txt /workspace/lm/external/soda.txt --n 20000 \
      --out /workspace/synth/sentences.txt

Keeps lines (already normalised and 8-gram leakage-filtered by build_external_text.py) of 10-25
words whose every word occurs in the training transcripts (all training sessions, up to 160), so the
synthetic data adds no out-of-vocabulary words. As in SoniGAN, any sentence that appears in the
evaluation or validation transcripts is dropped; here also any sentence sharing a 6-word sequence
with one (stricter than the LM's 8-gram filter), and duplicates. Files are used in the order given:
SoniGAN drew from movie and subtitle dialogue (Cornell first); SODA train tops up if needed.
"""
import argparse
import csv
import json
import random
from pathlib import Path


def ngrams(words, n):
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--text", nargs="+", required=True, help="normalised text files, in order of preference")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--min-words", type=int, default=10)
    ap.add_argument("--max-words", type=int, default=25)
    ap.add_argument("--ngram", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(Path(a.cache) / "manifest.csv")))
    vocab = {w for r in rows if r["part"] == "train" for w in r["text"].split()}
    protected = {r["text"] for r in rows if r["part"] == "eval" or r["dev_split"] == "val"}
    grams = set().union(*(ngrams(t.split(), a.ngram) for t in protected))
    train_sents = {r["text"] for r in rows if r["part"] == "train"}
    stats, kept, seen = {}, [], set()
    for f in a.text:
        s = dict(lines=0, length_ok=0, in_vocab=0, leak_removed=0, already_in_training=0, kept=0)
        cand = []
        for line in open(f):
            t = line.strip()
            s["lines"] += 1
            w = t.split()
            if not a.min_words <= len(w) <= a.max_words:
                continue
            s["length_ok"] += 1
            if any(x not in vocab for x in w):
                continue
            s["in_vocab"] += 1
            if t in protected or ngrams(w, a.ngram) & grams:
                s["leak_removed"] += 1
                continue
            if t in train_sents:
                s["already_in_training"] += 1
                continue
            if t not in seen:
                seen.add(t)
                cand.append(t)
        random.Random(a.seed).shuffle(cand)
        take = cand[: max(0, a.n - len(kept))]
        kept += take
        s["kept"] = len(take)
        stats[Path(f).name] = s
        print(f"{Path(f).name}: {s}", flush=True)
        if len(kept) >= a.n:
            break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(kept) + "\n")
    words = sum(len(t.split()) for t in kept)
    stats.update(n=len(kept), words=words, est_hours_at_2_7_wps=round(words / 2.71 / 3600, 1), vocab=len(vocab))
    json.dump(stats, open(Path(a.out).with_suffix(".json"), "w"), indent=1)
    print(f"{len(kept)} sentences, {words} words (~{stats['est_hours_at_2_7_wps']} h of speech at 2.71 words/s) -> {a.out}")


if __name__ == "__main__":
    main()
