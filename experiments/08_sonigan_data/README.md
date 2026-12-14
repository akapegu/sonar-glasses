# 08 SoniGAN's extra data on our best recipe

[SoniGAN](https://arxiv.org/pdf/2610.15671) (Liu et al., 2026) adds two kinds of data to the
SoniSpeech baseline: the 20 training sessions SoniSpeech discards for a faulty microphone, with a
channel-duplication augmentation (silent greedy 23.6 → 22.2 in their Table 2), and 104 h of echo
profiles synthesised from text (25.9 → 23.6, Table 1; 26 h already gives 24.6). This folder applies
both to our best recipe (final recipe + crossCon, [07](../07_transformer_crosscon)).

## 1. Faulty-mic sessions + channel duplication

- `train_sessions_to: 160` adds the unused training sessions 141–160: silent 141–160 and voiced
  150–160 have a faulty microphone (its two echo paths are copies of the other microphone's, and
  so is its raw audio), voiced 141–149 are intact. +1,997 utterances, 1,550 of them faulty.
- `aug.channel_dup_p: 0.15`: per utterance, resampled every epoch, copy one microphone's two paths
  (s0mX, s1mX) over the other's, so the model also learns from intact sessions what a dead
  microphone looks like (unit-tested: 14.8% of samples at p = 0.15).
- crossCon targets for the extra sessions: `make_targets.py --sessions-to 160`.

```bash
bash experiments/08_sonigan_data/run_dev_check.sh            # 40-epoch dev check
bash experiments/08_sonigan_data/run_final_ccf.sh 0 lead      # final run, one seed per pod (1, 2 follow)
```

Dev validation, mean WER (our normalisation), against `crosscon_vs_dev_cc`:

| Epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| crossCon (reference) | 70.2 | 50.6 | 40.0 | 35.9 | 34.7 | 32.6 | 31.9 | 30.2 |
| **+ sessions to 160 + channel duplication** | 65.6 | 50.2 | 37.3 | 35.2 | 31.4 | 30.4 | 30.2 | **29.0** |

| Epoch 39 | Voiced | Silent | Mean | Validation loss |
| --- | --- | --- | --- | --- |
| crossCon | 26.7% (Whisper 25.7%) | 33.6% (32.1%) | 30.2% | 1.37 |
| **+ faulty data + duplication** | **25.3%** (24.1%) | **32.7%** (31.3%) | **29.0%** | **1.27** |

−1.2 points on the mean (voiced −1.4, silent −0.9), ahead at every check, and lower validation
loss: the same size as SoniGAN's gain (−1.4 greedy). Test, for information (greedy, Whisper):
20.4% / 32.3% against 21.2% / 33.4%.

Also checked here: SoniGAN's recognizer, ResNet-18 + Transformer with crossCon
(`07_transformer_crosscon/configs/r18tf_cc_vs.yaml`), reaches 34.4% (voiced 31.9, silent 36.9) at
epoch 39: crossCon removes most of the Transformer's overfitting (43.4% without it), but it stays
4.2 points behind our ResNet-34. We keep the ResNet-34.

## 2. Synthetic profiles from text (in progress)

`synth/`: text selection → F5-TTS in the corpus speaker's voice → soft speech units → two GANs
(envelope, then fringe structure) → readability check on test sentences → a synthetic cache →
pretraining (6 epochs, CTC) and fine-tuning (`configs/synth_finetune.yaml`). Whole pipeline on one
2-GPU pod: `synth/run_synth_pipeline.sh`. Text: 17,000 Cornell movie-dialogue lines of 10–25
words, every word in the training vocabulary, 6-gram leakage filter against test and validation
(279 removed), about 24 h of speech. Differences from the paper: zero-shot voice cloning (not
fine-tuned on 11.7 h), FiLM modulation in the stage-1 decoder (not StyleGAN2-style), one profile
per sentence (silent and voiced alternating).
