"""Phoneme targets for the auxiliary phoneme CTC head (experiments/09_phoneme_ctc).

Words -> ARPABET (CMUdict, with g2p_en's letter-to-sound model for words not in it), stress
removed: 39 phonemes, ids 1..39 (0 = CTC blank). The same conversion as
experiments/06_phoneme_analysis/phoneme_eval.py. Needs: pip install g2p_en==2.1.0.
"""
PHONES = ("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH "
          "UH UW V W Y Z ZH").split()
PHONE_ID = {p: i + 1 for i, p in enumerate(PHONES)}
N_PHONE_CLASSES = len(PHONES) + 1  # + blank


class Phonemizer:
    def __init__(self, words=()):
        """words: optional vocabulary to convert up front (the training transcripts), so the
        DataLoader workers only do dictionary lookups."""
        import nltk
        for p in ["averaged_perceptron_tagger_eng", "cmudict"]:
            nltk.download(p, quiet=True)
        from g2p_en import G2p
        self.g2p = G2p()
        self.cache = {}
        for w in words:
            self.word(w)

    def word(self, w):
        if w not in self.cache:
            self.cache[w] = [PHONE_ID[p.rstrip("012")] for p in self.g2p(w)
                             if p.strip() and p[0].isalpha() and p.rstrip("012") in PHONE_ID]
        return self.cache[w]

    def __call__(self, text):
        return [p for w in text.lower().split() for p in self.word(w)]

    def __getstate__(self):  # DataLoader workers get the cache only (the g2p model is not picklable cheaply)
        return {"cache": self.cache}

    def __setstate__(self, st):
        self.cache, self.g2p = st["cache"], None  # every training word is pre-converted in __init__
