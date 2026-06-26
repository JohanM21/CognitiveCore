# ═══════════════════════════════════════════════════════════════════
# tokenizer.py — Cognitive Core | Step 1: Tokenizer
# ═══════════════════════════════════════════════════════════════════
#
# Converts raw text ↔ integer IDs that the model can process.
# Domain-specific: every vocabulary slot is useful for category theory.
#
# Pipeline:  text → tokenize() → list of strings
#                  → encode()  → list of ints  (model input)
#                  → decode()  → text          (model output)
# ═══════════════════════════════════════════════════════════════════

import json
import re
from collections import Counter
from pathlib import Path

# Reserved tokens every model needs — fixed at IDs 0-3
SPECIAL_TOKENS = {
    "<PAD>": 0,   # fills empty space when processing batches of different lengths
    "<UNK>": 1,   # any word not in the vocabulary maps here
    "<BOS>": 2,   # marks the beginning of a sequence
    "<EOS>": 3,   # marks the end of a sequence
}

# CT symbols that must always be a single token, never split or fused with words
CT_SYMBOLS = [
    # arrows — morphisms, functors, natural transformations
    "⇔", "⇒", "⇐", "↔", "→", "←",
    # composition and products
    "∘", "⊗", "⊕", "×",
    # logic and sets
    "∉", "⊆", "⊂", "∀", "∃", "∈", "∅",
    # isomorphisms and equality
    "≅", "≃", "≡", "≠",
    # adjunction
    "⊣",
    # category theory primitives
    "Hom", "Arr", "ob",
]
# Longest symbols first — prevents "⇒" being matched before "⇔" is checked
CT_SYMBOLS = sorted(CT_SYMBOLS, key=len, reverse=True)


def tokenize(text: str) -> list[str]:
    for sym in CT_SYMBOLS:
        if sym.isalpha():
            # Word-boundary match for alphabetic tokens (Hom, Arr, ob)
            # prevents "objects" → "ob jects"
            text = re.sub(rf"\b{re.escape(sym)}\b", f" {sym} ", text)
        else:
            # Safe simple replace for math symbols (→, ∘, etc.)
            text = text.replace(sym, f" {sym} ")
    return text.lower().split()


def build_vocab(texts: list[str], min_freq: int = 2) -> dict:
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))

    vocab = dict(SPECIAL_TOKENS)

    # Most frequent tokens get the lowest IDs — minor efficiency gain
    for token, freq in counts.most_common():
        if freq >= min_freq and token not in vocab:
            vocab[token] = len(vocab)

    return vocab


def encode(text: str, vocab: dict, add_bos: bool = False, add_eos: bool = False) -> list[int]:
    ids = [vocab.get(t, vocab["<UNK>"]) for t in tokenize(text)]
    if add_bos:
        ids = [vocab["<BOS>"]] + ids
    if add_eos:
        ids = ids + [vocab["<EOS>"]]
    return ids


def decode(ids: list[int], vocab: dict) -> str:
    reverse = {v: k for k, v in vocab.items()}
    skip = set(SPECIAL_TOKENS.values())
    return " ".join(reverse.get(i, "<UNK>") for i in ids if i not in skip)


def save_vocab(vocab: dict, path: str = "vocab.json"):
    Path(path).write_text(json.dumps(vocab, ensure_ascii=False, indent=2))
    print(f"Vocabulary saved: {len(vocab)} tokens → {path}")


def load_vocab(path: str = "vocab.json") -> dict:
    return json.loads(Path(path).read_text())
