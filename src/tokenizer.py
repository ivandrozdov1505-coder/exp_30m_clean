"""Clean 16,384-token BPE tokenizer (EN + RU + Code, 1-digit split, special tokens)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Optional

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

VOCAB_SIZE = 16384

SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<unsolvable>",
    "<think>",
    "</think>",
    "<sys>",
    "</sys>",
    "<user>",
    "</user>",
    "<assistant>",
    "</assistant>",
    "<ans>",
    "</ans>",
    "<file>",
    "</file>",
    "<cmd>",
    "</cmd>",
    "<doc>",
    "</doc>",
    "<sep>",
]

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
UNSOLVABLE_TOKEN = "<unsolvable>"
ANS_OPEN = "<ans>"
ANS_CLOSE = "</ans>"
ASSISTANT_OPEN = "<assistant>"


def build_and_save_tokenizer(corpus_iter: Iterable[str], save_path: str | Path) -> Tokenizer:
    """Train a fresh BPE tokenizer strictly from scratch (no pretrained weights)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    # 1-digit splitting BEFORE ByteLevel preserves individual digit tokens 0..9!
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(corpus_iter, trainer=trainer)

    # Pad any unused slots only if corpus was tiny? Normally BPE fills VOCAB_SIZE.
    assert tok.get_vocab_size() <= VOCAB_SIZE, f"Unexpected vocab size {tok.get_vocab_size()}"
    tok.save(str(save_path))
    return tok


def load_tokenizer(path: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def get_special_ids(tok: Tokenizer) -> dict:
    return {t: tok.token_to_id(t) for t in SPECIAL_TOKENS}


def verify_single_digit_split(tok: Tokenizer) -> bool:
    """Verify multi-digit numbers are split into individual single-digit tokens."""
    for s in ["12345", "907", "2026"]:
        enc = tok.encode(s)
        tokens = [tok.id_to_token(i) for i in enc.ids]
        if len(tokens) != len(s) or not all(len(t) == 1 and t.isdigit() for t in tokens):
            return False
    return True


def encode_ids(tok: Tokenizer, text: str) -> List[int]:
    return tok.encode(text).ids


def decode_ids(tok: Tokenizer, ids: List[int]) -> str:
    return tok.decode(ids, skip_special_tokens=False)
