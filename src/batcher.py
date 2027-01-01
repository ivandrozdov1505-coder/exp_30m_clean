"""Deterministic training batcher with prompt/answer loss weighting."""

from __future__ import annotations

import random
from typing import Dict, Tuple

import numpy as np
from tokenizers import Tokenizer

from .data import format_for_training, generate_example
from .tokenizer import PAD_TOKEN


class SyntheticBatcher:
    """Streams fresh procedural examples strictly disjoint from the eval suite.

    Each returned batch dict has numpy arrays shaped (batch_size, seq_len):
      - input_ids:  int32 token ids[:-1]
      - target_ids: int32 token ids[1:]
      - loss_mask:  float32 weight per target position (0 for pad, context_w for prompt, answer_w for answer)
    """

    def __init__(
        self,
        tok: Tokenizer,
        seed: int,
        batch_size: int,
        seq_len: int = 256,
        context_weight: float = 0.10,
        answer_weight: float = 1.00,
        unsolvable_prob: float = 0.17,
    ):
        self.tok = tok
        self.rng = random.Random(seed)
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.context_weight = context_weight
        self.answer_weight = answer_weight
        self.unsolvable_prob = unsolvable_prob
        self.pad_id = tok.token_to_id(PAD_TOKEN)
        self._counter = 0

    def next_batch(self) -> Dict[str, np.ndarray]:
        B = self.batch_size
        T = self.seq_len
        # Need T+1 tokens for next-token shift
        ids_mat = np.full((B, T + 1), self.pad_id, dtype=np.int32)
        w_mat = np.zeros((B, T + 1), dtype=np.float32)

        for b in range(B):
            ex = generate_example(
                self.rng,
                split="train",
                idx=self._counter,
                unsolvable_prob=self.unsolvable_prob,
            )
            self._counter += 1
            prompt_str, answer_str = format_for_training(ex)
            p_ids = self.tok.encode(prompt_str).ids
            a_ids = self.tok.encode(answer_str).ids
            if len(a_ids) > T:
                raise ValueError(
                    f"Answer for {ex.task_id} has {len(a_ids)} tokens, but seq_len={T}. "
                    "Refusing to silently truncate the supervised answer."
                )
            full = p_ids + a_ids
            if len(full) > T + 1:
                # Truncate only the left side of the prompt. The answer remains
                # fully supervised and is never silently cut in the middle.
                keep_p = max(0, (T + 1) - len(a_ids))
                p_ids = p_ids[-keep_p:] if keep_p else []
                full = p_ids + a_ids
            L = min(len(full), T + 1)
            ids_mat[b, :L] = full[:L]
            p_len = min(len(p_ids), L)
            w_mat[b, :p_len] = self.context_weight
            if L > p_len:
                w_mat[b, p_len:L] = self.answer_weight

        return {
            "input_ids": ids_mat[:, :-1],
            "target_ids": ids_mat[:, 1:],
            "loss_mask": w_mat[:, 1:],
        }

    def state_dict(self) -> Tuple[object, int]:
        return self.rng.getstate(), self._counter

    def load_state_dict(self, state: Tuple[object, int]) -> None:
        self.rng.setstate(state[0])
        self._counter = state[1]
