import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from configs.stage1_configs import ModelConfig, TrainConfig
from src import train

TOKENIZER = Path(__file__).resolve().parents[1] / "data/tokenizer_16384.json"


class TrainingTest(unittest.TestCase):
    def test_interruption_and_extension(self):
        cfg = ModelConfig(name="smoke", vocab_size=16384, d_model=16, n_heads=2,
                          n_kv_heads=1, head_dim=8, mlp_dim=32, n_prelude=0,
                          n_core=1, n_coda=0, n_loops_train=2, use_noise=True,
                          dtype="float32")
        tc = TrainConfig(n_steps=3, ckpt_every=2, seq_len=128, micro_batch_size=1,
                         grad_accum_steps=2)
        with tempfile.TemporaryDirectory() as d:
            base, resumed = Path(d) / "base", Path(d) / "resumed"

            def run(target, settings=tc, seed=7):
                return train.train_one_run(cfg, settings, seed, target, TOKENIZER)

            expected = run(base)
            self.assertLess(expected["tokens_seen"], expected["token_slots"])
            with patch.object(train, "_atomic_write_json", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    run(resumed)
            self.assertEqual(train.read_snapshot(resumed / "training_state.npz")["step"], 2)
            result = run(resumed)
            self.assertEqual(result["recent_losses"], expected["recent_losses"])
            with np.load(base / "training_state.npz") as a, np.load(resumed / "training_state.npz") as b:
                for key in a.files:
                    if key != "metadata":
                        np.testing.assert_array_equal(a[key], b[key])
            self.assertEqual(run(resumed), result)
            with self.assertRaises(ValueError):
                run(resumed, seed=9)
            self.assertEqual(run(resumed, replace(tc, n_steps=4))["step"], 4)
