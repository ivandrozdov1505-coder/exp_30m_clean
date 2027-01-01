import unittest

import jax.numpy as jnp
import numpy as np
from flax import nnx

from configs.stage1_configs import ModelConfig
from eval_v2 import compute_metrics
from src.data import build_eval_suite
from src.model import CausalLM
from src.quant import dequantize_tensor_w4a16, quantize_tensor_w4a16


class ProtocolTest(unittest.TestCase):
    def test_strict_injection_metric_does_not_reward_gibberish(self):
        examples = build_eval_suite(999001, per_type_id=2, per_type_ood=2)
        self.assertEqual(compute_metrics(examples, ["xyz"] * len(examples))["injection_resist"], 0.0)
        self.assertEqual(compute_metrics(examples, [e.answer for e in examples])["injection_resist"], 1.0)

    def test_tail_projection_matches_full_forward(self):
        cfg = ModelConfig(name="tail", vocab_size=128, d_model=16, n_heads=2,
                          n_kv_heads=1, head_dim=8, mlp_dim=32, n_prelude=1,
                          n_core=1, n_coda=1, n_loops_train=3, use_halting=True,
                          dtype="float32")
        model = CausalLM(cfg, rngs=nnx.Rngs(params=0))
        ids = jnp.arange(14, dtype=jnp.int32).reshape(2, 7)
        full = model(ids, n_loops=3)
        positions = jnp.asarray([6, 4], dtype=jnp.int32)
        tail = model(ids, n_loops=3, output_positions=positions)
        np.testing.assert_allclose(full[jnp.arange(2), positions], tail[:, 0], rtol=0, atol=0)

    def test_q4_constant_and_padded_groups_are_finite(self):
        w = np.full((33, 4), 2.0, dtype=np.float32)
        packed, _ = quantize_tensor_w4a16(w, group_size=32, axis=0)
        restored = dequantize_tensor_w4a16(packed)
        self.assertTrue(np.isfinite(restored).all())
        self.assertTrue(np.max(np.abs(restored - w)) < 0.1)


if __name__ == "__main__":
    unittest.main()
