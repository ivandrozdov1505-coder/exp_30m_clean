"""Simple interactive CLI to test trained exp_30m_clean checkpoints (no host shell!)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax.numpy as jnp
from flax import nnx

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from configs.stage1_configs import ModelConfig
from src.model import CausalLM, generate_greedy
from src.quant import quantize_model_w4a16
from src.tokenizer import ASSISTANT_OPEN, BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, load_tokenizer
from src.train import load_weights_npz


def main() -> None:
    ap = argparse.ArgumentParser(description="Chat / test a Stage 1 exp_30m_clean checkpoint")
    ap.add_argument("--config_json", type=str, default=str(ROOT_DIR / "configs" / "runtime" / "exp_final.json"))
    ap.add_argument("--ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "exp_final_s42" / "model_last.npz"))
    ap.add_argument("--tokenizer", type=str, default=str(ROOT_DIR / "data" / "tokenizer_16384.json"))
    ap.add_argument("--n_loops", type=int, default=4)
    ap.add_argument("--q4", action="store_true", help="Evaluate quantized W4A16 (group_size=32, FP32 norms)")
    ap.add_argument("--max_new_tokens", type=int, default=24)
    args = ap.parse_args()

    cfg = ModelConfig(**json.loads(Path(args.config_json).read_text(encoding="utf-8")))
    tok = load_tokenizer(args.tokenizer)
    model = CausalLM(cfg, rngs=nnx.Rngs(params=42))
    load_weights_npz(model, Path(args.ckpt))
    if args.q4:
        model, qstats = quantize_model_w4a16(model, group_size=32, symmetric=False)
        print(f"Loaded Q4 W4A16 ({qstats['packed_mb']:.2f} MB packed, {qstats['n_fp32_preserved_tensors']} FP32 norms)")
    else:
        print(f"Loaded {cfg.name} ({cfg.dtype}), L={args.n_loops}")

    eos_id = tok.token_to_id(EOS_TOKEN)
    pad_id = tok.token_to_id(PAD_TOKEN)
    print("Enter a task prompt (empty or 'exit' to quit).")
    print("Example: Task (arith). Compute c. If impossible output <unsolvable>. a = 5; b = a + 7; c = b * 2")
    while True:
        try:
            user_text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text or user_text.lower() in ("exit", "quit"):
            break
        prompt = f"{BOS_TOKEN}<user>{user_text}</user>{ASSISTANT_OPEN}"
        p_ids = jnp.asarray(tok.encode(prompt).ids, dtype=jnp.int32)
        out_ids = generate_greedy(
            model,
            p_ids,
            max_new_tokens=args.max_new_tokens,
            eos_id=eos_id,
            n_loops=args.n_loops,
            temperature=0.0,
            pad_id=pad_id,
        )
        gen = out_ids[len(p_ids) :].tolist()
        print("Model:", tok.decode(gen, skip_special_tokens=False))


if __name__ == "__main__":
    main()
