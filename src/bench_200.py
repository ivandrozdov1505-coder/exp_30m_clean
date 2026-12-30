"""200-step real-hardware throughput benchmark to lock N_STEPS before Stage 1."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from configs.stage1_configs import TrainConfig, get_phase1a_configs
from src.batcher import SyntheticBatcher
from src.model import CausalLM
from src.optim import build_optimizer
from src.tokenizer import load_tokenizer
from src.train import _compute_loss


def bench_model(name: str, steps: int, micro_bs: int, accum: int, seq_len: int, dtype: str, tok_path: Path):
    cfg = get_phase1a_configs()[name]
    cfg.dtype = dtype
    tcfg = TrainConfig(
        n_steps=steps,
        micro_batch_size=micro_bs,
        grad_accum_steps=accum,
        seq_len=seq_len,
    )
    tok = load_tokenizer(tok_path)
    model = CausalLM(cfg, rngs=nnx.Rngs(params=42))
    tx, _ = build_optimizer(tcfg, total_steps=steps)
    opt = nnx.Optimizer(model, tx, wrt=nnx.Param)
    batcher = SyntheticBatcher(tok, seed=123, batch_size=micro_bs, seq_len=seq_len)

    @nnx.jit
    def _micro_grad(m, inp, tgt, msk):
        return nnx.value_and_grad(
            lambda mm: _compute_loss(mm, inp, tgt, msk, jnp.array(0.0, jnp.float32), None, cfg)
        )(m)

    @nnx.jit
    def _apply(o, m, g):
        o.update(m, g)

    # Warmup compile (2 steps excluded from steady-state timing)
    for _ in range(2):
        b = batcher.next_batch()
        l, g = _micro_grad(model, jnp.asarray(b["input_ids"]), jnp.asarray(b["target_ids"]), jnp.asarray(b["loss_mask"]))
        _apply(opt, model, g)
        jax.block_until_ready(l)

    t0 = time.perf_counter()
    losses = []
    for _ in range(steps):
        ga = None
        sl = 0.0
        for _ in range(accum):
            b = batcher.next_batch()
            lv, g = _micro_grad(model, jnp.asarray(b["input_ids"]), jnp.asarray(b["target_ids"]), jnp.asarray(b["loss_mask"]))
            sl += float(lv) / accum
            ga = jax.tree_util.tree_map(lambda x: x / accum, g) if ga is None else jax.tree_util.tree_map(lambda a, c: a + c / accum, ga, g)
        _apply(opt, model, ga)
        losses.append(sl)
    jax.block_until_ready(lv)
    dt = time.perf_counter() - t0
    sps = steps / dt
    tps = (steps * micro_bs * accum * seq_len) / dt
    peak_mb = 0.0
    try:
        ms = jax.devices()[0].memory_stats()
        if ms and "peak_bytes_in_use" in ms:
            peak_mb = ms["peak_bytes_in_use"] / (1024 * 1024)
    except Exception:
        pass
    return {
        "exp": name,
        "dtype": dtype,
        "mb": micro_bs,
        "accum": accum,
        "seq_len": seq_len,
        "steps": steps,
        "elapsed_s": dt,
        "step_per_s": sps,
        "tok_per_s": tps,
        "final_loss": float(losses[-1]),
        "peak_vram_mb": peak_mb,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--micro_batch_size", type=int, default=16)
    ap.add_argument("--grad_accum_steps", type=int, default=2)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--dtype", type=str, default="float16")
    ap.add_argument("--budget_hours", type=float, default=3.2)
    args = ap.parse_args()

    tok_path = ROOT_DIR / "data" / "tokenizer_16384.json"
    print("JAX devices:", jax.devices(), "version:", jax.__version__)
    results = []
    for name in ["exp0a_dense_30m", "exp0b_dense_match", "exp1_base_looplm", "exp4_halting"]:
        r = bench_model(name, args.steps, args.micro_batch_size, args.grad_accum_steps, args.seq_len, args.dtype, tok_path)
        results.append(r)
        print(f"[BENCH] {name:20s} {r['step_per_s']:.2f} step/s | {r['tok_per_s']:.0f} tok/s | vram={r['peak_vram_mb']:.0f}MB | loss={r['final_loss']:.3f}")

    # Estimate total wall time for all 14 runs (7 in 1A + 4 catchup + 3 Final)
    by_name = {r["exp"]: r["step_per_s"] for r in results}
    # Per-step time sum across 14 runs (conservative: assume exp2/3/5 ~ exp1, exp_final ~ 1.15*exp1)
    sec_per_step_all_14 = (
        3 * (1.0 / by_name["exp0a_dense_30m"])
        + 3 * (1.0 / by_name["exp0b_dense_match"])
        + 1 * (1.0 / by_name["exp4_halting"])
        + 4 * (1.0 / by_name["exp1_base_looplm"])
        + 3 * (1.15 / by_name["exp1_base_looplm"])
    )
    eval_overhead_s = 14 * 45.0  # ~45s conservative eval+quant per run
    usable_s = max(args.budget_hours * 3600.0 - eval_overhead_s, 600.0)
    rec_steps = int((usable_s / sec_per_step_all_14) // 100) * 100
    summary = {
        "results": results,
        "sec_per_step_all_14": sec_per_step_all_14,
        "eval_overhead_s": eval_overhead_s,
        "budget_hours": args.budget_hours,
        "recommended_n_steps": max(200, rec_steps),
    }
    print(json.dumps(summary, indent=2))
    (ROOT_DIR / "results" / "bench_200.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
