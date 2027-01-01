"""Clean Stage 1 trainer (full BPTT + jax.remat, Muon+AdamW, 50/50 noise, OOM/NaN recovery)."""

from __future__ import annotations

import argparse
import json
import math
import hashlib
from dataclasses import asdict, replace
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from configs.stage1_configs import ModelConfig, TrainConfig
from src.batcher import SyntheticBatcher
from src.model import CausalLM, count_params, halting_loss
from src.optim import build_optimizer
from src.tokenizer import load_tokenizer


from src.checkpoint import (load_snapshot, load_weights_npz, read_snapshot,
                            save_snapshot, save_weights_npz)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=lambda value: value.item()
                            if isinstance(value, np.generic) else value), encoding="utf-8")
    tmp.replace(path)


def _compute_loss(
    model: CausalLM,
    input_ids: jax.Array,
    target_ids: jax.Array,
    loss_mask: jax.Array,
    temperature: jax.Array,
    noise_key: Any,
    cfg: ModelConfig,
    normalizers=None,
) -> jax.Array:
    logits, aux = model(
        input_ids,
        n_loops=cfg.n_loops_train if cfg.arch == "looplm" else 1,
        temperature=temperature,
        noise_key=noise_key,
        return_aux=True,
        return_all_steps=cfg.use_halting,
    )
    if cfg.use_halting and aux.get("logits_per_step") is not None and aux.get("halting_probs") is not None:
        total, _ = halting_loss(
            aux["logits_per_step"],
            target_ids,
            loss_mask,
            aux["halting_probs"],
            prior_lambda=cfg.halting_prior_lambda,
            kl_weight=cfg.halting_kl_weight,
            normalizers=normalizers,
        )
        return total

    ce = optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), target_ids)
    denom = normalizers[0] if normalizers is not None else jnp.maximum(jnp.sum(loss_mask), 1e-8)
    return jnp.sum(ce * loss_mask) / denom


def train_one_run(
    cfg: ModelConfig,
    tcfg: TrainConfig,
    seed: int,
    run_dir: Path,
    tokenizer_path: Path,
    log_every: int = 50,
    resume: bool = True,
) -> Dict[str, Any]:
    """Train a single config+seed run with OOM microbatch fallback and NaN guard."""
    run_dir.mkdir(parents=True, exist_ok=True)
    if log_every < 1:
        raise ValueError("log_every must be positive")
    snapshot = run_dir / "training_state.npz"
    export = run_dir / "model_last.npz"
    done = run_dir / "DONE"
    meta_path = run_dir / "train_meta.json"
    tok = load_tokenizer(tokenizer_path)
    if tok.get_vocab_size() > cfg.vocab_size:
        raise ValueError("Tokenizer is larger than model vocabulary")

    eff_bs = tcfg.micro_batch_size * tcfg.grad_accum_steps
    settings = asdict(tcfg)
    for field in ("n_steps", "ckpt_every", "eval_every", "seeds_phase1a", "seeds_phase1b",
                  "micro_batch_size", "grad_accum_steps"):
        del settings[field]
    identity = dict(model=cfg.to_dict(), training=settings, effective_batch=eff_bs,
                    seed=seed, tokenizer=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest())
    if resume and not snapshot.exists() and (export.exists() or meta_path.exists() or done.exists()):
        raise RuntimeError("Missing full training state. Use a fresh directory for v2 training.")
    can_restore = resume and snapshot.exists()
    saved = read_snapshot(snapshot) if can_restore else {}
    if saved and saved.get("identity") != identity:
        raise ValueError("Incompatible checkpoint. Check seed, model, batch, tokenizer and training settings.")
    if saved.get("step", 0) > tcfg.n_steps:
        raise ValueError("Checkpoint is past the requested training horizon")
    if done.exists() and saved.get("step") == tcfg.n_steps and export.exists() and meta_path.exists():
        return saved
    done.unlink(missing_ok=True)
    micro_bs = saved.get("micro_batch_size", tcfg.micro_batch_size)
    if micro_bs < 1 or eff_bs % micro_bs:
        raise ValueError("Invalid checkpoint microbatch size")
    lr_scale = saved.get("lr_scale", 1.0)
    batcher = SyntheticBatcher(
        tok, seed=seed * 10007 + 17, batch_size=micro_bs, seq_len=tcfg.seq_len,
        context_weight=tcfg.context_loss_weight, answer_weight=tcfg.answer_loss_weight,
        unsolvable_prob=tcfg.unsolvable_prob,
    )
    initial_stream = batcher.state_dict()
    base_noise_key = jax.random.key(seed * 977 + 13)

    @nnx.jit
    def micro_grad(m, batch, temp, key, normalizers):
        def loss(mm):
            return _compute_loss(mm, batch["input_ids"], batch["target_ids"],
                                 batch["loss_mask"], temp, key, cfg, normalizers)
        return nnx.value_and_grad(loss)(m)

    @jax.jit
    def add_grads(a, b):
        return jax.tree.map(jnp.add, a, b)

    @nnx.jit
    def apply_grads(opt, m, grads):
        opt.update(m, grads)
        return jnp.isfinite(optax.global_norm(nnx.state(m, nnx.Param)))

    started = time.perf_counter()
    elapsed = saved.get("elapsed_s", 0.0)
    retries = 0
    while True:
        model = CausalLM(cfg, rngs=nnx.Rngs(params=seed))
        params = count_params(model)
        tx, _ = build_optimizer(replace(
            tcfg, learning_rate_muon=tcfg.learning_rate_muon * lr_scale,
            learning_rate_adam=tcfg.learning_rate_adam * lr_scale,
        ))
        optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
        if can_restore:
            load_snapshot(snapshot, model, optimizer, batcher)
        else:
            batcher.load_state_dict(initial_stream)
        step = saved.get("step", 0)
        micro_step = saved.get("noise_micro_step", 0)
        tokens = saved.get("tokens_seen", 0)
        losses = list(saved.get("recent_losses", []))
        accum = eff_bs // micro_bs
        try:
            while step < tcfg.n_steps:
                stream = batcher.state_dict()
                # Precompute both denominators across the logical batch. Averaging
                # per-microbatch means overweights short prompts and changes the
                # objective when the microbatch size changes.
                batches = [batcher.next_batch() for _ in range(accum)]
                mass = sum(float(b["loss_mask"].sum(dtype=np.float64)) for b in batches)
                valid = sum(np.count_nonzero(b["loss_mask"]) for b in batches)
                normalizers = jnp.asarray([mass, valid], jnp.float32)
                grads = None
                loss = 0.0
                try:
                    for mb, batch in enumerate(batches):
                        index = micro_step + mb
                        temp = cfg.noise_train_temp if cfg.use_noise and index % 2 else 0.0
                        key = jax.random.fold_in(base_noise_key, index) if cfg.use_noise else None
                        value, g = micro_grad(model, batch, jnp.float32(temp), key, normalizers)
                        loss += float(value)
                        grads = g if grads is None else add_grads(grads, g)
                        del g
                    if not math.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite loss at step {step}")
                    if not bool(apply_grads(optimizer, model, grads)):
                        raise FloatingPointError(f"Nonfinite parameters at step {step}")
                except (MemoryError, jax.errors.JaxRuntimeError) as err:
                    if micro_bs == 1 or not (isinstance(err, MemoryError) or any(
                            t in str(err).lower() for t in ("resource_exhausted", "out of memory", "oom"))):
                        raise
                    batcher.load_state_dict(stream)
                    micro_bs = max(n for n in range(1, micro_bs // 2 + 1) if eff_bs % n == 0)
                    batcher.batch_size = micro_bs
                    accum = eff_bs // micro_bs
                    print(f"[OOM] Retrying step {step} with {micro_bs} x {accum}")
                    continue
                finally:
                    del grads

                step += 1
                micro_step += accum
                tokens += sum(np.count_nonzero(b["target_ids"] != batcher.pad_id) for b in batches)
                losses.append(loss)
                if step == 1 or step % log_every == 0 or step == tcfg.n_steps:
                    print(f"[TRAIN] {cfg.name} s={seed} step={step}/{tcfg.n_steps} "
                          f"loss={np.mean(losses[-log_every:]):.4f} mb={micro_bs}x{accum} "
                          f"tokens={tokens} lr_scale={lr_scale:.3f}")

                if step % tcfg.ckpt_every == 0 or step == tcfg.n_steps:
                    meta = dict(
                        exp=cfg.name, seed=seed, step=step, n_steps=tcfg.n_steps,
                        final_loss=float(np.mean(losses[-50:])), recent_losses=losses[-50:],
                        elapsed_s=elapsed + time.perf_counter() - started,
                        tokens_seen=tokens, token_slots=step * eff_bs * tcfg.seq_len,
                        micro_batch_size=micro_bs, grad_accum_steps=accum,
                        lr_scale=lr_scale, noise_micro_step=micro_step, checkpoint_version=2,
                        params_total=params["total"], params_non_emb=params["non_embedding"],
                        dtype=cfg.dtype, identity=identity,
                    )
                    save_snapshot(snapshot, model, optimizer, batcher, meta)
                    saved, can_restore = meta, True
                    _atomic_write_json(meta_path, meta)
            break
        except FloatingPointError as err:
            retries += 1
            if retries >= 3:
                raise
            lr_scale *= 0.7
            print(f"[NAN] {err}. Rolling back to step {saved.get('step', 0)}, LR x{lr_scale:.3f}")
            del model, optimizer

    save_weights_npz(model, export)
    _atomic_write_json(meta_path, saved)
    done.write_text("OK\n", encoding="utf-8")
    return saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_json", type=str, required=True)
    ap.add_argument("--train_json", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run_dir", type=str, required=True)
    ap.add_argument("--tokenizer", type=str, default=str(ROOT_DIR / "data" / "tokenizer_16384.json"))
    ap.add_argument("--n_steps", type=int, default=None)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()

    if args.n_steps is not None and int(args.n_steps) < 1:
        raise ValueError("--n_steps must be >= 1")

    cfg = ModelConfig(**json.loads(Path(args.config_json).read_text(encoding="utf-8")))
    tcfg = TrainConfig(**json.loads(Path(args.train_json).read_text(encoding="utf-8"))) if args.train_json else TrainConfig()
    if args.n_steps is not None:
        tcfg.n_steps = int(args.n_steps)
    meta = train_one_run(
        cfg, tcfg, args.seed, Path(args.run_dir), Path(args.tokenizer),
        log_every=args.log_every, resume=(not args.no_resume),
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
