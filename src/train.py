"""Clean Stage 1 trainer (full BPTT + jax.remat, Muon+AdamW, 50/50 noise, OOM/NaN recovery)."""

from __future__ import annotations

import argparse
import json
import math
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


def save_weights_npz(model: CausalLM, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.npz")
    _, state = nnx.split(model)
    arrays: Dict[str, np.ndarray] = {}
    idx = 0

    def _collect(p, leaf):
        nonlocal idx
        is_var = not isinstance(leaf, (jax.Array, np.ndarray)) and hasattr(leaf, "value")
        arr = leaf.value if is_var else leaf
        if isinstance(arr, (jax.Array, np.ndarray)):
            arrays[f"p_{idx}"] = np.asarray(arr)
            idx += 1

    jax.tree_util.tree_map_with_path(_collect, state)
    np.savez(str(tmp_path), **arrays)
    tmp_path.replace(path)


def load_weights_npz(model: CausalLM, path: Path) -> None:
    data = np.load(str(path), allow_pickle=False)
    graphdef, state = nnx.split(model)
    idx = 0

    def _restore(p, leaf):
        nonlocal idx
        is_var = not isinstance(leaf, (jax.Array, np.ndarray)) and hasattr(leaf, "value")
        arr = leaf.value if is_var else leaf
        if not isinstance(arr, (jax.Array, np.ndarray)):
            return leaf
        restored = jnp.asarray(data[f"p_{idx}"], dtype=arr.dtype)
        idx += 1
        return leaf.replace(value=restored) if is_var else restored

    new_state = jax.tree_util.tree_map_with_path(_restore, state)
    nnx.update(model, nnx.state(nnx.merge(graphdef, new_state)))


def _compute_loss(
    model: CausalLM,
    input_ids: jax.Array,
    target_ids: jax.Array,
    loss_mask: jax.Array,
    temperature: jax.Array,
    noise_key: Any,
    cfg: ModelConfig,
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
        )
        return total

    ce = optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), target_ids)
    denom = jnp.maximum(jnp.sum(loss_mask), 1.0)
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
    meta_path = run_dir / "train_meta.json"
    ckpt_last = run_dir / "model_last.npz"
    ckpt_done = run_dir / "DONE"

    if resume and ckpt_done.exists() and ckpt_last.exists() and meta_path.exists():
        print(f"[TRAIN] Skipping completed run {cfg.name} seed={seed}")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    tok = load_tokenizer(tokenizer_path)
    eff_bs = tcfg.micro_batch_size * tcfg.grad_accum_steps
    micro_bs = tcfg.micro_batch_size
    accum = tcfg.grad_accum_steps
    lr_scale = 1.0
    start_step = 0

    if resume and meta_path.exists() and ckpt_last.exists():
        prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        start_step = int(prev_meta.get("step", 0))
        lr_scale = float(prev_meta.get("lr_scale", 1.0))

    # Build model strictly from scratch
    rngs = nnx.Rngs(params=seed)
    model = CausalLM(cfg, rngs=rngs)
    if start_step > 0 and ckpt_last.exists():
        load_weights_npz(model, ckpt_last)
        print(f"[TRAIN] Resumed {cfg.name} s={seed} from step={start_step}")

    params_info = count_params(model)
    tx, _ = build_optimizer(
        TrainConfig(
            **{
                **tcfg.__dict__,
                "learning_rate_muon": tcfg.learning_rate_muon * lr_scale,
                "learning_rate_adam": tcfg.learning_rate_adam * lr_scale,
            }
        ),
        total_steps=tcfg.n_steps,
    )
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    # Disjoint train seed stream (strictly separate from EVAL_SEED=999001)
    batcher = SyntheticBatcher(
        tok,
        seed=seed * 10007 + 17 + start_step,
        batch_size=micro_bs,
        seq_len=tcfg.seq_len,
        context_weight=tcfg.context_loss_weight,
        answer_weight=tcfg.answer_loss_weight,
        unsolvable_prob=tcfg.unsolvable_prob,
    )

    def _make_step_fn():
        @nnx.jit
        def _micro_grad(m, inp, tgt, mask, temp, nkey):
            def _loss_fn(mm):
                return _compute_loss(mm, inp, tgt, mask, temp, nkey, cfg)
            return nnx.value_and_grad(_loss_fn)(m)

        @nnx.jit
        def _apply_grads(opt, m, grads):
            opt.update(m, grads)

        return _micro_grad, _apply_grads

    micro_grad_fn, apply_grads_fn = _make_step_fn()

    losses = []
    t_start = time.perf_counter()
    nan_count = 0
    step = start_step
    tokens_seen = step * eff_bs * tcfg.seq_len
    base_noise_key = jax.random.key(seed * 977 + 13)

    while step < tcfg.n_steps:
        try:
            step_loss = 0.0
            grads_accum = None
            for mb in range(accum):
                batch = batcher.next_batch()
                inp = jnp.asarray(batch["input_ids"], dtype=jnp.int32)
                tgt = jnp.asarray(batch["target_ids"], dtype=jnp.int32)
                msk = jnp.asarray(batch["loss_mask"], dtype=jnp.float32)

                # Switchable Feedback Noise: strictly 50/50 split sigma=0 / sigma>0 during training!
                if cfg.use_noise:
                    is_noisy = ((step * accum + mb) % 2) == 1
                    temp = jnp.asarray(float(cfg.noise_train_temp) if is_noisy else 0.0, dtype=jnp.float32)
                    nkey = jax.random.fold_in(base_noise_key, step * 16 + mb)
                else:
                    temp = jnp.asarray(0.0, dtype=jnp.float32)
                    nkey = None

                loss_val, g = micro_grad_fn(model, inp, tgt, msk, temp, nkey)
                lv = float(loss_val)
                if not math.isfinite(lv):
                    raise FloatingPointError(f"Non-finite loss {lv} at step {step} mb {mb}")
                step_loss += lv / accum
                if grads_accum is None:
                    grads_accum = jax.tree_util.tree_map(lambda x: x / accum, g)
                else:
                    grads_accum = jax.tree_util.tree_map(lambda a, b: a + b / accum, grads_accum, g)

            apply_grads_fn(optimizer, model, grads_accum)
            step += 1
            tokens_seen += eff_bs * tcfg.seq_len
            losses.append(step_loss)
            nan_count = 0

            if step % log_every == 0 or step == 1 or step == tcfg.n_steps:
                dt = max(time.perf_counter() - t_start, 1e-6)
                steps_done = step - start_step
                sps = steps_done / dt
                tps = (steps_done * eff_bs * tcfg.seq_len) / dt
                avg_l = float(np.mean(losses[-log_every:]))
                print(
                    f"[TRAIN] {cfg.name} s={seed} step={step:4d}/{tcfg.n_steps} "
                    f"loss={avg_l:.4f} step/s={sps:.2f} tok/s={tps:.0f} "
                    f"mb={micro_bs}x{accum} lr_scale={lr_scale:.2f}"
                )

            if step % tcfg.ckpt_every == 0 or step == tcfg.n_steps:
                save_weights_npz(model, ckpt_last)
                meta = {
                    "exp": cfg.name,
                    "seed": seed,
                    "step": step,
                    "n_steps": tcfg.n_steps,
                    "final_loss": float(np.mean(losses[-min(50, len(losses)):])),
                    "elapsed_s": time.perf_counter() - t_start,
                    "tokens_seen": tokens_seen,
                    "micro_batch_size": micro_bs,
                    "grad_accum_steps": accum,
                    "lr_scale": lr_scale,
                    "params_total": params_info["total"],
                    "params_non_emb": params_info["non_embedding"],
                    "dtype": cfg.dtype,
                }
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        except (MemoryError, jax.errors.JaxRuntimeError) as e:
            msg = str(e).lower()
            if ("resource_exhausted" in msg or "out of memory" in msg or "oom" in msg) and micro_bs > 1:
                micro_bs = max(1, micro_bs // 2)
                accum = eff_bs // micro_bs
                print(f"[OOM RECOVERY] Reducing micro_batch_size -> {micro_bs}, grad_accum_steps -> {accum}")
                batcher = SyntheticBatcher(
                    tok,
                    seed=seed * 10007 + 17 + step,
                    batch_size=micro_bs,
                    seq_len=tcfg.seq_len,
                    context_weight=tcfg.context_loss_weight,
                    answer_weight=tcfg.answer_loss_weight,
                    unsolvable_prob=tcfg.unsolvable_prob,
                )
                micro_grad_fn, apply_grads_fn = _make_step_fn()
                continue
            raise

        except FloatingPointError as e:
            nan_count += 1
            print(f"[NAN RECOVERY] {e} (count={nan_count})")
            if nan_count >= 3:
                raise
            lr_scale *= 0.7
            if ckpt_last.exists():
                load_weights_npz(model, ckpt_last)
            tx, _ = build_optimizer(
                TrainConfig(
                    **{
                        **tcfg.__dict__,
                        "learning_rate_muon": tcfg.learning_rate_muon * lr_scale,
                        "learning_rate_adam": tcfg.learning_rate_adam * lr_scale,
                    }
                ),
                total_steps=tcfg.n_steps,
            )
            optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
            continue

    ckpt_done.write_text("OK\n", encoding="utf-8")
    return json.loads(meta_path.read_text(encoding="utf-8"))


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
