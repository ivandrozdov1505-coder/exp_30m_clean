"""Pure JAX / Optax Muon + AdamW optimizer for Stage 1 (exp_30m_clean).

Design:
- Muon (Nesterov momentum + 5-step quintic Newton-Schulz orthogonalization) is applied
  strictly to 2D interior weight matrices (min(shape) > 1), EXCLUDING embeddings,
  lm_head, RMSNorms, 1D gates (alpha/delta/res_scale_lambda), biases, and halting vectors.
- AdamW handles all remaining parameters, with decoupled weight decay disabled on 1D
  norms, biases, scalar/vector gates, and halting head.
- Warmup + cosine decay LR schedule for both Muon and AdamW.
- Global gradient norm clipping (default 1.0) applied before parameter updates.

No external muon package dependency; works cleanly with both Flax 0.12.x nnx.Optimizer
(`nnx.Optimizer(model, tx, wrt=nnx.Param)`) and functional `tx.init(params)` / `tx.update(...)`.
"""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from configs.stage1_configs import TrainConfig

_MUON_EXCLUDED_TOKENS = ("embed", "lm_head", "norm", "ln", "halt", "bias")


class MuonState(NamedTuple):
    momentum_buffer: optax.Updates


def zeropower_via_newtonschulz5(g: jax.Array, steps: int = 5, eps: float = 1e-7) -> jax.Array:
    """Compute approximate orthogonal polar factor of a 2D matrix via quintic Newton-Schulz.

    Uses standard Keller Jordan / Muon coefficients (3.4445, -4.7750, 2.0315) in FP32
    for high numerical precision across GPUs (including Turing without native BF16 TC) and TPUs.
    """
    if g.ndim != 2:
        raise ValueError(f"Newton-Schulz expects a 2D matrix, got shape {g.shape}")

    orig_dtype = g.dtype
    x = g.astype(jnp.float32)

    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T

    # Normalize spectral norm upper bound by Frobenius norm
    x = x / (jnp.linalg.norm(x) + eps)

    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    if transposed:
        x = x.T

    return x.astype(orig_dtype)


def scale_by_muon(
    beta: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    eps: float = 1e-7,
) -> optax.GradientTransformation:
    """Pure Optax transform implementing Muon orthogonalized momentum for 2D matrices."""

    def init_fn(params: optax.Params) -> MuonState:
        buf = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params)
        return MuonState(momentum_buffer=buf)

    def update_fn(
        updates: optax.Updates,
        state: MuonState,
        params: Optional[optax.Params] = None,
    ) -> Tuple[optax.Updates, MuonState]:
        del params

        def _update_leaf(g: jax.Array, m: jax.Array) -> Tuple[jax.Array, jax.Array]:
            g_f32 = g.astype(jnp.float32)
            new_m = beta * m + g_f32
            u = (g_f32 + beta * new_m) if nesterov else new_m
            if u.ndim == 2 and min(u.shape) > 1:
                orth = zeropower_via_newtonschulz5(u, steps=ns_steps, eps=eps)
                # Flax nnx.Linear kernel shape is (fan_in, fan_out), scale by sqrt(max(1, fan_out/fan_in))
                aspect_scale = max(1.0, float(u.shape[1]) / float(u.shape[0])) ** 0.5
                out = (orth * aspect_scale).astype(g.dtype)
            else:
                # Defensive fallback if a non-2D leaf ever reaches Muon
                out = u.astype(g.dtype)
            return out, new_m

        leaves_g, treedef = jax.tree_util.tree_flatten(updates)
        leaves_m = jax.tree_util.tree_leaves(state.momentum_buffer)
        paired = [_update_leaf(g, m) for g, m in zip(leaves_g, leaves_m)]
        new_updates = jax.tree_util.tree_unflatten(treedef, [p[0] for p in paired])
        new_buf = jax.tree_util.tree_unflatten(treedef, [p[1] for p in paired])
        return new_updates, MuonState(momentum_buffer=new_buf)

    return optax.GradientTransformation(init_fn, update_fn)


def _extract_path_parts(path: Tuple[Any, ...]) -> Tuple[str, ...]:
    parts = []
    for k in path:
        if hasattr(k, "key"):
            parts.append(str(k.key))
        elif hasattr(k, "name"):
            parts.append(str(k.name))
        elif hasattr(k, "idx"):
            parts.append(str(k.idx))
        else:
            parts.append(str(k))
    return tuple(parts)


def _leaf_shape(leaf: Any) -> Tuple[int, ...]:
    if hasattr(leaf, "shape"):
        return tuple(int(d) for d in leaf.shape)
    if hasattr(leaf, "__getitem__"):
        arr = leaf[...]
        return tuple(int(d) for d in arr.shape)
    raise TypeError(f"Cannot determine shape of param leaf of type {type(leaf)}")


def classify_param_leaf(path: Tuple[Any, ...], leaf: Any) -> str:
    """Assign each parameter leaf to 'muon', 'adamw_decay', or 'adamw_no_decay'."""
    parts = [p.lower() for p in _extract_path_parts(path)]
    joined = ".".join(parts)
    shape = _leaf_shape(leaf)
    ndim = len(shape)

    # 1D tensors, scalars, norms, biases, gates, halting vectors -> AdamW without weight decay
    if ndim < 2 or min(shape) <= 1:
        return "adamw_no_decay"
    if any(tok in joined for tok in ("norm", "ln", "bias", "halt")):
        return "adamw_no_decay"

    # Embeddings / lm_head -> AdamW with weight decay (NOT Muon)
    if any(tok in joined for tok in ("embed", "lm_head")):
        return "adamw_decay"

    # Remaining 2D interior weight matrices -> Muon
    if ndim == 2 and not any(tok in joined for tok in _MUON_EXCLUDED_TOKENS):
        return "muon"

    return "adamw_decay"


def label_params(params: Any) -> Any:
    """Map a parameter pytree (nnx.State or dict) to optimizer partition labels."""
    return jax.tree_util.tree_map_with_path(classify_param_leaf, params)


def make_warmup_cosine_schedule(
    peak_lr: float,
    total_steps: int,
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.1,
) -> optax.Schedule:
    """Linear warmup from 0 to peak_lr, then cosine decay to peak_lr * min_lr_ratio."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(round(total_steps * float(warmup_frac))))
    if warmup_steps >= total_steps:
        warmup_steps = max(0, total_steps - 1)
    decay_steps = max(total_steps, warmup_steps + 1)
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=float(peak_lr),
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        end_value=float(peak_lr) * float(min_lr_ratio),
    )


def build_optimizer(
    train_cfg: TrainConfig,
    total_steps: Optional[int] = None,
    muon_beta: float = 0.95,
    muon_ns_steps: int = 5,
    adam_b1: float = 0.9,
    adam_b2: float = 0.95,
    adam_eps: float = 1e-8,
    min_lr_ratio: float = 0.1,
) -> Tuple[optax.GradientTransformation, Dict[str, optax.Schedule]]:
    """Build chained global-clip + Muon/AdamW multi_transform optimizer.

    Returns:
        (tx, schedules) where schedules = {"muon": muon_sched, "adamw": adam_sched}.
    """
    steps = int(train_cfg.n_steps if total_steps is None else total_steps)
    muon_lr = make_warmup_cosine_schedule(
        peak_lr=train_cfg.learning_rate_muon,
        total_steps=steps,
        warmup_frac=train_cfg.warmup_frac,
        min_lr_ratio=min_lr_ratio,
    )
    adam_lr = make_warmup_cosine_schedule(
        peak_lr=train_cfg.learning_rate_adam,
        total_steps=steps,
        warmup_frac=train_cfg.warmup_frac,
        min_lr_ratio=min_lr_ratio,
    )

    wd = float(train_cfg.weight_decay)

    muon_tx = optax.chain(
        scale_by_muon(beta=muon_beta, nesterov=True, ns_steps=muon_ns_steps),
        optax.add_decayed_weights(weight_decay=wd),
        optax.scale_by_learning_rate(muon_lr),
    )
    adamw_decay_tx = optax.adamw(
        learning_rate=adam_lr,
        b1=adam_b1,
        b2=adam_b2,
        eps=adam_eps,
        weight_decay=wd,
    )
    adamw_no_decay_tx = optax.adamw(
        learning_rate=adam_lr,
        b1=adam_b1,
        b2=adam_b2,
        eps=adam_eps,
        weight_decay=0.0,
    )

    tx = optax.chain(
        optax.clip_by_global_norm(float(train_cfg.grad_clip_norm)),
        optax.multi_transform(
            transforms={
                "muon": muon_tx,
                "adamw_decay": adamw_decay_tx,
                "adamw_no_decay": adamw_no_decay_tx,
            },
            param_labels=label_params,
        ),
    )
    return tx, {"muon": muon_lr, "adamw": adam_lr}


def inspect_param_partitions(model: nnx.Module) -> Dict[str, Any]:
    """Inspect how model parameters are partitioned between Muon and AdamW."""
    params_state = nnx.state(model, nnx.Param)
    summary: Dict[str, Dict[str, Any]] = {
        "muon": {"n_tensors": 0, "n_params": 0, "examples": []},
        "adamw_decay": {"n_tensors": 0, "n_params": 0, "examples": []},
        "adamw_no_decay": {"n_tensors": 0, "n_params": 0, "examples": []},
    }
    for path, leaf in jax.tree_util.tree_leaves_with_path(params_state):
        label = classify_param_leaf(path, leaf)
        shape = _leaf_shape(leaf)
        size = 1
        for d in shape:
            size *= d
        name = ".".join(_extract_path_parts(path))
        bucket = summary[label]
        bucket["n_tensors"] += 1
        bucket["n_params"] += size
        if len(bucket["examples"]) < 8:
            bucket["examples"].append(f"{name}{shape}")
    return summary
