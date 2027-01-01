"""Clean modular JAX / Flax NNX CausalLM for Stage 1 (exp_30m_clean).

Supports both Dense baselines (Exp 0a / Exp 0b) and LoopLM (I_4 -> R_8^L -> O_4)
with strictly isolated strategy flags:
  - use_input_inj : Gated input injection D(z_t, v) = alpha * z_t + delta * W_in(v)
                    + depth-aware residual scaling eps = lam / (N * sqrt(L)) in R_8.
  - use_two_loop  : Lower loop runs R_8; odd loop levels (t % 2 == 1) run an upper
                    full-stack prelude + core feedback pass (I_4 -> R_8), 0 extra params.
  - use_halting   : Per-step halting head h_t = sigmoid(w_h^T norm(z_t) + b_h) with
                    cumulative exit distribution p_t and fixed geometric prior KL loss.
  - use_noise     : Switchable feedback noise bottleneck (O -> [] -> O) with
                    sigma(T) = sigma_max * min(T, 1.5). NO disable_at_eval!

Compatible with modern Flax 0.12.x NNX & JAX 0.11.1.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
from flax import nnx

from configs.stage1_configs import ModelConfig

# Flax 0.12.x requires nnx.List for sequences of submodules.
_NNXList = getattr(nnx, "List", list)


def resolve_dtype(dtype: str | jnp.dtype) -> jnp.dtype:
    if isinstance(dtype, str):
        mapping = {
            "bfloat16": jnp.bfloat16,
            "bf16": jnp.bfloat16,
            "float32": jnp.float32,
            "fp32": jnp.float32,
            "float16": jnp.float16,
            "fp16": jnp.float16,
        }
        key = dtype.lower()
        if key not in mapping:
            raise ValueError(f"Unsupported dtype string: {dtype}")
        return mapping[key]
    return jnp.dtype(dtype)


def noise_bottleneck_dim(d_model: int) -> int:
    """Bottleneck width for feedback noise projection (multiple of 32 for W4A16)."""
    raw = max(32, d_model // 4)
    return ((raw + 31) // 32) * 32


# ---------------------------------------------------------------------------
# Core building blocks
# ---------------------------------------------------------------------------


class RMSNorm(nnx.Module):
    """RMSNorm strictly computed in FP32 (eps=1e-6) and cast back to compute dtype."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        self.d_model = int(d_model)
        self.eps = float(eps)
        self.scale = nnx.Param(jnp.ones((self.d_model,), dtype=jnp.float32))

    def __call__(self, x: jax.Array) -> jax.Array:
        in_dtype = x.dtype
        x_f32 = x.astype(jnp.float32)
        rms_inv = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + self.eps)
        y = x_f32 * rms_inv * self.scale[...].astype(jnp.float32)
        return y.astype(in_dtype)


def compute_rope_freqs(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    offset: int = 0,
) -> Tuple[jax.Array, jax.Array]:
    """Compute RoPE cos/sin tables in FP32 for arbitrary context length extrapolation."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    half_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim)))
    positions = jnp.arange(offset, offset + seq_len, dtype=jnp.float32)
    freqs = jnp.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    return jnp.cos(freqs), jnp.sin(freqs)


def apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Apply split-half rotary embeddings in FP32 and cast back to x.dtype.

    Args:
        x: (B, S, H, head_dim)
        cos, sin: (S, head_dim // 2) in FP32
    """
    in_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    half = x_f32.shape[-1] // 2
    x1 = x_f32[..., :half]
    x2 = x_f32[..., half:]
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    out = jnp.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)
    return out.astype(in_dtype)


class Attention(nnx.Module):
    """Grouped-Query Attention (GQA) with RoPE and causal masking."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        compute_dtype: jnp.dtype,
        resid_init_scale: float,
        rngs: nnx.Rngs,
    ):
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        init_in = nnx.initializers.normal(stddev=0.02)
        init_out = nnx.initializers.normal(stddev=0.02 * resid_init_scale)

        self.w_q = nnx.Linear(
            self.d_model, q_dim, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32,
            kernel_init=init_in, rngs=rngs,
        )
        self.w_k = nnx.Linear(
            self.d_model, kv_dim, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32,
            kernel_init=init_in, rngs=rngs,
        )
        self.w_v = nnx.Linear(
            self.d_model, kv_dim, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32,
            kernel_init=init_in, rngs=rngs,
        )
        self.w_o = nnx.Linear(
            q_dim, self.d_model, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32,
            kernel_init=init_out, rngs=rngs,
        )

    def __call__(self, x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
        bsz, seq_len, _ = x.shape

        q = self.w_q(x).reshape(bsz, seq_len, self.n_heads, self.head_dim)
        k = self.w_k(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
        v = self.w_v(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = jnp.repeat(k, self.n_rep, axis=2)
            v = jnp.repeat(v, self.n_rep, axis=2)

        # (B, H, S, D_h)
        q = jnp.transpose(q, (0, 2, 1, 3))
        k = jnp.transpose(k, (0, 2, 1, 3))
        v = jnp.transpose(v, (0, 2, 1, 3))

        # Explicit einsum + FP32 softmax works identically across Turing/Ampere/TPU/CPU
        scores = jnp.einsum("bhsd,bhtd->bhst", q, k, preferred_element_type=jnp.float32) * self.scale
        causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
        scores = jnp.where(causal_mask[None, None, :, :], scores, jnp.array(-1e9, dtype=jnp.float32))
        probs = jax.nn.softmax(scores, axis=-1).astype(x.dtype)

        # Request FP32 accumulation explicitly, including on mixed-precision runs.
        out = jnp.einsum(
            "bhst,bhtd->bhsd",
            probs,
            v,
            preferred_element_type=jnp.float32,
        ).astype(x.dtype)
        out = jnp.transpose(out, (0, 2, 1, 3)).reshape(bsz, seq_len, self.n_heads * self.head_dim)
        return self.w_o(out)


class SwiGLU(nnx.Module):
    """SwiGLU feed-forward network: d_model -> mlp_dim -> d_model."""

    def __init__(
        self,
        d_model: int,
        mlp_dim: int,
        compute_dtype: jnp.dtype,
        resid_init_scale: float,
        rngs: nnx.Rngs,
    ):
        init_in = nnx.initializers.normal(stddev=0.02)
        init_out = nnx.initializers.normal(stddev=0.02 * resid_init_scale)

        self.w_gate = nnx.Linear(
            d_model, mlp_dim, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32,
            kernel_init=init_in, rngs=rngs,
        )
        self.w_up = nnx.Linear(
            d_model, mlp_dim, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32,
            kernel_init=init_in, rngs=rngs,
        )
        self.w_down = nnx.Linear(
            mlp_dim, d_model, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32,
            kernel_init=init_out, rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.w_down(jax.nn.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nnx.Module):
    """Pre-norm Transformer block with optional depth-aware residual scaling."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        mlp_dim: int,
        norm_eps: float,
        compute_dtype: jnp.dtype,
        resid_init_scale: float,
        rngs: nnx.Rngs,
    ):
        self.norm1 = RMSNorm(d_model, eps=norm_eps)
        self.attn = Attention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            compute_dtype=compute_dtype,
            resid_init_scale=resid_init_scale,
            rngs=rngs,
        )
        self.norm2 = RMSNorm(d_model, eps=norm_eps)
        self.mlp = SwiGLU(
            d_model=d_model,
            mlp_dim=mlp_dim,
            compute_dtype=compute_dtype,
            resid_init_scale=resid_init_scale,
            rngs=rngs,
        )

    def __call__(
        self,
        x: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        res_scale: Optional[jax.Array] = None,
    ) -> jax.Array:
        h = self.attn(self.norm1(x), cos, sin)
        if res_scale is not None:
            h = h * res_scale.astype(h.dtype)
        x = x + h

        h2 = self.mlp(self.norm2(x))
        if res_scale is not None:
            h2 = h2 * res_scale.astype(h2.dtype)
        x = x + h2
        return x


class BlockStack(nnx.Module):
    """Sequential stack of TransformerBlocks (clean unit for nnx.remat)."""

    def __init__(self, blocks: List[TransformerBlock]):
        self.blocks = _NNXList(blocks)

    def __call__(
        self,
        x: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        res_scale: Optional[jax.Array] = None,
    ) -> jax.Array:
        for block in self.blocks:
            x = block(x, cos, sin, res_scale=res_scale)
        return x


@nnx.remat
def _remat_stack_plain(stack: BlockStack, x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    return stack(x, cos, sin, res_scale=None)


@nnx.remat
def _remat_stack_scaled(
    stack: BlockStack,
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    res_scale: jax.Array,
) -> jax.Array:
    return stack(x, cos, sin, res_scale=res_scale)


# ---------------------------------------------------------------------------
# Strategy modules (instantiated ONLY when their respective flag is True)
# ---------------------------------------------------------------------------


class InputInjection(nnx.Module):
    """Gated input injection: D(z_t, v) = alpha * z_t + delta * W_in(v)."""

    def __init__(self, d_model: int, compute_dtype: jnp.dtype, rngs: nnx.Rngs):
        self.alpha = nnx.Param(jnp.ones((d_model,), dtype=jnp.float32))
        self.delta = nnx.Param(jnp.full((d_model,), 0.1, dtype=jnp.float32))
        self.w_in = nnx.Linear(
            d_model, d_model, use_bias=False, dtype=compute_dtype, param_dtype=jnp.float32,
            kernel_init=nnx.initializers.normal(stddev=0.02), rngs=rngs,
        )

    def __call__(self, z: jax.Array, v: jax.Array) -> jax.Array:
        dtype = z.dtype
        v_proj = self.w_in(v)
        return self.alpha[...].astype(dtype) * z + self.delta[...].astype(dtype) * v_proj


class HaltingHead(nnx.Module):
    """Adaptive halting head: lambda_t = sigmoid(w_h^T RMSNorm(z_t) + b_h)."""

    def __init__(self, d_model: int, norm_eps: float, prior_lambda: float, rngs: nnx.Rngs):
        self.norm = RMSNorm(d_model, eps=norm_eps)
        # Initialize bias to logit(prior_lambda) so step-0 distribution matches prior
        p = min(max(float(prior_lambda), 1e-4), 1.0 - 1e-4)
        init_bias = math.log(p / (1.0 - p))
        self.proj = nnx.Linear(
            d_model,
            1,
            use_bias=True,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            kernel_init=nnx.initializers.zeros,
            bias_init=nnx.initializers.constant(init_bias),
            rngs=rngs,
        )

    def __call__(self, z: jax.Array) -> jax.Array:
        h = self.norm(z).astype(jnp.float32)
        logits = self.proj(h)[..., 0]  # (B, S) in FP32
        return jax.nn.sigmoid(logits)


class FeedbackNoiseBottleneck(nnx.Module):
    """Switchable feedback noise bottleneck (O -> [] -> O).

    Computes sigma(T) = sigma_max * min(T, 1.5) when T > 0 else 0.0.
    Strictly NO disable_at_eval flag: temperature governs noise identically at
    both training and evaluation.
    """

    def __init__(
        self,
        d_model: int,
        bottleneck_dim: int,
        sigma_max: float,
        norm_eps: float,
        compute_dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ):
        self.d_model = int(d_model)
        self.bottleneck_dim = int(bottleneck_dim)
        self.sigma_max = float(sigma_max)

        self.norm = RMSNorm(d_model, eps=norm_eps)
        self.down = nnx.Linear(
            d_model,
            self.bottleneck_dim,
            use_bias=False,
            dtype=compute_dtype,
            param_dtype=jnp.float32,
            kernel_init=nnx.initializers.normal(stddev=0.02),
            rngs=rngs,
        )
        self.up = nnx.Linear(
            self.bottleneck_dim,
            d_model,
            use_bias=False,
            dtype=compute_dtype,
            param_dtype=jnp.float32,
            kernel_init=nnx.initializers.normal(stddev=0.01),
            rngs=rngs,
        )

    def compute_sigma(self, temperature: float | jax.Array) -> jax.Array:
        t = jnp.asarray(temperature, dtype=jnp.float32)
        return jnp.where(t > 0.0, self.sigma_max * jnp.minimum(t, 1.5), jnp.array(0.0, dtype=jnp.float32))

    def __call__(
        self,
        z: jax.Array,
        temperature: float | jax.Array,
        noise_key: Optional[jax.Array] = None,
    ) -> Tuple[jax.Array, jax.Array]:
        sigma = self.compute_sigma(temperature)
        h = self.down(self.norm(z))  # (B, S, bottleneck_dim)

        if noise_key is not None:
            eps = jax.random.normal(noise_key, shape=h.shape, dtype=jnp.float32)
            h = h + (sigma * eps).astype(h.dtype)
        else:
            # Allow temperature=0.0 without a key; reject non-zero concrete temperature without key.
            if not isinstance(temperature, jax.core.Tracer) and float(temperature) > 0.0:
                raise ValueError(
                    "noise_key must be provided when use_noise=True and temperature > 0.0"
                )

        return z + self.up(h), sigma


# ---------------------------------------------------------------------------
# Main CausalLM Module
# ---------------------------------------------------------------------------


class CausalLM(nnx.Module):
    """Unified Dense / LoopLM Causal Language Model in Flax NNX.

    Dense (`arch="dense"`):
        embed -> layers[0..n_layers-1] -> final_norm -> tied lm_head

    LoopLM (`arch="looplm"`):
        v = prelude(embed(x))          # I_4
        z = v
        for t in 0 .. n_loops - 1:     # R_8^L (skipped when n_loops == 0)
            if use_input_inj: z = D(z, v)
            if use_noise:     z = z + NoiseBottleneck(z, sigma(T))
            if use_two_loop and (t % 2 == 1):
                z = prelude(z)         # Upper full-stack feedback I_4 -> R_8
            z = core(z, res_scale=eps if use_input_inj else None)
            if use_halting:   record lambda_t and coda/lm_head logits_t
        logits = lm_head(final_norm(coda(z)))  # O_4
    """

    def __init__(self, cfg: ModelConfig, rngs: nnx.Rngs):
        self.cfg = cfg
        self.arch = cfg.arch
        self.compute_dtype = resolve_dtype(cfg.dtype)
        self.rope_theta = float(cfg.rope_theta)
        self.use_remat = bool(cfg.use_remat)
        self.tie_embeddings = bool(cfg.tie_embeddings)

        # Strategy flags
        self.use_input_inj = bool(cfg.use_input_inj) and (cfg.arch == "looplm")
        self.use_two_loop = bool(cfg.use_two_loop) and (cfg.arch == "looplm")
        self.use_halting = bool(cfg.use_halting) and (cfg.arch == "looplm")
        self.use_noise = bool(cfg.use_noise) and (cfg.arch == "looplm")

        # Token embedding (shared with lm_head when tie_embeddings=True)
        self.embed = nnx.Embed(
            num_embeddings=cfg.vocab_size,
            features=cfg.d_model,
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
            embedding_init=nnx.initializers.normal(stddev=0.02),
            rngs=rngs,
        )

        if self.arch == "dense":
            n_total = cfg.n_layers
            resid_scale = 1.0 / math.sqrt(2.0 * max(n_total, 1))
            self.layers = BlockStack([
                TransformerBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    n_kv_heads=cfg.n_kv_heads,
                    head_dim=cfg.head_dim,
                    mlp_dim=cfg.mlp_dim,
                    norm_eps=cfg.norm_eps,
                    compute_dtype=self.compute_dtype,
                    resid_init_scale=resid_scale,
                    rngs=rngs,
                )
                for _ in range(cfg.n_layers)
            ])
        elif self.arch == "looplm":
            # Count the longest residual path. Halting readouts branch off
            # the recurrent state, so their codas do not feed subsequent steps.
            train_loops = cfg.n_loops_train
            n_effective = cfg.n_prelude + cfg.n_core * train_loops + cfg.n_coda
            if self.use_two_loop:
                n_effective += cfg.n_prelude * (train_loops // 2)
            resid_scale = 1.0 / math.sqrt(2.0 * max(n_effective, 1))

            def _make_stack(n: int) -> BlockStack:
                return BlockStack([
                    TransformerBlock(
                        d_model=cfg.d_model,
                        n_heads=cfg.n_heads,
                        n_kv_heads=cfg.n_kv_heads,
                        head_dim=cfg.head_dim,
                        mlp_dim=cfg.mlp_dim,
                        norm_eps=cfg.norm_eps,
                        compute_dtype=self.compute_dtype,
                        resid_init_scale=resid_scale,
                        rngs=rngs,
                    )
                    for _ in range(n)
                ])

            self.prelude = _make_stack(cfg.n_prelude)
            self.core = _make_stack(cfg.n_core)
            self.coda = _make_stack(cfg.n_coda)

            if self.use_input_inj:
                self.input_inj = InputInjection(cfg.d_model, self.compute_dtype, rngs=rngs)
                self.res_scale_lambda = nnx.Param(
                    jnp.array(cfg.res_scale_lambda_init, dtype=jnp.float32)
                )

            if self.use_halting:
                self.halting_head = HaltingHead(
                    d_model=cfg.d_model,
                    norm_eps=cfg.norm_eps,
                    prior_lambda=cfg.halting_prior_lambda,
                    rngs=rngs,
                )

            if self.use_noise:
                self.noise_bottleneck = FeedbackNoiseBottleneck(
                    d_model=cfg.d_model,
                    bottleneck_dim=noise_bottleneck_dim(cfg.d_model),
                    sigma_max=cfg.noise_sigma_max,
                    norm_eps=cfg.norm_eps,
                    compute_dtype=self.compute_dtype,
                    rngs=rngs,
                )
        else:
            raise ValueError(f"Unknown arch: {self.arch!r} (expected 'dense' or 'looplm')")

        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        if not self.tie_embeddings:
            self.lm_head = nnx.Linear(
                cfg.d_model,
                cfg.vocab_size,
                use_bias=False,
                dtype=self.compute_dtype,
                param_dtype=jnp.float32,
                kernel_init=nnx.initializers.normal(stddev=0.02),
                rngs=rngs,
            )

    def _run_stack(
        self,
        stack: BlockStack,
        x: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        res_scale: Optional[jax.Array] = None,
    ) -> jax.Array:
        if res_scale is None:
            if self.use_remat:
                return _remat_stack_plain(stack, x, cos, sin)
            return stack(x, cos, sin, res_scale=None)
        if self.use_remat:
            return _remat_stack_scaled(stack, x, cos, sin, res_scale)
        return stack(x, cos, sin, res_scale=res_scale)

    def _project_logits(self, h: jax.Array) -> jax.Array:
        h = self.final_norm(h)
        if self.tie_embeddings:
            w = self.embed.embedding[...].astype(self.compute_dtype)
            logits = jnp.einsum("bsd,vd->bsv", h.astype(self.compute_dtype), w)
        else:
            logits = self.lm_head(h)
        return logits

    def __call__(
        self,
        input_ids: jax.Array,
        n_loops: Optional[int] = None,
        temperature: float | jax.Array = 0.0,
        noise_key: Optional[jax.Array] = None,
        return_aux: bool = False,
        return_all_steps: bool = False,
        output_positions: Optional[jax.Array] = None,
    ) -> jax.Array | Tuple[jax.Array, Dict[str, Any]]:
        """Forward pass for both Dense and LoopLM.

        Args:
            input_ids: (B, S) integer token IDs.
            n_loops: Loop count override for LoopLM (e.g. 0, 2, 4, 8). Ignored for dense.
            temperature: Noise temperature T for use_noise (sigma = sigma_max * min(T, 1.5)).
                         Active at BOTH train and eval (no disable_at_eval).
            noise_key: PRNG key for use_noise when temperature > 0.
            output_positions: Optional (B,) tail indices for decoding. Projects only
                              those hidden states, returning (B, 1, V).
            return_aux: If True, returns (logits, aux_dict).
            return_all_steps: If True and use_halting=True with n_loops > 0, includes
                              `logits_per_step` of shape (L, B, S, V) in aux_dict.
        """
        bsz, seq_len = input_ids.shape
        if output_positions is not None and (output_positions.shape != (bsz,) or return_all_steps):
            raise ValueError("output_positions needs one index per row and inference mode")

        def select(h):
            if output_positions is None:
                return h
            return h[jnp.arange(bsz), output_positions][:, None, ...]

        if seq_len < 1:
            raise ValueError("input_ids must have a non-empty sequence dimension")
        cos, sin = compute_rope_freqs(seq_len, self.cfg.head_dim, theta=self.rope_theta)
        x = self.embed(input_ids).astype(self.compute_dtype)

        aux: Dict[str, Any] = {
            "temperature": temperature,
            "sigma": jnp.array(0.0, dtype=jnp.float32),
            "halting_probs": None,
            "halt_lambdas": None,
            "expected_steps": None,
            "logits_per_step": None,
        }

        if self.arch == "dense":
            aux["n_loops"] = 1
            x = self._run_stack(self.layers, x, cos, sin, res_scale=None)
            logits = self._project_logits(select(x))
            return (logits, aux) if return_aux else logits

        # LoopLM: I_4 -> R_8^L -> O_4
        L = self.cfg.n_loops_train if n_loops is None else int(n_loops)
        if L < 0:
            raise ValueError(f"n_loops must be >= 0, got {L}")
        aux["n_loops"] = L

        # A traced non-zero temperature cannot be inspected with float(). Fail
        # early instead of silently turning off noise inside jax.jit when the
        # caller forgot the PRNG key.
        if L and self.use_noise and noise_key is None and isinstance(temperature, jax.core.Tracer):
            raise ValueError(
                "noise_key is required for use_noise when temperature is traced; "
                "pass a key even for a deterministic T=0 call"
            )

        # Prelude (I_4)
        v = self._run_stack(self.prelude, x, cos, sin, res_scale=None)
        z = v

        if L == 0:
            # L=0 skips R_8 entirely and runs I_4 -> O_4
            out = self._run_stack(self.coda, z, cos, sin, res_scale=None)
            logits = self._project_logits(select(out))
            if self.use_halting:
                aux["expected_steps"] = jnp.zeros((bsz, seq_len), dtype=jnp.float32)
            return (logits, aux) if return_aux else logits

        # Depth-aware residual scaling eps = lam / (n_core * sqrt(max(L, 1))) ONLY for use_input_inj
        core_res_scale: Optional[jax.Array] = None
        if self.use_input_inj:
            denom = float(self.cfg.n_core) * math.sqrt(float(max(L, 1)))
            core_res_scale = (self.res_scale_lambda[...] / denom).astype(self.compute_dtype)

        halt_lambdas: List[jax.Array] = []
        halting_probs_list: List[jax.Array] = []
        step_logits_list: List[jax.Array] = []
        weighted_logits_accum: Optional[jax.Array] = None
        survival = jnp.ones((bsz, seq_len), dtype=jnp.float32)
        sigma_val = jnp.array(0.0, dtype=jnp.float32)

        for t in range(L):
            if self.use_input_inj:
                z = self.input_inj(z, v)

            if self.use_noise:
                step_key = jax.random.fold_in(noise_key, t) if noise_key is not None else None
                z, sigma_val = self.noise_bottleneck(z, temperature=temperature, noise_key=step_key)

            # Two-Loop: odd levels run upper full-stack prelude + core feedback (I_4 -> R_8)
            if self.use_two_loop and (t % 2 == 1):
                z = self._run_stack(self.prelude, z, cos, sin, res_scale=None)

            # Lower core loop (R_8)
            z = self._run_stack(self.core, z, cos, sin, res_scale=core_res_scale)

            if self.use_halting:
                step_out = self._run_stack(self.coda, z, cos, sin, res_scale=None)
                step_logits = self._project_logits(select(step_out))

                # The last loop is the mandatory exit. There is no useful
                # learned probability after the final available output, so do
                # not evaluate the halting head there.
                if t < L - 1:
                    lam_t = self.halting_head(z)  # (B, S) FP32
                    p_t = survival * lam_t
                    survival = survival * (1.0 - lam_t)
                else:
                    lam_t = jnp.ones_like(survival)
                    p_t = survival

                halt_lambdas.append(lam_t)
                halting_probs_list.append(p_t)
                if return_all_steps:
                    step_logits_list.append(step_logits)
                else:
                    step_logits_f32 = step_logits.astype(jnp.float32)
                    weighted = select(p_t)[..., None] * step_logits_f32
                    weighted_logits_accum = (
                        weighted if weighted_logits_accum is None
                        else weighted_logits_accum + weighted
                    )

        aux["sigma"] = sigma_val

        if self.use_halting:
            lambdas = jnp.stack(halt_lambdas, axis=0)  # (L, B, S) FP32
            halting_probs = jnp.stack(halting_probs_list, axis=0)  # (L, B, S) FP32
            step_indices = jnp.arange(1, L + 1, dtype=jnp.float32)[:, None, None]
            expected_steps = jnp.sum(halting_probs * step_indices, axis=0)  # (B, S)

            aux["halting_probs"] = halting_probs
            aux["halt_lambdas"] = lambdas
            # Keep the full map so callers can mask padding or select the
            # current autoregressive tail position. Averaging over padded
            # positions made the old metric depend on bucket layout.
            aux["expected_steps"] = expected_steps
            if return_all_steps:
                logits_per_step = jnp.stack(step_logits_list, axis=0)  # (L, B, S, V)
                aux["logits_per_step"] = logits_per_step
                weighted_logits_accum = jnp.sum(
                    halting_probs[..., None] * logits_per_step.astype(jnp.float32),
                    axis=0,
                )
            if weighted_logits_accum is None:
                raise RuntimeError("halting produced no weighted logits")
            logits = weighted_logits_accum.astype(self.compute_dtype)
        else:
            out = self._run_stack(self.coda, z, cos, sin, res_scale=None)
            logits = self._project_logits(select(out))

        return (logits, aux) if return_aux else logits


# ---------------------------------------------------------------------------
# Losses, Parameter Counting, Eval & Generation Helpers
# ---------------------------------------------------------------------------


def _token_cross_entropy(logits: jax.Array, targets: jax.Array) -> jax.Array:
    """Numerically stable FP32 per-token cross-entropy without extra deps."""
    logits_f32 = logits.astype(jnp.float32)
    log_probs = jax.nn.log_softmax(logits_f32, axis=-1)
    target_log_probs = jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
    return -target_log_probs


def halting_loss(
    logits_per_step: jax.Array,
    targets: jax.Array,
    loss_mask: jax.Array,
    p_t: jax.Array,
    prior_lambda: float = 0.3,
    kl_weight: float = 0.05,
    normalizers=None,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Expected cross-entropy across loop exits + KL divergence to truncated geometric prior.

    Args:
        logits_per_step: (L, B, S, V) logits for each loop step t = 0..L-1.
        targets: (B, S) int32 target token IDs.
        loss_mask: (B, S) float32 non-negative token weights (0 for pad).
        p_t: (L, B, S) FP32 cumulative exit probabilities summing to 1 over L.
        prior_lambda: Fixed geometric prior halting probability (default 0.3).
        kl_weight: Weight on KL(p || Geom(prior_lambda)) (default 0.05).

    Returns:
        (total_loss, metrics_dict)
    """
    L = logits_per_step.shape[0]
    p_f32 = p_t.astype(jnp.float32)
    mask_f32 = loss_mask.astype(jnp.float32)

    # Per-step cross-entropy: (L, B, S)
    ce_steps = jax.vmap(lambda lg: _token_cross_entropy(lg, targets))(logits_per_step)
    expected_ce = jnp.sum(p_f32 * ce_steps, axis=0)  # (B, S)
    task_mass = jnp.sum(mask_f32) if normalizers is None else normalizers[0]
    task_loss = jnp.sum(expected_ce * mask_f32) / jnp.maximum(task_mass, 1e-8)

    # Truncated geometric prior q_t on {0..L-1}, summing strictly to 1
    lam = float(prior_lambda)
    q_vals = [((1.0 - lam) ** t) * lam for t in range(L - 1)]
    q_vals.append((1.0 - lam) ** (L - 1))
    q = jnp.asarray(q_vals, dtype=jnp.float32)[:, None, None]  # (L, 1, 1)

    eps = 1e-8
    kl_per_token = jnp.sum(p_f32 * (jnp.log(p_f32 + eps) - jnp.log(q + eps)), axis=0)  # (B, S)
    valid = (mask_f32 > 0.0).astype(jnp.float32)
    kl_mass = jnp.sum(valid) if normalizers is None else normalizers[1]
    kl_loss = jnp.sum(kl_per_token * valid) / jnp.maximum(kl_mass, 1e-8)

    total_loss = task_loss + float(kl_weight) * kl_loss
    step_idx = jnp.arange(1, L + 1, dtype=jnp.float32)[:, None, None]
    exp_steps = jnp.sum(jnp.sum(p_f32 * step_idx, axis=0) * valid) / jnp.maximum(jnp.sum(valid), 1e-8)

    return total_loss, {
        "task_loss": task_loss,
        "kl_loss": kl_loss,
        "expected_steps": exp_steps,
    }


def _path_str(path: Tuple[Any, ...]) -> str:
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
    return ".".join(parts)


def count_params(model: CausalLM) -> Dict[str, int]:
    """Return exact total, embedding, and non-embedding parameter counts."""
    params_state = nnx.state(model, nnx.Param)
    total = 0
    embedding = 0
    for path, leaf in jax.tree_util.tree_leaves_with_path(params_state):
        arr = leaf[...] if hasattr(leaf, "__getitem__") and not isinstance(leaf, jax.Array) else leaf
        n = int(arr.size)
        total += n
        if "embed" in _path_str(path).lower():
            embedding += n
    return {
        "total": total,
        "embedding": embedding,
        "non_embedding": total - embedding,
    }


def forward_eval(
    model: CausalLM,
    input_ids: jax.Array,
    n_loops: int = 4,
    temperature: float = 0.0,
    noise_key: Optional[jax.Array] = None,
) -> Tuple[jax.Array, Dict[str, Any]]:
    """Canonical evaluation forward pass (NO disable_at_eval for noise!)."""
    return model(
        input_ids,
        n_loops=n_loops,
        temperature=temperature,
        noise_key=noise_key,
        return_aux=True,
        return_all_steps=False,
    )


def _pad_bucket(length: int, granularity: int = 64) -> int:
    return max(granularity, ((length + granularity - 1) // granularity) * granularity)


def generate_greedy(
    model: CausalLM,
    prompt_ids: jax.Array,
    max_new_tokens: int,
    eos_id: int,
    n_loops: int = 4,
    temperature: float = 0.0,
    noise_key: Optional[jax.Array] = None,
    pad_id: int = 0,
) -> jax.Array:
    """Greedy decoding with bucket-padded JIT forward (fast & bit-exact due to causal mask).

    For use_noise=True, temperature and folded noise_key remain active on every decode step.
    Accepts either 1D (S,) or 2D (B, S) prompt_ids and returns the same rank.
    """
    ids = jnp.asarray(prompt_ids, dtype=jnp.int32)
    if ids.ndim not in (1, 2) or not ids.size or max_new_tokens < 0:
        raise ValueError("Expected non-empty prompts and nonnegative max_new_tokens")
    if model.use_noise and noise_key is None:
        if float(temperature) != 0.0:
            raise ValueError("Provide noise_key for stochastic generation")
        noise_key = jax.random.key(0)
    squeeze_batch = ids.ndim == 1
    if squeeze_batch:
        ids = ids[None, :]

    bsz, prompt_len = ids.shape
    max_total = prompt_len + int(max_new_tokens)
    buf_len = _pad_bucket(max_total, granularity=64)

    buf = jnp.full((bsz, buf_len), int(pad_id), dtype=jnp.int32)
    buf = buf.at[:, :prompt_len].set(ids)

    graphdef, state = nnx.split(model)
    n_loops_int = int(n_loops)
    temp_arr = jnp.asarray(temperature, dtype=jnp.float32)

    @jax.jit
    def _step_logits(st, seq_buf, pos_idx, temp, key):
        m = nnx.merge(graphdef, st)
        logits, _ = m(
            seq_buf,
            n_loops=n_loops_int,
            temperature=temp,
            noise_key=key,
            return_aux=True,
            return_all_steps=False,
            output_positions=jnp.full((seq_buf.shape[0],), pos_idx),
        )
        return logits[:, 0, :]

    finished = jnp.zeros((bsz,), dtype=jnp.bool_)
    cur_len = prompt_len

    for step in range(int(max_new_tokens)):
        step_key = jax.random.fold_in(noise_key, step) if noise_key is not None else None
        next_logits = _step_logits(state, buf, cur_len - 1, temp_arr, step_key)
        next_tok = jnp.argmax(next_logits, axis=-1).astype(jnp.int32)
        next_tok = jnp.where(finished, int(eos_id), next_tok)
        buf = buf.at[:, cur_len].set(next_tok)
        cur_len += 1
        finished = finished | (next_tok == int(eos_id))
        if bool(jnp.all(finished)):
            break

    out = buf[:, :cur_len]
    return out[0] if squeeze_batch else out
