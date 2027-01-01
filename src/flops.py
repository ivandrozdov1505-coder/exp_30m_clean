"""Analytical FLOPs & XLA cost_analysis verification for Stage 1 (exp_30m_clean).

Accounts for every matmul in Dense and LoopLM architectures:
  - GQA Q, K, V, O projections
  - Causal attention QK^T and AV (scales with seq_len)
  - SwiGLU gate, up, down projections
  - Tied (or untied) lm_head projection
  - Strategy overheads:
      * use_input_inj : W_in(v) matmul per loop step
      * use_two_loop  : exact odd-level prelude passes ((L // 2) * n_prelude extra block passes)
      * use_halting   : halting head projection per step + per-step coda/lm_head evaluation
      * use_noise     : O -> [] -> O bottleneck down + up projections per loop step

Also provides `measure_xla_flops` using compiled XLA `cost_analysis()` and verifies
exact FLOPs/token parity between `exp0b_dense_match` and `exp1_base_looplm (L=4)`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from configs.stage1_configs import ModelConfig, get_phase1a_configs


def _noise_bot_dim(d_model: int) -> int:
    raw = max(32, d_model // 4)
    return ((raw + 31) // 32) * 32


def analytical_params(cfg: ModelConfig) -> Dict[str, int]:
    """Compute exact analytical parameter counts matching CausalLM(cfg) to the single param."""
    d = cfg.d_model
    d_attn = cfg.n_heads * cfg.head_dim
    d_kv = cfg.n_kv_heads * cfg.head_dim
    m = cfg.mlp_dim
    v = cfg.vocab_size

    # Per TransformerBlock: W_q, W_k, W_v, W_o + SwiGLU (3*d*m) + 2 RMSNorms (2*d)
    attn_params = d * d_attn + d * d_kv + d * d_kv + d_attn * d
    mlp_params = 3 * d * m
    block_norm_params = 2 * d
    per_block = attn_params + mlp_params + block_norm_params

    n_blocks = cfg.n_layers if cfg.arch == "dense" else (cfg.n_prelude + cfg.n_core + cfg.n_coda)
    blocks_total = n_blocks * per_block

    emb_params = v * d
    lm_head_params = 0 if cfg.tie_embeddings else (v * d)
    final_norm_params = d

    extra_input_inj = 0
    extra_halting = 0
    extra_noise = 0
    if cfg.arch == "looplm":
        if cfg.use_input_inj:
            # alpha (d) + delta (d) + w_in (d*d) + res_scale_lambda (1)
            extra_input_inj = d + d + (d * d) + 1
        if cfg.use_halting:
            # halt norm (d) + linear(d -> 1, bias=True) (d + 1)
            extra_halting = d + d + 1
        if cfg.use_noise:
            d_bot = _noise_bot_dim(d)
            # norm (d) + down (d*d_bot) + up (d_bot*d)
            extra_noise = d + 2 * d * d_bot

    total = blocks_total + emb_params + lm_head_params + final_norm_params + extra_input_inj + extra_halting + extra_noise
    return {
        "total": total,
        "embedding": emb_params,
        "non_embedding": total - emb_params,
        "blocks": blocks_total,
        "per_block": per_block,
        "n_blocks": n_blocks,
        "extra_input_inj": extra_input_inj,
        "extra_halting": extra_halting,
        "extra_noise": extra_noise,
    }


def analytical_flops(
    cfg: ModelConfig,
    seq_len: int = 256,
    n_loops: Optional[int] = None,
    batch_size: int = 1,
    halting_eval_all_steps: bool = True,
) -> Dict[str, Any]:
    """Compute exact analytical forward FLOPs/token and FLOPs/forward.

    Matmul FLOPs follow standard 2*M*K*N convention (matching XLA cost_analysis).
    Elementwise FLOPs (RMSNorm, RoPE, Softmax, SwiGLU silu*mul, residual adds) are
    also tracked separately so both matmul-only and total FLOPs are transparent.
    """
    d = cfg.d_model
    d_attn = cfg.n_heads * cfg.head_dim
    d_kv = cfg.n_kv_heads * cfg.head_dim
    m = cfg.mlp_dim
    v = cfg.vocab_size
    s = int(seq_len)

    # Per TransformerBlock pass (per token):
    # Linear matmuls: Q (2*d*d_attn), K (2*d*d_kv), V (2*d*d_kv), O (2*d_attn*d)
    block_attn_proj = 4 * d * (d_attn + d_kv)
    # Attention matmuls: QK^T (2*s*d_attn) + AV (2*s*d_attn)
    block_attn_qkav = 4 * s * d_attn
    # SwiGLU matmuls: gate + up + down
    block_mlp = 6 * d * m
    block_matmul = block_attn_proj + block_attn_qkav + block_mlp

    # Approximate elementwise FLOPs per block pass per token:
    # 2 RMSNorm (~5d each) + RoPE (3*(d_attn+d_kv)) + Softmax (~5*H*s) + SwiGLU act (~4m) + 2 resid adds (2d)
    block_elem = (10 * d) + (3 * (d_attn + d_kv)) + (5 * cfg.n_heads * s) + (4 * m) + (2 * d)

    if cfg.arch == "dense":
        L = 1
        prelude_passes = 0
        core_passes = 0
        coda_passes = 0
        total_block_passes = cfg.n_layers
        n_head_passes = 1
        extra_matmul = 0
        extra_elem = 0
    else:
        L = cfg.n_loops_train if n_loops is None else int(n_loops)
        # Initial prelude I_4 + odd-level upper full-stack prelude passes (t % 2 == 1 -> L // 2 times)
        upper_prelude_repeats = (L // 2) if cfg.use_two_loop else 0
        prelude_passes = cfg.n_prelude * (1 + upper_prelude_repeats)
        core_passes = cfg.n_core * L

        if cfg.use_halting and L > 0 and halting_eval_all_steps:
            coda_passes = cfg.n_coda * L
            n_head_passes = L
        else:
            coda_passes = cfg.n_coda
            n_head_passes = 1

        total_block_passes = prelude_passes + core_passes + coda_passes

        extra_matmul = 0
        extra_elem = 0
        if cfg.use_input_inj and L > 0:
            # W_in(v): 2*d*d per loop step + elementwise alpha*z + delta*proj + res_scale
            extra_matmul += L * (2 * d * d)
            extra_elem += L * (3 * d) + core_passes * (2 * d)
        if cfg.use_halting and L > 0:
            # Final exit is mandatory. Only earlier exits predict a hazard.
            extra_matmul += (L - 1) * (2 * d)
            extra_elem += (L - 1) * (5 * d + 4) + L * (2 * v + 4)
        if cfg.use_noise and L > 0:
            d_bot = _noise_bot_dim(d)
            # down (2*d*d_bot) + up (2*d_bot*d) per loop step
            extra_matmul += L * (4 * d * d_bot)
            extra_elem += L * (5 * d + 2 * d_bot + d)

    lm_head_matmul = n_head_passes * (2 * d * v)
    final_norm_elem = n_head_passes * (5 * d)

    matmul_per_token = total_block_passes * block_matmul + lm_head_matmul + extra_matmul
    elem_per_token = total_block_passes * block_elem + final_norm_elem + extra_elem
    total_per_token = matmul_per_token + elem_per_token

    tokens = int(batch_size) * s
    return {
        "name": cfg.name,
        "arch": cfg.arch,
        "seq_len": s,
        "batch_size": int(batch_size),
        "n_loops": L,
        "prelude_passes": prelude_passes,
        "core_passes": core_passes,
        "coda_passes": coda_passes,
        "total_block_passes": total_block_passes,
        "n_head_passes": n_head_passes,
        "block_matmul_flops_per_token": block_matmul,
        "lm_head_flops_per_token": lm_head_matmul,
        "extra_strategy_matmul_flops_per_token": extra_matmul,
        "matmul_flops_per_token": matmul_per_token,
        "elementwise_flops_per_token": elem_per_token,
        "total_flops_per_token": total_per_token,
        "matmul_flops_per_forward": matmul_per_token * tokens,
        "total_flops_per_forward": total_per_token * tokens,
        "est_train_flops_per_token": 3 * matmul_per_token,
    }


def measure_xla_flops(
    model: Any,
    seq_len: int = 256,
    batch_size: int = 1,
    n_loops: Optional[int] = None,
    temperature: float = 0.0,
    use_cpu_hlo: bool = True,
) -> Dict[str, Any]:
    """Compile model forward pass via XLA and extract exact HLO cost_analysis() FLOPs.

    Note: On CUDA GPUs, XLA rewrites `dot` ops into cuBLAS custom calls whose FLOPs are
    omitted by GPU `cost_analysis()`. Compiling the identical HLO on the CPU backend
    (`use_cpu_hlo=True`, default) preserves all `dot` instructions so `cost_analysis()`
    reports true end-to-end matmul + elementwise FLOPs (matching analytical within <1%).
    """
    import jax
    import jax.numpy as jnp
    from flax import nnx

    graphdef, state = nnx.split(model)
    dummy_ids = jnp.zeros((batch_size, seq_len), dtype=jnp.int32)
    temp_arr = jnp.asarray(temperature, dtype=jnp.float32)
    noise_key = jax.random.key(0) if getattr(model, "use_noise", False) else None

    if use_cpu_hlo:
        cpu_dev = jax.devices("cpu")[0]
        state = jax.device_put(state, cpu_dev)
        dummy_ids = jax.device_put(dummy_ids, cpu_dev)
        temp_arr = jax.device_put(temp_arr, cpu_dev)
        if noise_key is not None:
            noise_key = jax.device_put(noise_key, cpu_dev)

    @jax.jit
    def _fwd(st, x):
        m = nnx.merge(graphdef, st)
        logits, _ = m(
            x,
            n_loops=n_loops,
            temperature=temp_arr,
            noise_key=noise_key,
            return_aux=True,
            return_all_steps=False,
        )
        return logits

    compiled = _fwd.lower(state, dummy_ids).compile()
    raw_cost = compiled.cost_analysis()
    if isinstance(raw_cost, list):
        cost = raw_cost[0] if raw_cost else {}
    else:
        cost = raw_cost or {}

    xla_flops_fwd = float(cost.get("flops", 0.0))
    tokens = float(batch_size * seq_len)
    return {
        "xla_flops_per_forward": xla_flops_fwd,
        "xla_flops_per_token": xla_flops_fwd / tokens,
        "xla_transcendentals": float(cost.get("transcendentals", 0.0)),
        "xla_bytes_accessed": float(cost.get("bytes accessed", 0.0)),
        "backend": "cpu_hlo" if use_cpu_hlo else "default",
        "raw_cost_analysis": dict(cost),
    }


def compare_stage1_configs(seq_len: int = 256) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Compare params & FLOPs/token for all 7 Phase 1A configs and verify Exp 0b vs Exp 1 parity."""
    cfgs = get_phase1a_configs()
    rows: List[Dict[str, Any]] = []
    for name, cfg in cfgs.items():
        p = analytical_params(cfg)
        f = analytical_flops(cfg, seq_len=seq_len, n_loops=cfg.n_loops_train)
        rows.append({
            "name": name,
            "arch": cfg.arch,
            "total_params": p["total"],
            "non_emb_params": p["non_embedding"],
            "block_passes": f["total_block_passes"],
            "matmul_mflops_tok": f["matmul_flops_per_token"] / 1e6,
            "total_mflops_tok": f["total_flops_per_token"] / 1e6,
        })

    by_name = {r["name"]: r for r in rows}
    exp1_mf = by_name["exp1_base_looplm"]["matmul_mflops_tok"]
    exp0b_mf = by_name["exp0b_dense_match"]["matmul_mflops_tok"]
    exp1_tf = by_name["exp1_base_looplm"]["total_mflops_tok"]
    exp0b_tf = by_name["exp0b_dense_match"]["total_mflops_tok"]

    parity = {
        "seq_len": float(seq_len),
        "exp1_matmul_mflops_tok": exp1_mf,
        "exp0b_matmul_mflops_tok": exp0b_mf,
        "matmul_diff_pct": 100.0 * (exp0b_mf - exp1_mf) / exp1_mf,
        "exp1_total_mflops_tok": exp1_tf,
        "exp0b_total_mflops_tok": exp0b_tf,
        "total_diff_pct": 100.0 * (exp0b_tf - exp1_tf) / exp1_tf,
        "param_ratio_0b_over_1": by_name["exp0b_dense_match"]["total_params"] / by_name["exp1_base_looplm"]["total_params"],
    }
    return rows, parity


def format_stage1_table(seq_len: int = 256) -> str:
    rows, parity = compare_stage1_configs(seq_len=seq_len)
    lines = [
        f"Stage 1 Analytical Params & FLOPs Comparison (seq_len={seq_len})",
        "-" * 96,
        f"{'Config':<20} {'Arch':<7} {'Params(M)':>10} {'NonEmb(M)':>10} {'Passes':>7} {'MatMul MF/t':>12} {'Total MF/t':>12}",
        "-" * 96,
    ]
    for r in rows:
        lines.append(
            f"{r['name']:<20} {r['arch']:<7} {r['total_params']/1e6:>10.3f} "
            f"{r['non_emb_params']/1e6:>10.3f} {r['block_passes']:>7d} "
            f"{r['matmul_mflops_tok']:>12.2f} {r['total_mflops_tok']:>12.2f}"
        )
    lines.append("-" * 96)
    lines.append(
        f"Parity exp0b vs exp1 (L=4, S={seq_len}): "
        f"matmul={parity['matmul_diff_pct']:+.2f}%, "
        f"total={parity['total_diff_pct']:+.2f}%, "
        f"param_ratio={parity['param_ratio_0b_over_1']:.2f}x"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_stage1_table(seq_len=256))
    print()
    print(format_stage1_table(seq_len=512))
