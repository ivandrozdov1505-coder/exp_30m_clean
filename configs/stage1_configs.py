"""Fixed Stage 1 experiment configs for exp_30m_clean (Phase 1A screening + Phase 1B).

Follows AGENTS.md strictly:
- Phase 1A tests EACH strategy (Exp 2..5) strictly ONE AT A TIME on top of Exp 1 (seed 42).
- No disable_at_eval for noise (Exp 5 evaluates T=0 vs T>0 honestly).
- No pretrained weights, no SFT/RLVR/mHC/LPT/Turing Banter/Always Verify.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass
class ModelConfig:
    name: str
    arch: str = "looplm"  # "dense" | "looplm"
    vocab_size: int = 16384
    d_model: int = 384
    n_heads: int = 6
    n_kv_heads: int = 2
    head_dim: int = 64
    mlp_dim: int = 1024
    # Dense: total layers. LoopLM: n_prelude (I_4) + n_core (R_8) + n_coda (O_4)
    n_layers: int = 16
    n_prelude: int = 4
    n_core: int = 8
    n_coda: int = 4
    n_loops_train: int = 4
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True
    # Pure ablation strategy flags (only ONE enabled in Exp 2..5!)
    use_input_inj: bool = False
    use_two_loop: bool = False
    use_halting: bool = False
    use_noise: bool = False
    # Strategy hyperparameters
    halting_prior_lambda: float = 0.3
    halting_kl_weight: float = 0.05
    noise_sigma_max: float = 0.10
    noise_train_temp: float = 1.0
    res_scale_lambda_init: float = 1.0
    # Compute / stability
    use_remat: bool = True
    dtype: str = "bfloat16"  # Overridden at runtime only if hardware requires it

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class TrainConfig:
    seq_len: int = 256
    micro_batch_size: int = 16
    grad_accum_steps: int = 2
    learning_rate_muon: float = 0.02
    learning_rate_adam: float = 3e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    grad_clip_norm: float = 1.0
    context_loss_weight: float = 0.10
    answer_loss_weight: float = 1.00
    n_steps: int = 2000  # Locked after 200-step benchmark on actual hardware!
    eval_every: int = 500
    ckpt_every: int = 500
    unsolvable_prob: float = 0.18
    seeds_phase1a: List[int] = field(default_factory=lambda: [42])
    seeds_phase1b: List[int] = field(default_factory=lambda: [42, 137, 2026])


def get_phase1a_configs() -> Dict[str, ModelConfig]:
    """Return the exact 7 Phase 1A screening configs."""
    return {
        # 30M Dense Baseline (16L x d=384, ~31.5M params, 1 pass)
        "exp0a_dense_30m": ModelConfig(
            name="exp0a_dense_30m",
            arch="dense",
            d_model=384,
            n_heads=6,
            n_kv_heads=2,
            head_dim=64,
            mlp_dim=1024,
            n_layers=16,
            n_loops_train=1,
        ),
        # ~90M Compute-Matched Dense (exact dims verified/tuned by src/flops.py against Exp 1 L=4)
        "exp0b_dense_match": ModelConfig(
            name="exp0b_dense_match",
            arch="dense",
            d_model=576,
            n_heads=9,
            n_kv_heads=3,
            head_dim=64,
            mlp_dim=1536,
            n_layers=18,
            n_loops_train=1,
        ),
        # 30M Base LoopLM: I_4 -> R_8^L -> O_4, L=4, FP32 norms, full BPTT + remat
        "exp1_base_looplm": ModelConfig(
            name="exp1_base_looplm",
            arch="looplm",
            d_model=384,
            n_heads=6,
            n_kv_heads=2,
            head_dim=64,
            mlp_dim=1024,
            n_prelude=4,
            n_core=8,
            n_coda=4,
            n_loops_train=4,
        ),
        # Exp 2: ONLY Input Injection & Residual Scaling
        "exp2_input_inj": ModelConfig(
            name="exp2_input_inj",
            arch="looplm",
            d_model=384,
            n_heads=6,
            n_kv_heads=2,
            head_dim=64,
            mlp_dim=1024,
            n_prelude=4,
            n_core=8,
            n_coda=4,
            n_loops_train=4,
            use_input_inj=True,
        ),
        # Exp 3: ONLY Two-Loop topology
        "exp3_two_loop": ModelConfig(
            name="exp3_two_loop",
            arch="looplm",
            d_model=384,
            n_heads=6,
            n_kv_heads=2,
            head_dim=64,
            mlp_dim=1024,
            n_prelude=4,
            n_core=8,
            n_coda=4,
            n_loops_train=4,
            use_two_loop=True,
        ),
        # Exp 4: ONLY Adaptive Halting (fixed geometric prior lambda ~= 0.3)
        "exp4_halting": ModelConfig(
            name="exp4_halting",
            arch="looplm",
            d_model=384,
            n_heads=6,
            n_kv_heads=2,
            head_dim=64,
            mlp_dim=1024,
            n_prelude=4,
            n_core=8,
            n_coda=4,
            n_loops_train=4,
            use_halting=True,
            halting_prior_lambda=0.3,
            halting_kl_weight=0.05,
        ),
        # Exp 5: ONLY Switchable Feedback Noise (50/50 sigma=0 / sigma>0, NO disable_at_eval!)
        "exp5_noise": ModelConfig(
            name="exp5_noise",
            arch="looplm",
            d_model=384,
            n_heads=6,
            n_kv_heads=2,
            head_dim=64,
            mlp_dim=1024,
            n_prelude=4,
            n_core=8,
            n_coda=4,
            n_loops_train=4,
            use_noise=True,
            noise_sigma_max=0.10,
            noise_train_temp=1.0,
        ),
    }


def build_final_config(winners: List[str]) -> ModelConfig:
    """Assemble Exp Final = Exp 1 + ONLY strategies that passed the Phase 1A Filter Gate."""
    allowed = {"use_input_inj", "use_two_loop", "use_halting", "use_noise"}
    flags = {k: (k in winners) for k in allowed}
    return ModelConfig(
        name="exp_final",
        arch="looplm",
        d_model=384,
        n_heads=6,
        n_kv_heads=2,
        head_dim=64,
        mlp_dim=1024,
        n_prelude=4,
        n_core=8,
        n_coda=4,
        n_loops_train=4,
        halting_prior_lambda=0.3,
        halting_kl_weight=0.05,
        noise_sigma_max=0.10,
        noise_train_temp=1.0,
        **flags,
    )
