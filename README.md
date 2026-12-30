# Looped Reasoning Model — Stage 1 Clean Ablation (`exp_30m_clean`)

**Languages:** [English](README.md) · [Русский](README.ru.md) · [简体中文](README.zh.md)  
**Full Scientific Reports:** [Report (RU)](REPORT.md) · [Report (EN)](REPORT.en.md) · [Report (ZH)](REPORT.zh.md)

Clean, from-scratch JAX / Flax NNX ablation study testing **which looped reasoning mechanisms actually work** at ~30M parameters before scaling up (`200M → 1B → 4B`). Every model is trained from scratch with zero pretrained weights and evaluated by a **frozen, SHA-256-verified** benchmark (`eval.py`, `chmod 444`).

> **Stage 1 Verdict: `NO-GO` as-is (needs longer training / grokking control before 200M)** — `Exp Final` (`exp1 + use_input_inj`, 31.62M) achieves **parity with the 2.32× larger compute-matched Dense baseline** (`31.04 ± 3.21%` vs `31.88 ± 1.88%`, `Δ = -0.83 pp`) and shows monotonic depth gain `L0 → L2 → L4` in FP16 (`27.08 → 30.83 → 31.04%`), **but does not beat `Exp 0a` (31.47M Dense) by +5.0 pp** across 3 seeds (`32.71 ± 7.56%`, where seed `2026` grokked `needle` to `60% ID / 50% OOD`). On a separate isolated post-training run (**SFT + 54 s of Outcome-only RLVR/GRPO**), `exp_final_s2026` jumped to **41.25% FP16 ID / 42.50% Q4 W4A16 ID**, **100% `<unsolvable>` recall**, and **100% prompt-injection resistance**.

---

## Key Results

### Phase 1A — Single-Strategy Screening (`seed=42`, `L=4` or `1`, `float16`, `N_STEPS=800`)

| Model | Params | XLA FLOPs/tok | OOD (FP16) | OOD (Q4 W4A16) | Depth `L0 → L2 → L4 → L8` (OOD) | `<unsolvable>` | Inj. Resist | Gate |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| `exp0a_dense_30m` | 31.47M | 70.03M | 26.88% | 29.38% | — | 96.2% | 100.0% | control |
| `exp0b_dense_match` | 73.16M | 158.42M | 30.00% | 30.00% | — | 100.0% | 100.0% | control |
| `exp1_base_looplm` | 31.47M | 155.76M | 30.62% | 30.62% | `11.9 → 26.3 → 30.6 → 21.9%` | 94.2% | 100.0% | baseline |
| **`exp2_input_inj`** | 31.62M | 156.08M | **33.12%** | **31.88%** | `29.4 → 31.9 → 33.1 → 4.4%` | 86.5% | 100.0% | **PASS (+2.50 pp)** |
| `exp3_two_loop` | 31.47M | 184.33M | 30.00% | 30.62% | `1.3 → 28.1 → 30.0 → 17.5%` | 88.5% | 100.0% | DROP (-0.62 pp) |
| `exp4_halting` | 31.47M | 236.82M | 30.00% | 31.87% | `11.2 → 30.0 → 30.0 → 0.0%` | 96.2% | 100.0% | DROP (-0.62 pp) |
| `exp5_noise` (`T=0` / `T=1`) | 31.54M | 156.40M | 28.12% / 28.12% | 28.75% / 28.75% | `0.6 → 28.8 → 28.1 → 13.8%` | 92.3% | 32.6% | DROP (-2.50 pp) |

### Phase 1B — 3-Seed Confirmation (`seeds = 42, 137, 2026`, `mean ± std`)

| Model | Params | ID (FP16) | OOD (FP16) | OOD (Q4 W4A16) | `<unsolvable>` | Inj. Resist |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0a_dense_30m` | 31.47M | 36.25 ± 10.83% | 32.71 ± 7.56% | 33.75 ± 5.56% | 96.79 ± 2.94% | 100.00 ± 0.00% |
| `exp0b_dense_match` | 73.16M | 30.62 ± 2.17% | 31.88 ± 1.88% | 31.67 ± 1.91% | 98.08 ± 3.33% | 100.00 ± 0.00% |
| `exp_final` (`L=4`) | 31.62M | 32.50 ± 4.72% | 31.04 ± 3.21% | 29.79 ± 3.55% | 94.23 ± 5.09% | 81.16 ± 28.87% |

### Isolated Post-Training Experiment (`exp_final_s2026`, `L=4`, separate CSV)

| Stage | FP16 ID | FP16 OOD | Q4 W4A16 ID | Q4 W4A16 OOD | `needle` OOD | `<unsolvable>` | Inj. Resist |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pretrain-only | 37.50% | 33.75% | 37.50% | 33.75% | 25.0% | 100.0% | 97.8% |
| + Short SFT (250 steps) | 35.62% | 32.50% | 36.25% | **35.62%** | 35.0% | **100.0%** | **100.0%** |
| **+ Outcome-only RLVR/GRPO (120 steps)** | **41.25%** | 33.75% (`L=2: 35.00%`) | **42.50%** | 34.38% | **37.5%** | **100.0%** | **100.0%** |

![Phase 1A Strategy Contribution](results/plots/phase1a_strategy_contribution.png)
![Depth Profile FP16 vs Q4](results/plots/depth_profile_bf16_vs_q4.png)
![Accuracy vs FLOPs](results/plots/accuracy_vs_flops.png)

---

## Trained Model Weights (GitHub Release)

Weights (`121 MB` each, FP32 `.npz` compatible with `chat.py` and `eval.py`) are published in **[Release `v1.0-stage1`](https://github.com/ivandrozdov1505-coder/exp_30m_clean/releases/tag/v1.0-stage1)**:
- `exp_final_s2026_model_last.npz` — Pretrained `Exp Final` (`exp1 + use_input_inj`, seed `2026`)
- `exp_final_posttrain_sft.npz` — After 250 steps of answer-focused SFT
- `exp_final_posttrain_rlvr.npz` — After SFT + 120 steps of Outcome-only RLVR/GRPO (**best overall checkpoint**)
- Exact JSON configs (`exp_final.json`, `exp_final_sft.json`, `exp_final_rlvr.json`)

```bash
# Verify frozen evaluator integrity
sha256sum -c eval_checksum.sha256

# Try the model interactively (structured tasks: arith, logic, vfile, needle, <unsolvable>)
python chat.py --config_json exp_final_rlvr.json --ckpt model_rlvr.npz --n_loops 4
python chat.py --config_json exp_final_rlvr.json --ckpt model_rlvr.npz --n_loops 4 --q4
```

*Note:* This 31.6M prototype is trained for 800 steps (`6.55M` tokens) on synthetic EN+RU+Code procedural tasks, not open-domain chat. See [REPORT.en.md](REPORT.en.md) for full methodology, caveats, and next steps.
