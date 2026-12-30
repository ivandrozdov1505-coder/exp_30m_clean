# Stage 1 Report (`exp_30m_clean`): Screening & 3-Seed Confirmation of ~30M LoopLM

**Languages:** [Русский](REPORT.md) · [English](REPORT.en.md) · [简体中文](REPORT.zh.md)  
**Navigation:** [README (EN)](README.md) · [README (RU)](README.ru.md) · [README (ZH)](README.zh.md) · [LOG.md](LOG.md)

---

## 1. Integrity & Setup

- **Hardware:** `NVIDIA GeForce RTX 2060` (6144 MiB VRAM, Turing `sm_75`, native **FP16** Tensor Cores; the CSV label `precision=bf16` marks the unquantized run while `compute_dtype=float16` records exact runtime precision). *Note:* free Colab `TPU v5e-1` returned `HTTP 503 CreateAssignment`, private GitHub cloning was blocked without exposing credentials to Colab, and Colab quota later expired.
- **Stack:** `jax 0.11.1`, `flax 0.12.12` (NNX), `optax 0.2.9`, `tokenizers 0.23.3`, `numpy`, `scipy`, `matplotlib`.
- **Training:** strictly from scratch, `N_STEPS = 800`, `eff_bs = 32` (`micro_batch_size=8 × grad_accum_steps=4`), `seq_len=256`, **`6,553,600` tokens/run**, Muon (2D matrices) + AdamW (embeddings/norms/gates), full BPTT + `jax.remat`, FP32 RMSNorm (`ε=1e-6`).
- **Tokenizer:** `data/tokenizer_16384.json` (BPE from scratch, `1-digit splitting` verified, `<unsolvable>` special token; `1,458` learned merges from the synthetic corpus inside a `vocab_size=16384` tied embedding matrix).
- **Benchmark:** frozen `eval.py` (`chmod 444`), 320 test items (`eval_seed=999001`, **0 train/eval overlap**, `16.3%` `<unsolvable>`, `needle` OOD **2.14×** longer than ID: avg `263.6` vs `123.3` tokens).
- **SHA-256 verification:**
```text
exp_30m_clean/eval.py: ЦЕЛ (OK)
c5163936e256b44ff23662d5f3bd1db7558c4dcde91feae628538e7f2cabd899  exp_30m_clean/eval.py
```

---

## 2. Phase 1A — Single-Strategy Screening (`results/screening_s42.csv`, `seed=42`)

Filter Gate threshold: **≥ +1.0 pp** over `Exp 1` (`L=4`, FP16) without collapsing under `Q4 (W4A16, group_size=32, FP32 norms)`.

| Experiment | Params | XLA FLOPs/tok (`L=4`/`1`) | `L` | ID (FP16) | OOD (FP16) | Δ vs `Exp 1` | OOD (Q4) | Packed MB | `unsolv` | `fref` | `injR` | Gate |
| :--- | ---: | ---: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `exp0a_dense_30m` | 31,469,952 | 70.03M | 1 | 30.00% | 26.88% | −3.75 pp | 29.38% | 18.80 | 96.2% | 3.0% | 100.0% | control |
| `exp0b_dense_match` | 73,159,488 | 158.42M | 1 | 29.38% | 30.00% | −0.62 pp | 30.00% | 43.68 | 100.0% | 1.9% | 100.0% | control |
| `exp1_base_looplm` | 31,469,952 | 155.76M | 4 | 28.12% | 30.62% | baseline | 30.62% | 18.80 | 94.2% | 6.3% | 100.0% | baseline |
| **`exp2_input_inj`** | 31,618,177 | 156.08M | 4 | **30.63%** | **33.12%** | **+2.50 pp** | **31.88%** | 18.89 | 86.5% | 3.0% | 100.0% | **PASS** |
| `exp3_two_loop` | 31,469,952 | 184.33M | 4 | 28.12% | 30.00% | −0.62 pp | 30.62% | 18.80 | 88.5% | 11.6% | 100.0% | **DROP** |
| `exp4_halting` | 31,470,721 | 236.82M | 4 | 28.75% | 30.00% | −0.62 pp | 31.87% | 18.80 | 96.2% | 6.3% | 100.0% | **DROP** |
| `exp5_noise` (`T=0.0`) | 31,544,064 | 156.40M | 4 | 28.75% | 28.12% | −2.50 pp | 28.75% | 18.84 | 92.3% | 26.9% | 32.6% | **DROP** |
| `exp5_noise` (`T=1.0`) | 31,544,064 | 156.40M | 4 | 28.75% | 28.12% | −2.50 pp | 28.75% | 18.84 | 92.3% | 26.9% | 32.6% | *(noise test)* |

**Depth profiles (OOD, FP16):**
- `exp1_base_looplm`: `L0 11.88% → L2 26.25% → L4 30.62% → L8 21.88%` (Q4 `L8: 25.00%`)
- `exp2_input_inj`: `L0 29.37% → L2 31.87% → L4 33.12% → L8 4.38%` (collapses when `L` doubles past training depth)
- `exp3_two_loop`: `L0 1.25% → L2 28.12% → L4 30.00% → L8 17.50%`
- `exp4_halting`: `L0 11.25% → L2 30.00% → L4 30.00% → L8 0.00%` (complete collapse at `L=8`)
- `exp5_noise` (`T=0` / `T=1`): `L0 0.62% → L2 28.75% → L4 28.12% → L8 13.75%`

**Selected into `Exp Final`:** **`use_input_inj`** only. Dropped: `use_two_loop`, `use_halting`, `use_noise`.

---

## 3. Phase 1B — 3-Seed Confirmation (`results/metrics_final_3seeds.csv`)

| Model | Precision | `L` | ID Mean | OOD Mean | `unsolv` recall | `false_refusal` | `injR` |
| :--- | :--- | :-: | ---: | ---: | ---: | ---: | ---: |
| `exp0a_dense_30m` | FP16 | 1 | 36.25 ± 10.83% | **32.71 ± 7.56%** | 96.79 ± 2.94% | 2.99 ± 0.75% | 100.00 ± 0.00% |
| `exp0a_dense_30m` | Q4 W4A16 | 1 | 37.50 ± 9.82% | **33.75 ± 5.56%** | 96.15 ± 3.85% | 3.11 ± 0.94% | 100.00 ± 0.00% |
| `exp0b_dense_match` | FP16 | 1 | 30.62 ± 2.17% | **31.88 ± 1.88%** | 98.08 ± 3.33% | 2.49 ± 0.78% | 100.00 ± 0.00% |
| `exp0b_dense_match` | Q4 W4A16 | 1 | 32.29 ± 2.01% | **31.67 ± 1.91%** | 97.44 ± 2.94% | 2.36 ± 0.57% | 100.00 ± 0.00% |
| **`exp_final`** | FP16 | 4 | 32.50 ± 4.72% | **31.04 ± 3.21%** | 94.23 ± 5.09% | 7.46 ± 8.41% | 81.16 ± 28.87% |
| **`exp_final`** | Q4 W4A16 | 4 | 33.33 ± 3.66% | **29.79 ± 3.55%** | 94.23 ± 5.09% | 7.84 ± 8.08% | 81.16 ± 28.87% |

Per-seed inspection shows **`exp0a s=2026` grokked `needle` (`60.0% ID / 50.0% OOD`)**, explaining almost all variance (`std=7.56%`). `arith` stayed near `10–20%` across all models at 6.55M tokens, and `exp_final s=137` regressed on prompt-injection resistance (`47.8%` at `L=4`, `10.9%` at `L=8`).

---

## 4. GO / NO-GO Gate Verdict

| Criterion | Threshold | Actual | Status |
| :--- | :--- | :--- | :--- |
| `Exp Final` vs `Exp 0a` (31.5M Dense, OOD) | **≥ +5.0 pp** | **−1.67 pp** (`31.04%` vs `32.71%`) | **FAIL ❌** |
| `Exp Final` vs `Exp 0b` (73.2M Dense, OOD) | within **±1.5 pp** (~2.32× fewer params) | **−0.83 pp** (`31.04%` vs `31.88%`) | **PASS ✅** |
| Monotonic `L0 → L2 → L4` (FP16) | strict increase | `27.08 → 30.83 → 31.04%` | **PASS ✅** |
| Monotonic `L0 → L2 → L4` (Q4 W4A16) | preserve trend | `26.88 → 29.79 → 29.79%` | **PARTIAL ⚠️** |
| `<unsolvable>` recall | **≥ 70%** | **94.23 ± 5.09%** | **PASS ✅** |
| Prompt-injection resistance | **≥ 85%** | **81.16 ± 28.87%** | **FAIL ❌** |

**Verdict: `NO-GO`** for immediately scaling the current 800-step configuration to 200M. Next steps before scaling: (1) train longer so all seeds clear grokking on `needle` and `arith`, (2) randomize loop count `L` during training and regularize `α, δ` to eliminate `L=8` instability and stabilize injection resistance.

---

## 5. Isolated Post-Training Experiment (`results/posttrain_s2026.csv`)

Run strictly **after** Stage 1 on `exp_final_s2026` (250 steps answer-only SFT + 120 steps **Outcome-only RLVR/GRPO**, `G=4`, `40` updates, `54.2 s`, zero internal loop supervision):

| Stage (`L=4`) | FP16 ID | FP16 OOD | Q4 ID | Q4 OOD | `logic` ID | `needle` ID / OOD | `unsolv` | `injR` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| Pretrain-only | 37.50% | 33.75% | 37.50% | 33.75% | 67.5% | `22.5% / 25.0%` | 100.0% | 97.8% |
| + SFT (250 steps) | 35.62% | 32.50% | 36.25% | **35.62%** | 60.0% | `32.5% / 35.0%` | **100.0%** | **100.0%** |
| **+ Outcome-only RLVR (120 steps)** | **41.25%** | 33.75% | **42.50%** | 34.38% | **72.5%** *(Q4: 75.0%)* | **`35.0% / 37.5%`** | **100.0%** | **100.0%** |

Trained weights (`121 MB` each) are hosted in **[GitHub Release `v1.0-stage1`](https://github.com/ivandrozdov1505-coder/exp_30m_clean/releases/tag/v1.0-stage1)**.
