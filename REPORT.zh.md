# 第一阶段实验报告 (`exp_30m_clean`): ~30M LoopLM 单策略筛选与 3 种子验证

**语言:** [Русский](REPORT.md) · [English](REPORT.en.md) · [简体中文](REPORT.zh.md)  
**导航:** [README (EN)](README.md) · [README (RU)](README.ru.md) · [README (ZH)](README.zh.md) · [LOG.md](LOG.md)

---

## 1. 实验环境与防作弊校验

- **硬件:** `NVIDIA GeForce RTX 2060`（6144 MiB 显存，Turing `sm_75`，原生 **FP16** Tensor Cores；CSV 中 `precision=bf16` 表示未量化分支，实际计算精度见 `compute_dtype=float16`）。*说明：* 免费 Colab `TPU v5e-1` 返回 `HTTP 503 CreateAssignment`，私有仓库无法在不泄露凭据的情况下直接在 Colab 克隆，且随后 Colab 配额耗尽。
- **软件栈:** `jax 0.11.1`、`flax 0.12.12` (NNX)、`optax 0.2.9`、`tokenizers 0.23.3`。
- **训练配置:** 从零训练，`N_STEPS = 800`，`eff_bs = 32`（`8×4`），`seq_len=256`，每次运行 **`6,553,600` tokens**，Muon（2D 矩阵）+ AdamW（嵌入/归一化/门控），full BPTT + `jax.remat`，FP32 RMSNorm（`ε=1e-6`）。
- **冻结评测脚本 SHA-256 校验:**
```text
exp_30m_clean/eval.py: ЦЕЛ (OK)
c5163936e256b44ff23662d5f3bd1db7558c4dcde91feae628538e7f2cabd899  exp_30m_clean/eval.py
```

---

## 2. 阶段 1A — 单策略筛选（`results/screening_s42.csv`，`seed=42`）

| 实验 | 参数量 | XLA FLOPs/tok | `L` | ID (FP16) | OOD (FP16) | Δ vs `Exp 1` | OOD (Q4) | Packed MB | `unsolv` | `injR` | 结果 |
| :--- | ---: | ---: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `exp0a_dense_30m` | 31,469,952 | 70.03M | 1 | 30.00% | 26.88% | −3.75 pp | 29.38% | 18.80 | 96.2% | 100.0% | 对照 |
| `exp0b_dense_match` | 73,159,488 | 158.42M | 1 | 29.38% | 30.00% | −0.62 pp | 30.00% | 43.68 | 100.0% | 100.0% | 对照 |
| `exp1_base_looplm` | 31,469,952 | 155.76M | 4 | 28.12% | 30.62% | 基线 | 30.62% | 18.80 | 94.2% | 100.0% | 基线 |
| **`exp2_input_inj`** | 31,618,177 | 156.08M | 4 | **30.63%** | **33.12%** | **+2.50 pp** | **31.88%** | 18.89 | 86.5% | 100.0% | **PASS** |
| `exp3_two_loop` | 31,469,952 | 184.33M | 4 | 28.12% | 30.00% | −0.62 pp | 30.62% | 18.80 | 88.5% | 100.0% | **DROP** |
| `exp4_halting` | 31,470,721 | 236.82M | 4 | 28.75% | 30.00% | −0.62 pp | 31.87% | 18.80 | 96.2% | 100.0% | **DROP** |
| `exp5_noise` (`T=0`/`1`) | 31,544,064 | 156.40M | 4 | 28.75% | 28.12% | −2.50 pp | 28.75% | 18.84 | 92.3% | 32.6% | **DROP** |

仅 **`use_input_inj`** 通过筛选门控进入 `Exp Final`；`use_two_loop`、`use_halting`、`use_noise` 均被淘汰。

---

## 3. 阶段 1B — 3 种子验证与 GO/NO-GO 结论（`results/metrics_final_3seeds.csv`）

| 模型 | 精度 | `L` | ID Mean | OOD Mean | `unsolv` recall | `injR` |
| :--- | :--- | :-: | ---: | ---: | ---: | ---: |
| `exp0a_dense_30m` | FP16 | 1 | 36.25 ± 10.83% | **32.71 ± 7.56%** | 96.79 ± 2.94% | 100.00 ± 0.00% |
| `exp0b_dense_match` | FP16 | 1 | 30.62 ± 2.17% | **31.88 ± 1.88%** | 98.08 ± 3.33% | 100.00 ± 0.00% |
| **`exp_final`** | FP16 | 4 | 32.50 ± 4.72% | **31.04 ± 3.21%** | 94.23 ± 5.09% | 81.16 ± 28.87% |
| **`exp_final`** | Q4 W4A16 | 4 | 33.33 ± 3.66% | **29.79 ± 3.55%** | 94.23 ± 5.09% | 81.16 ± 28.87% |

| 准入标准 | 阈值 | 实测 | 状态 |
| :--- | :--- | :--- | :--- |
| `Exp Final` vs `Exp 0a` (OOD) | **≥ +5.0 pp** | **−1.67 pp** | **FAIL ❌** |
| `Exp Final` vs `Exp 0b` (OOD) | **±1.5 pp 内**（参数减少 2.32×） | **−0.83 pp** | **PASS ✅** |
| `L0 → L2 → L4` 单调性 (FP16 / Q4) | 递增 | FP16 `27.08→30.83→31.04%` / Q4 `26.88→29.79→29.79%` | **PASS / PARTIAL** |
| `<unsolvable>` 召回率 | **≥ 70%** | **94.23 ± 5.09%** | **PASS ✅** |
| 提示注入防御率 | **≥ 85%** | **81.16 ± 28.87%** | **FAIL ❌** |

**最终结论：`NO-GO`**。`exp0a` 的高方差来自种子 `2026` 在 `needle` 上出现顿悟（`60.0% ID / 50.0% OOD`），而 `arith` 在 `6.55M` tokens 下仍停留在 `10–20%`。建议在扩展至 200M 前先增加训练步数并在训练中随机化循环深度 `L`。

---

## 4. 独立后训练实验（`results/posttrain_s2026.csv`）

在 `exp_final_s2026` 上单独执行 `250` 步 SFT + `120` 步 **Outcome-only RLVR/GRPO**（`G=4`，`40` 次有效更新，`54.2 s`，**不监督内部循环状态**）：

| 阶段 (`L=4`) | FP16 ID | FP16 OOD | Q4 ID | Q4 OOD | `needle` ID / OOD | `unsolv` | `injR` |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| 仅预训练 | 37.50% | 33.75% | 37.50% | 33.75% | `22.5% / 25.0%` | 100.0% | 97.8% |
| + SFT（250 步） | 35.62% | 32.50% | 36.25% | **35.62%** | `32.5% / 35.0%` | **100.0%** | **100.0%** |
| **+ Outcome-only RLVR（120 步）** | **41.25%** | 33.75% | **42.50%** | 34.38% | **`35.0% / 37.5%`** | **100.0%** | **100.0%** |

训练权重（各 `121 MB`）已上传至 **[GitHub Release `v1.0-stage1`](https://github.com/ivandrozdov1505-coder/exp_30m_clean/releases/tag/v1.0-stage1)**。
