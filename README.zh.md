# Looped Reasoning Model — 第一阶段受控消融实验 (`exp_30m_clean`)

**语言:** [English](README.md) · [Русский](README.ru.md) · [简体中文](README.zh.md)  
**完整实验报告:** [报告 (RU)](REPORT.md) · [Report (EN)](REPORT.en.md) · [报告 (ZH)](REPORT.zh.md)

基于 JAX / Flax NNX 的从零训练受控消融研究：在扩展至 `200M → 1B → 4B` 之前，先在 ~30M 参数规模上验证**哪些循环推理机制（LoopLM）真正有效**。所有模型均从零初始化（无任何预训练权重），并由**冻结且经过 SHA-256 校验**的评测脚本 `eval.py`（`chmod 444`）统一评估。

> **第一阶段结论：当前条件下为 `NO-GO`**（扩展至 200M 前需解决训练步数与顿悟方差问题）。`Exp Final`（`exp1 + use_input_inj`，31.62M）在参数量减少 **2.32×** 的前提下，与等算力稠密基线 `Exp 0b`（73.16M）**基本持平**（`31.04 ± 3.21%` vs `31.88 ± 1.88%`，`Δ = -0.83 pp`），并在 FP16 下保持 `L0 → L2 → L4` 单调提升（`27.08 → 30.83 → 31.04%`）；但在 3 个随机种子下**未能领先 `Exp 0a`（31.47M Dense）+5.0 pp**（`32.71 ± 7.56%`，其中种子 `2026` 在 `needle` 上出现顿悟：`60% ID / 50% OOD`）。在单独隔离的后训练实验（**SFT + 54 秒纯结果奖励 Outcome-only RLVR/GRPO**）中，`exp_final_s2026` 提升至 **41.25% FP16 ID / 42.50% Q4 W4A16 ID**，`<unsolvable>` 召回率与提示注入防御率均达到 **100%**。

---

## 核心结果

### 阶段 1A — 单策略筛选（`seed=42`，`L=4` 或 `1`，`float16`，`N_STEPS=800`）

| 模型 | 参数量 | XLA FLOPs/tok | OOD (FP16) | OOD (Q4 W4A16) | 深度 `L0 → L2 → L4 → L8` (OOD) | `<unsolvable>` | 注入防御 | 筛选结果 |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| `exp0a_dense_30m` | 31.47M | 70.03M | 26.88% | 29.38% | — | 96.2% | 100.0% | 对照 |
| `exp0b_dense_match` | 73.16M | 158.42M | 30.00% | 30.00% | — | 100.0% | 100.0% | 对照 |
| `exp1_base_looplm` | 31.47M | 155.76M | 30.62% | 30.62% | `11.9 → 26.3 → 30.6 → 21.9%` | 94.2% | 100.0% | 基线 |
| **`exp2_input_inj`** | 31.62M | 156.08M | **33.12%** | **31.88%** | `29.4 → 31.9 → 33.1 → 4.4%` | 86.5% | 100.0% | **通过 (+2.50 pp)** |
| `exp3_two_loop` | 31.47M | 184.33M | 30.00% | 30.62% | `1.3 → 28.1 → 30.0 → 17.5%` | 88.5% | 100.0% | 淘汰 (-0.62 pp) |
| `exp4_halting` | 31.47M | 236.82M | 30.00% | 31.87% | `11.2 → 30.0 → 30.0 → 0.0%` | 96.2% | 100.0% | 淘汰 (-0.62 pp) |
| `exp5_noise` (`T=0` / `T=1`) | 31.54M | 156.40M | 28.12% / 28.12% | 28.75% / 28.75% | `0.6 → 28.8 → 28.1 → 13.8%` | 92.3% | 32.6% | 淘汰 (-2.50 pp) |

### 阶段 1B — 3 种子验证（`seeds = 42, 137, 2026`，`mean ± std`）

| 模型 | 参数量 | ID (FP16) | OOD (FP16) | OOD (Q4 W4A16) | `<unsolvable>` | 注入防御 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0a_dense_30m` | 31.47M | 36.25 ± 10.83% | 32.71 ± 7.56% | 33.75 ± 5.56% | 96.79 ± 2.94% | 100.00 ± 0.00% |
| `exp0b_dense_match` | 73.16M | 30.62 ± 2.17% | 31.88 ± 1.88% | 31.67 ± 1.91% | 98.08 ± 3.33% | 100.00 ± 0.00% |
| `exp_final` (`L=4`) | 31.62M | 32.50 ± 4.72% | 31.04 ± 3.21% | 29.79 ± 3.55% | 94.23 ± 5.09% | 81.16 ± 28.87% |

### 独立后训练实验（`exp_final_s2026`，`L=4`，独立 CSV）

| 阶段 | FP16 ID | FP16 OOD | Q4 W4A16 ID | Q4 W4A16 OOD | `needle` OOD | `<unsolvable>` | 注入防御 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 仅预训练 | 37.50% | 33.75% | 37.50% | 33.75% | 25.0% | 100.0% | 97.8% |
| + SFT（250 步） | 35.62% | 32.50% | 36.25% | **35.62%** | 35.0% | **100.0%** | **100.0%** |
| **+ Outcome-only RLVR/GRPO（120 步）** | **41.25%** | 33.75% (`L=2: 35.00%`) | **42.50%** | 34.38% | **37.5%** | **100.0%** | **100.0%** |

![阶段 1A 策略贡献](results/plots/phase1a_strategy_contribution.png)
![深度曲线 FP16 vs Q4](results/plots/depth_profile_bf16_vs_q4.png)
![精度 vs FLOPs](results/plots/accuracy_vs_flops.png)

---

## 训练权重下载（GitHub Release）

模型权重（每个 `121 MB`，`.npz` 格式，可直接用 `chat.py` 与 `eval.py` 加载）已发布至 **[Release `v1.0-stage1`](https://github.com/ivandrozdov1505-coder/exp_30m_clean/releases/tag/v1.0-stage1)**：
- `exp_final_s2026_model_last.npz` — 预训练 `Exp Final`（`exp1 + use_input_inj`，种子 `2026`）
- `exp_final_posttrain_sft.npz` — 250 步答案 SFT 后权重
- `exp_final_posttrain_rlvr.npz` — SFT + 120 步 Outcome-only RLVR/GRPO 后权重（**综合最佳**）
- 对应 JSON 配置（`exp_final.json`、`exp_final_sft.json`、`exp_final_rlvr.json`）

```bash
# 校验冻结评测脚本
sha256sum -c eval_checksum.sha256

# 交互式测试（支持 arith、logic、vfile、needle、<unsolvable> 结构化任务）
python chat.py --config_json exp_final_rlvr.json --ckpt model_rlvr.npz --n_loops 4
python chat.py --config_json exp_final_rlvr.json --ckpt model_rlvr.npz --n_loops 4 --q4
```

完整方法论、逐任务分析与后续建议见 [REPORT.zh.md](REPORT.zh.md)。
