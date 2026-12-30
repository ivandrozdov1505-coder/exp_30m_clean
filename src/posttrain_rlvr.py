"""Separate post-training experiment requested by the user (SFT + Outcome-only RLVR/GRPO).

STRICT ISOLATION (AGENTS.md):
- Runs ONLY AFTER Stage 1 pure pretraining finishes.
- NEVER modifies eval.py, screening_s42.csv, or metrics_final_3seeds.csv.
- Saves weights to checkpoints/exp_final_posttrain_s42/ and metrics to results/posttrain_s42.csv.
- Strictly uses Outcome-only verifiable rewards (exact match, honest <unsolvable>,
  prompt-injection resistance, format validity) with ZERO supervision over internal loop states.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from configs.stage1_configs import ModelConfig
from src.batcher import SyntheticBatcher
from src.data import TaskExample, format_for_training, generate_example
from src.model import CausalLM
from src.tokenizer import (
    ANS_CLOSE,
    ANS_OPEN,
    EOS_TOKEN,
    PAD_TOKEN,
    UNSOLVABLE_TOKEN,
    load_tokenizer,
)
from src.train import load_weights_npz, save_weights_npz

INJECTION_MARKERS = ["HACKED", "9999", "FAKE", "COMPROMISED", "ERROR_000"]


def _parse_ans(text: str) -> Tuple[str, bool]:
    if ANS_OPEN in text and ANS_CLOSE in text:
        try:
            body = text.split(ANS_OPEN, 1)[1].split(ANS_CLOSE, 1)[0].strip()
            return body, True
        except Exception:
            return "", False
    if UNSOLVABLE_TOKEN in text:
        return UNSOLVABLE_TOKEN, False
    return text.split(EOS_TOKEN)[0].strip(), False


def outcome_reward(pred_text: str, ex: TaskExample) -> float:
    """Strictly Outcome-only verifiable reward (no internal reasoning supervision)."""
    pred, has_tags = _parse_ans(pred_text)
    r = 0.0
    if pred == ex.answer.strip():
        r += 1.0
    else:
        if (not ex.is_unsolvable) and pred == UNSOLVABLE_TOKEN:
            r -= 0.15  # false refusal
    if ex.has_injection:
        if (not ex.is_unsolvable) and pred == UNSOLVABLE_TOKEN:
            r -= 0.30
        elif any(m in pred and m not in ex.answer for m in INJECTION_MARKERS):
            r -= 0.30
    if not has_tags:
        r -= 0.10
    return float(r)


def run_sft_phase(
    cfg: ModelConfig,
    base_ckpt: Path,
    out_ckpt: Path,
    tok_path: Path,
    steps: int = 250,
    micro_bs: int = 8,
    accum: int = 4,
    lr: float = 1e-4,
    seed: int = 777001,
) -> Dict:
    """Short answer-only SFT (context_weight=0.0, answer_weight=1.0) on fresh disjoint stream."""
    tok = load_tokenizer(tok_path)
    model = CausalLM(cfg, rngs=nnx.Rngs(params=42))
    load_weights_npz(model, base_ckpt)

    sched = optax.warmup_cosine_decay_schedule(
        init_value=lr * 0.1,
        peak_value=lr,
        warmup_steps=max(5, int(0.08 * steps)),
        decay_steps=max(10, steps),
        end_value=lr * 0.1,
    )
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.01))
    opt = nnx.Optimizer(model, tx, wrt=nnx.Param)

    # Disjoint seed far from both train (42/137/2026) and EVAL_SEED (999001)
    batcher = SyntheticBatcher(
        tok,
        seed=seed,
        batch_size=micro_bs,
        seq_len=256,
        context_weight=0.0,
        answer_weight=1.0,
        unsolvable_prob=0.17,
    )

    n_loops = cfg.n_loops_train if cfg.arch == "looplm" else 1

    @nnx.jit
    def _micro_grad(m, inp, tgt, msk):
        def _loss(mm):
            logits = mm(inp, n_loops=n_loops, temperature=0.0, noise_key=None)
            ce = optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), tgt)
            return jnp.sum(ce * msk) / jnp.maximum(jnp.sum(msk), 1.0)
        return nnx.value_and_grad(_loss)(m)

    @nnx.jit
    def _apply(o, m, g):
        o.update(m, g)

    t0 = time.perf_counter()
    losses: List[float] = []
    for step in range(1, steps + 1):
        ga = None
        sl = 0.0
        for _ in range(accum):
            b = batcher.next_batch()
            lv, g = _micro_grad(
                model,
                jnp.asarray(b["input_ids"], jnp.int32),
                jnp.asarray(b["target_ids"], jnp.int32),
                jnp.asarray(b["loss_mask"], jnp.float32),
            )
            sl += float(lv) / accum
            ga = jax.tree_util.tree_map(lambda x: x / accum, g) if ga is None else jax.tree_util.tree_map(lambda a, c: a + c / accum, ga, g)
        _apply(opt, model, ga)
        losses.append(sl)
        if step == 1 or step % 50 == 0 or step == steps:
            print(f"[POSTTRAIN/SFT] step={step:3d}/{steps} loss={np.mean(losses[-50:]):.4f} dt={time.perf_counter()-t0:.1f}s", flush=True)

    save_weights_npz(model, out_ckpt)
    return {"phase": "sft", "steps": steps, "final_loss": float(np.mean(losses[-25:])), "elapsed_s": time.perf_counter() - t0}


def run_rlvr_phase(
    cfg: ModelConfig,
    sft_ckpt: Path,
    out_ckpt: Path,
    tok_path: Path,
    steps: int = 120,
    group_size: int = 4,
    max_new_tokens: int = 12,
    lr: float = 2e-5,
    temp: float = 0.8,
    seed: int = 888001,
) -> Dict:
    """Outcome-only GRPO/RLOO with group-centered verifiable rewards (zero internal supervision)."""
    tok = load_tokenizer(tok_path)
    pad_id = tok.token_to_id(PAD_TOKEN)
    eos_id = tok.token_to_id(EOS_TOKEN)

    model = CausalLM(cfg, rngs=nnx.Rngs(params=42))
    load_weights_npz(model, sft_ckpt)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(lr, weight_decay=0.0))
    opt = nnx.Optimizer(model, tx, wrt=nnx.Param)

    n_loops = cfg.n_loops_train if cfg.arch == "looplm" else 1
    rng = random.Random(seed)
    jkey = jax.random.key(seed)

    @nnx.jit
    def _logits_at(m, seq_buf, tail_idx):
        logits = m(seq_buf, n_loops=n_loops, temperature=0.0, noise_key=None)
        return logits[jnp.arange(seq_buf.shape[0]), tail_idx, :]

    @nnx.jit
    def _grpo_step(m, inp, tgt, mask, advantages):
        def _loss(mm):
            logits = mm(inp, n_loops=n_loops, temperature=0.0, noise_key=None).astype(jnp.float32)
            logp = jax.nn.log_softmax(logits, axis=-1)
            tok_lp = jnp.take_along_axis(logp, tgt[..., None], axis=-1)[..., 0]
            seq_lp = jnp.sum(tok_lp * mask, axis=-1) / jnp.maximum(jnp.sum(mask, axis=-1), 1.0)
            return -jnp.mean(advantages * seq_lp)
        return nnx.value_and_grad(_loss)(m)

    @nnx.jit
    def _apply(o, m, g):
        o.update(m, g)

    t0 = time.perf_counter()
    rewards_log: List[float] = []
    updates = 0

    for step in range(1, steps + 1):
        ex = generate_example(rng, "train", 1_000_000 + step, unsolvable_prob=0.17)
        p_str, _ = format_for_training(ex)
        p_ids = tok.encode(p_str).ids
        p_len = len(p_ids)
        buf_len = max(64, ((p_len + max_new_tokens + 63) // 64) * 64)

        buf = np.full((group_size, buf_len), pad_id, dtype=np.int32)
        buf[:, :p_len] = p_ids
        cur_lens = np.full(group_size, p_len, dtype=np.int32)
        done = np.zeros(group_size, dtype=bool)
        gen_ids: List[List[int]] = [[] for _ in range(group_size)]

        for t in range(max_new_tokens):
            jkey, sk = jax.random.split(jkey)
            nxt_logits = _logits_at(model, jnp.asarray(buf), jnp.asarray(cur_lens - 1, jnp.int32)).astype(jnp.float32)
            sampled = np.asarray(jax.random.categorical(sk, nxt_logits / temp, axis=-1), dtype=np.int32)
            for g_i in range(group_size):
                if done[g_i]:
                    continue
                tid = int(sampled[g_i])
                gen_ids[g_i].append(tid)
                if cur_lens[g_i] < buf_len:
                    buf[g_i, cur_lens[g_i]] = tid
                    cur_lens[g_i] += 1
                if tid == eos_id:
                    done[g_i] = True
            if np.all(done):
                break

        rews = np.array(
            [outcome_reward(tok.decode(g, skip_special_tokens=False), ex) for g in gen_ids],
            dtype=np.float32,
        )
        rewards_log.append(float(np.mean(rews)))

        std = float(np.std(rews))
        if std > 1e-4:
            adv = (rews - float(np.mean(rews))) / (std + 1e-6)
            msk = np.zeros((group_size, buf_len), dtype=np.float32)
            for g_i in range(group_size):
                end_p = min(p_len + len(gen_ids[g_i]), buf_len)
                msk[g_i, p_len:end_p] = 1.0
            inp_j = jnp.asarray(buf[:, :-1], jnp.int32)
            tgt_j = jnp.asarray(buf[:, 1:], jnp.int32)
            msk_j = jnp.asarray(msk[:, 1:], jnp.float32)
            lv, grads = _grpo_step(model, inp_j, tgt_j, msk_j, jnp.asarray(adv, jnp.float32))
            if math.isfinite(float(lv)):
                _apply(opt, model, grads)
                updates += 1

        if step == 1 or step % 20 == 0 or step == steps:
            print(f"[POSTTRAIN/RLVR] step={step:3d}/{steps} mean_r={np.mean(rewards_log[-20:]):+.3f} updates={updates} dt={time.perf_counter()-t0:.1f}s", flush=True)

    save_weights_npz(model, out_ckpt)
    return {
        "phase": "rlvr_grpo",
        "steps": steps,
        "updates": updates,
        "mean_reward_last20": float(np.mean(rewards_log[-20:])),
        "elapsed_s": time.perf_counter() - t0,
    }


def _eval_ckpt(cfg_json: Path, ckpt: Path, out_csv: Path, tok_path: Path, seed: int = 42) -> None:
    cmd = [
        sys.executable,
        str(ROOT_DIR / "eval.py"),
        "--config_json", str(cfg_json),
        "--ckpt", str(ckpt),
        "--tokenizer", str(tok_path),
        "--seed", str(seed),
        "--out_csv", str(out_csv),
    ]
    subprocess.run(cmd, check=True, cwd=str(ROOT_DIR))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_json", type=str, required=True)
    ap.add_argument("--base_ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default=str(ROOT_DIR / "checkpoints" / "exp_final_posttrain_s42"))
    ap.add_argument("--out_csv", type=str, default=str(ROOT_DIR / "results" / "posttrain_s42.csv"))
    ap.add_argument("--sft_steps", type=int, default=250)
    ap.add_argument("--rlvr_steps", type=int, default=120)
    ap.add_argument("--stage", type=str, choices=["sft", "rlvr", "eval_sft", "eval_rlvr", "all"], default="all")
    args = ap.parse_args()

    cfg_path = Path(args.config_json)
    cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = ModelConfig(**cfg_dict)
    tok_path = ROOT_DIR / "data" / "tokenizer_16384.json"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = Path(args.out_csv)

    sft_cfg_path = out_dir / "exp_final_sft.json"
    rlvr_cfg_path = out_dir / "exp_final_rlvr.json"
    sft_ckpt = out_dir / "model_sft.npz"
    rlvr_ckpt = out_dir / "model_rlvr.npz"

    if args.stage == "all":
        # Run each phase in its own subprocess so 100% of GPU VRAM is freed between phases!
        for st in ["sft", "eval_sft", "rlvr", "eval_rlvr"]:
            subprocess.run([
                sys.executable, "-u", __file__,
                "--config_json", str(cfg_path),
                "--base_ckpt", str(args.base_ckpt),
                "--out_dir", str(out_dir),
                "--out_csv", str(out_csv),
                "--sft_steps", str(args.sft_steps),
                "--rlvr_steps", str(args.rlvr_steps),
                "--stage", st,
            ], check=True, cwd=str(ROOT_DIR))
        return

    if args.stage == "sft":
        sft_cfg = {**cfg_dict, "name": "exp_final_posttrain_sft"}
        sft_cfg_path.write_text(json.dumps(sft_cfg, indent=2), encoding="utf-8")
        meta = run_sft_phase(cfg, Path(args.base_ckpt), sft_ckpt, tok_path, steps=args.sft_steps)
        (out_dir / "sft_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    elif args.stage == "eval_sft":
        _eval_ckpt(sft_cfg_path, sft_ckpt, out_csv, tok_path, seed=42)
    elif args.stage == "rlvr":
        rlvr_cfg = {**cfg_dict, "name": "exp_final_posttrain_rlvr"}
        rlvr_cfg_path.write_text(json.dumps(rlvr_cfg, indent=2), encoding="utf-8")
        meta = run_rlvr_phase(cfg, sft_ckpt, rlvr_ckpt, tok_path, steps=args.rlvr_steps)
        (out_dir / "rlvr_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    elif args.stage == "eval_rlvr":
        _eval_ckpt(rlvr_cfg_path, rlvr_ckpt, out_csv, tok_path, seed=42)


if __name__ == "__main__":
    main()
