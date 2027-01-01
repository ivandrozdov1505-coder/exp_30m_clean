"""Autonomous Stage 1 orchestrator: Phase 1A screening -> Filter Gate -> Phase 1B (3 seeds) -> plots."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from configs.stage1_configs import ModelConfig, TrainConfig, build_final_config, get_phase1a_configs
from src.plots import generate_all_plots
from src.train import train_one_run

EVAL_PROTOCOL_VERSION = "stage1-v2-strict-injection"

FILTER_MAP = {
    "exp2_input_inj": "use_input_inj",
    "exp3_two_loop": "use_two_loop",
    "exp4_halting": "use_halting",
    "exp5_noise": "use_noise",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _log(msg: str) -> None:
    line = f"- `{_now_iso()}` {msg}\n"
    print(line, end="", flush=True)
    with (ROOT_DIR / "LOG.md").open("a", encoding="utf-8") as f:
        f.write(line)


def _save_cfg(cfg: ModelConfig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    return path


def _run_train_subprocess(
    cfg_path: Path,
    train_json_path: Path,
    seed: int,
    run_dir: Path,
    tokenizer_path: Path,
    n_steps: int,
    log_every: int,
) -> dict:
    """Run training in a fresh subprocess so GPU memory is freed before evaluation."""
    done_path = run_dir / "DONE"
    meta_path = run_dir / "train_meta.json"
    if done_path.exists() and (run_dir / "model_last.npz").exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("step", 0)) >= int(n_steps):
            print(f"[TRAIN] Skipping completed run {cfg_path.stem} seed={seed}", flush=True)
            return meta

    cmd = [
        sys.executable,
        "-u",
        str(ROOT_DIR / "src" / "train.py"),
        "--config_json", str(cfg_path),
        "--train_json", str(train_json_path),
        "--seed", str(seed),
        "--run_dir", str(run_dir),
        "--tokenizer", str(tokenizer_path),
        "--n_steps", str(n_steps),
        "--log_every", str(log_every),
    ]
    subprocess.run(cmd, check=True, cwd=str(ROOT_DIR))
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _run_eval(cfg_path: Path, ckpt_path: Path, seed: int, out_csv: Path, tokenizer_path: Path) -> None:
    cmd = [
        sys.executable,
        str(ROOT_DIR / "eval_v2.py"),
        "--config_json", str(cfg_path),
        "--ckpt", str(ckpt_path),
        "--tokenizer", str(tokenizer_path),
        "--seed", str(seed),
        "--out_csv", str(out_csv),
    ]
    res = subprocess.run(cmd, check=True, cwd=str(ROOT_DIR))
    if res.returncode != 0:
        raise RuntimeError(f"eval_v2.py failed with code {res.returncode}")


def _verify_checksum() -> str:
    checks = [(ROOT_DIR / "eval_checksum.sha256", ROOT_DIR / "eval.py"),
              (ROOT_DIR / "eval_v2_checksum.sha256", ROOT_DIR / "eval_v2.py")]
    results = []
    for chk, source in checks:
        if not chk.exists():
            raise FileNotFoundError(f"Missing {chk}")
        fields = chk.read_text(encoding="utf-8").strip().split()
        if len(fields) < 2:
            raise RuntimeError(f"Malformed checksum file: {chk}")
        expected, recorded_path = fields[0], fields[-1]
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"{source.name} checksum FAILED: expected {expected}, got {actual}")
        results.append(f"{actual}  {recorded_path}: OK")
    return "\n".join(results)


def _eval_marker_current(path: Path, meta: dict) -> bool:
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        payload.get("protocol") == EVAL_PROTOCOL_VERSION
        and int(payload.get("step", -1)) == int(meta.get("step", -2))
    )


def _write_eval_marker(path: Path, meta: dict) -> None:
    path.write_text(
        json.dumps(
            {
                "protocol": EVAL_PROTOCOL_VERSION,
                "step": int(meta.get("step", 0)),
                "eval_seed": 999001,
                "per_type_id": 40,
                "per_type_ood": 40,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _select_winners(screening_csv: Path, min_delta_pp: float = 1.0, max_q4_drop_pp: float = 5.0) -> List[str]:
    """Apply Phase 1A Filter Gate strictly from screening_s42.csv."""
    with screening_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def _get(exp: str, prec: str, nl: int, temp: float = 0.0):
        hits = [
            r for r in rows
            if r["exp"] == exp and r["precision"] == prec and int(r["n_loops"]) == nl and abs(float(r["temperature"]) - temp) < 1e-6
        ]
        return hits[0] if hits else None

    b1_bf = _get("exp1_base_looplm", "bf16", 4, 0.0)
    b1_q4 = _get("exp1_base_looplm", "q4_w4a16", 4, 0.0)
    if b1_bf is None or b1_q4 is None:
        raise RuntimeError("Missing Exp 1 baseline row in screening_s42.csv")

    b1_ood = float(b1_bf["acc_ood_mean"]) * 100.0
    b1_needle = float(b1_bf["acc_ood_needle"]) * 100.0
    b1_q4_ood = float(b1_q4["acc_ood_mean"]) * 100.0
    _log(f"[PHASE1A/GATE/-] [BASE] Exp 1 L=4 BF16 OOD={b1_ood:.2f}% needle={b1_needle:.2f}% | Q4 OOD={b1_q4_ood:.2f}%")

    winners: List[str] = []
    for exp_name, flag in FILTER_MAP.items():
        # For noise (Exp 5), check best of T=0.0 vs T=1.0 honestly (no disable_at_eval!)
        if exp_name == "exp5_noise":
            c_bf0 = _get(exp_name, "bf16", 4, 0.0)
            c_bf1 = _get(exp_name, "bf16", 4, 1.0)
            c_q40 = _get(exp_name, "q4_w4a16", 4, 0.0)
            c_q41 = _get(exp_name, "q4_w4a16", 4, 1.0)
            if not c_bf0 or not c_q40:
                _log(f"[PHASE1A/GATE/{exp_name}] [SKIP] Missing eval rows")
                continue
            cand_bf = max([x for x in [c_bf0, c_bf1] if x is not None], key=lambda r: float(r["acc_ood_mean"]))
            cand_q4 = c_q41 if cand_bf is c_bf1 and c_q41 is not None else c_q40
            chosen_t = float(cand_bf["temperature"])
        else:
            cand_bf = _get(exp_name, "bf16", 4, 0.0)
            cand_q4 = _get(exp_name, "q4_w4a16", 4, 0.0)
            chosen_t = 0.0
            if not cand_bf or not cand_q4:
                _log(f"[PHASE1A/GATE/{exp_name}] [SKIP] Missing eval rows")
                continue

        c_ood = float(cand_bf["acc_ood_mean"]) * 100.0
        c_q4_ood = float(cand_q4["acc_ood_mean"]) * 100.0
        delta_ood = c_ood - b1_ood
        q4_drop = c_ood - c_q4_ood
        q4_vs_base = c_q4_ood - b1_q4_ood

        # Must gain >= +1.0 pp on OOD BF16 AND not collapse in Q4 (drop vs BF16 <= 5pp & not worse than base Q4 by >2pp)
        passed = (delta_ood >= min_delta_pp) and (q4_drop <= max_q4_drop_pp) and (q4_vs_base >= -2.0)
        status = "PASS" if passed else "DROP"
        _log(
            f"[PHASE1A/GATE/{exp_name}] [{status}] "
            f"OOD={c_ood:.2f}% (d={delta_ood:+.2f}pp) Q4={c_q4_ood:.2f}% "
            f"(q4_drop={q4_drop:.2f}pp, vs_b1_q4={q4_vs_base:+.2f}pp) T={chosen_t}"
        )
        if passed:
            winners.append(flag)

    return winners


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_steps", type=int, required=True, help="Locked N_STEPS from 200-step benchmark")
    ap.add_argument("--micro_batch_size", type=int, default=16)
    ap.add_argument("--grad_accum_steps", type=int, default=2)
    ap.add_argument("--dtype", type=str, default="float16", help="Compute dtype (float16 on Turing T4/2060, bfloat16 on L4/A100/TPU)")
    ap.add_argument("--only_phase", type=str, choices=["1a", "1b", "all"], default="all")
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=100)
    args = ap.parse_args()

    tok_path = ROOT_DIR / "data" / "tokenizer_16384.json"
    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    # Keep historical Stage 1 CSVs untouched because the v2 evaluator changes
    # the meaning of injection_resist and adds protocol metadata.
    screening_csv = results_dir / "screening_s42_v2.csv"
    final_csv = results_dir / "metrics_final_3seeds_v2.csv"
    ckpts_dir = ROOT_DIR / "checkpoints"
    cfgs_dir = ROOT_DIR / "configs" / "runtime"
    cfgs_dir.mkdir(parents=True, exist_ok=True)

    # Verify both the historical evaluator and the active v2 evaluator.
    chk_out = _verify_checksum()
    _log(f"[STAGE1/CHECKSUM/-] [OK] {chk_out}")

    tcfg = TrainConfig(
        n_steps=int(args.n_steps),
        micro_batch_size=int(args.micro_batch_size),
        grad_accum_steps=int(args.grad_accum_steps),
        ckpt_every=int(args.ckpt_every),
    )

    p1a_cfgs = get_phase1a_configs()
    for c in p1a_cfgs.values():
        c.dtype = args.dtype

    # Save locked runtime config snapshot
    train_json_path = cfgs_dir / "train_config_locked.json"
    train_json_path.write_text(json.dumps(tcfg.__dict__, indent=2), encoding="utf-8")

    # ---------------- Phase 1A ----------------
    if args.only_phase in ("1a", "all"):
        for name, cfg in p1a_cfgs.items():
            cfg_path = _save_cfg(cfg, cfgs_dir / f"{name}.json")
            run_dir = ckpts_dir / f"{name}_s42"
            eval_done = run_dir / "EVAL_1A_DONE"
            t0 = time.perf_counter()
            meta = _run_train_subprocess(cfg_path, train_json_path, 42, run_dir, tok_path, tcfg.n_steps, args.log_every)
            _log(f"[PHASE1A/{name}/s42] [TRAIN_DONE] loss={meta['final_loss']:.4f} tok={meta['tokens_seen']} dt={meta['elapsed_s']:.1f}s")
            if not _eval_marker_current(eval_done, meta):
                _run_eval(cfg_path, run_dir / "model_last.npz", seed=42, out_csv=screening_csv, tokenizer_path=tok_path)
                _write_eval_marker(eval_done, meta)
                _log(f"[PHASE1A/{name}/s42] [EVAL_DONE] total_wall={time.perf_counter()-t0:.1f}s")

    # ---------------- Filter Gate & Phase 1B ----------------
    if args.only_phase in ("1b", "all"):
        winners = _select_winners(screening_csv, min_delta_pp=1.0)
        final_cfg = build_final_config(winners)
        final_cfg.dtype = args.dtype
        final_cfg_path = _save_cfg(final_cfg, cfgs_dir / "exp_final.json")
        (results_dir / "selected_winners.json").write_text(
            json.dumps({"winners": winners, "final_config": final_cfg.to_dict()}, indent=2),
            encoding="utf-8",
        )
        _log(f"[PHASE1B/FINAL/-] [ASSEMBLED] winners={winners}")

        # Copy Exp 0a / Exp 0b seed=42 rows from screening_s42.csv into metrics_final_3seeds.csv if not already present
        if not final_csv.exists():
            with screening_csv.open("r", encoding="utf-8") as f:
                s_rows = list(csv.DictReader(f))
            keep = [r for r in s_rows if r["exp"] in ("exp0a_dense_30m", "exp0b_dense_match") and int(r["seed"]) == 42]
            if keep:
                with final_csv.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(keep[0].keys()))
                    w.writeheader()
                    w.writerows(keep)

        # Catch up seeds 137, 2026 for controls Exp 0a and Exp 0b
        for name in ("exp0a_dense_30m", "exp0b_dense_match"):
            cfg = p1a_cfgs[name]
            cfg_path = _save_cfg(cfg, cfgs_dir / f"{name}.json")
            for seed in (137, 2026):
                run_dir = ckpts_dir / f"{name}_s{seed}"
                eval_done = run_dir / "EVAL_1B_DONE"
                meta = _run_train_subprocess(cfg_path, train_json_path, seed, run_dir, tok_path, tcfg.n_steps, args.log_every)
                _log(f"[PHASE1B/{name}/s{seed}] [TRAIN_DONE] loss={meta['final_loss']:.4f} dt={meta['elapsed_s']:.1f}s")
                if not _eval_marker_current(eval_done, meta):
                    _run_eval(cfg_path, run_dir / "model_last.npz", seed=seed, out_csv=final_csv, tokenizer_path=tok_path)
                    _write_eval_marker(eval_done, meta)

        # Run Exp Final on all 3 seeds (42, 137, 2026)
        for seed in (42, 137, 2026):
            # If no strategy passed gate (winners == []), seed 42 can still run cleanly or reuse exp1_base_looplm
            run_dir = ckpts_dir / f"exp_final_s{seed}"
            eval_done = run_dir / "EVAL_1B_DONE"
            meta = _run_train_subprocess(final_cfg_path, train_json_path, seed, run_dir, tok_path, tcfg.n_steps, args.log_every)
            _log(f"[PHASE1B/exp_final/s{seed}] [TRAIN_DONE] loss={meta['final_loss']:.4f} dt={meta['elapsed_s']:.1f}s")
            if not _eval_marker_current(eval_done, meta):
                _run_eval(final_cfg_path, run_dir / "model_last.npz", seed=seed, out_csv=final_csv, tokenizer_path=tok_path)
                _write_eval_marker(eval_done, meta)

        # Plots & final checksum check
        generate_all_plots(screening_csv, final_csv, results_dir / "plots")
        chk_final = _verify_checksum()
        _log(f"[STAGE1/DONE/-] [CHECKSUM_OK] {chk_final}")


if __name__ == "__main__":
    main()
