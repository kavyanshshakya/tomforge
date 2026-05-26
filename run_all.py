#!/usr/bin/env python3
"""
run_all.py — Master experiment runner for ToMForge
===================================================
Runs all experiments in order. Each experiment is independent and
saves its own results to results/.

USAGE:
  python run_all.py              # Run all experiments
  python run_all.py --from 05    # Resume from experiment 05
  python run_all.py --only 08    # Run only experiment 08
  python run_all.py --skip 09    # Skip the long scaling experiment

TIME ESTIMATES (MacBook M4):
  Exp 01-07: ~1 hour total
  Exp 08   : ~20 minutes
  Exp 09   : ~4-5 hours (Large model 3 seeds)
  Exp 10-11: ~30 minutes (requires ToMi and Hi-ToM cloned)
  TOTAL    : ~6-7 hours for full run
"""

import sys
import os
import time
import argparse
import json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))


def hms(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def run_experiment(name: str, fn, label: str):
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    t0 = time.time()
    try:
        result = fn()
        elapsed = time.time() - t0
        print(f"\n  ✓ {name} complete ({hms(elapsed)})")
        return result
    except Exception as e:
        elapsed = time.time() - t0
        print(f"\n  ✗ {name} FAILED ({hms(elapsed)}): {e}")
        import traceback; traceback.print_exc()
        return None


def _sanitize_for_json(obj):
    """
    Recursively sanitize Python objects for JSON serialization.
    Handles: tuple keys, numpy types, large arrays, model objects.
    """
    if isinstance(obj, dict):
        clean = {}
        for k, v in obj.items():
            # Convert tuple keys to strings (exp08 attention uses ('FB', 0) keys)
            key = str(k) if isinstance(k, tuple) else str(k)
            # Skip model objects entirely
            if hasattr(v, 'parameters'):
                continue
            # Strip massive lists (training step-by-step histories, attention weights)
            if isinstance(v, list) and len(v) > 200:
                clean[key] = {"_stripped": True, "length": len(v)}
            else:
                clean[key] = _sanitize_for_json(v)
        return clean
    elif isinstance(obj, list):
        if len(obj) > 200:
            return {"_stripped": True, "length": len(obj)}
        return [_sanitize_for_json(i) for i in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        if obj.size > 200:
            return {"_stripped": True, "shape": list(obj.shape)}
        return obj.tolist()
    elif isinstance(obj, (bool, int, float, str, type(None))):
        return obj
    else:
        return str(obj)


def main():
    parser = argparse.ArgumentParser(
        description="ToMForge — full experiment suite")
    parser.add_argument("--from", dest="from_exp", default="01",
                        help="Start from experiment number (e.g. 05)")
    parser.add_argument("--only", dest="only_exp", default=None,
                        help="Run only one experiment (e.g. 08 or 2b)")
    parser.add_argument("--skip", dest="skip_exp", nargs="+", default=[],
                        help="Skip experiment numbers (e.g. --skip 09)")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip plotting (faster)")
    args = parser.parse_args()

    # Handle --only for both numeric ("08") and alphanumeric ("2b") experiment IDs
    from_exp = int(args.from_exp)
    only_exp_raw = args.only_exp
    skip_exp = [int(x) for x in args.skip_exp]

    print("\n" + "=" * 70)
    print("  ToMForge — Positional Shortcuts in Theory of Mind Benchmarks")
    print("  Complete experiment suite")
    print("=" * 70)

    from src.config import DEVICE
    print(f"\n  Running on: {DEVICE}")

    # Import all experiment modules
    from experiments.exp01_shortcut_verification import (
        run as run01, print_results as pr01)
    from experiments.exp02_main_training import (
        run as run02, print_results as pr02,
        run_shortcut_comparison, print_shortcut_comparison)
    from experiments.exp03_to_07 import (
        run_exp03, print_exp03,
        run_exp04, print_exp04,
        run_exp05, print_exp05,
        run_exp06, print_exp06,
        run_exp07, print_exp07)
    from experiments.exp08_mechanistic import (
        run as run08)
    from experiments.exp09_scaling import (
        run as run09)
    from experiments.exp10_11_benchmarks import (
        run_exp10, run_exp11,
        print_comparison)

    all_results = {}
    total_start = time.time()

    def should_run(n, label=None) -> bool:
        """Check if experiment n (or label like '2b') should run."""
        if only_exp_raw is not None:
            if label and only_exp_raw == label:
                return True
            try:
                return n == int(only_exp_raw)
            except ValueError:
                return False
        if n in skip_exp:
            return False
        return n >= from_exp

    # ── Experiment 01 — Shortcut Verification ─────────────────────────────
    if should_run(1):
        r = run_experiment("01", run01,
            "Exp 01 — Shortcut Verification (foundational check)")
        if r: pr01(r); all_results["01"] = r

    # ── Experiment 02 — Training Dynamics + Shortcut Comparison ──────────
    if should_run(2):
        r = run_experiment("02", run02,
            "Exp 02 — Main Training: 3 Architectures × 3 Seeds")
        if r: pr02(r); all_results["02"] = r

        sc = run_experiment("02", run_shortcut_comparison,
            "Exp 02 — Shortcut Rate: Before/After Fix (3 seeds)")
        if sc:
            print_shortcut_comparison(sc)
            if "02" in all_results:
                all_results["02"]["shortcut_comparison"] = sc
            else:
                all_results["02"] = {"shortcut_comparison": sc}

    # ── Experiment 03 — OOD Robustness ────────────────────────────────────
    if should_run(3):
        r = run_experiment("03", run_exp03,
            "Exp 03 — OOD Robustness")
        if r: print_exp03(r); all_results["03"] = r

    # ── Experiment 04 — Statistical Rigour ────────────────────────────────
    if should_run(4):
        r = run_experiment("04", run_exp04,
            "Exp 04 — Statistical Rigour (10 seeds, t-test)")
        if r: print_exp04(r); all_results["04"] = r

    # ── Experiment 05 — Cultural Bias ─────────────────────────────────────
    if should_run(5):
        r = run_experiment("05", run_exp05,
            "Exp 05 — Cultural Bias (Indian names OOD)")
        if r: print_exp05(r); all_results["05"] = r

    # ── Experiment 06 — 4-Character Extension ─────────────────────────────
    if should_run(6):
        r = run_experiment("06", run_exp06,
            "Exp 06 — 4-Character Extension (dual-agent phase transition)")
        if r: print_exp06(r); all_results["06"] = r

    # ── Experiment 07 — Second-Order ToM ──────────────────────────────────
    if should_run(7):
        r = run_experiment("07", run_exp07,
            "Exp 07 — Second-Order ToM (shortcut-proof, 3 variants)")
        if r: print_exp07(r); all_results["07"] = r

    # ── Experiment 08 — Mechanistic Interpretability ──────────────────────
    if should_run(8):
        r = run_experiment("08", run08,
            "Exp 08 — Mechanistic: Linear Probing + Attention Analysis")
        if r:
            all_results["08"] = {k: v for k, v in r.items()
                                 if k != "model"}

    # ── Experiment 09 — Scaling (Nano → Large / 10M) ─────────────────────
    if should_run(9):
        print("\n  NOTE: Exp 09 takes ~4-5 hours on M4 (Large model).")
        print("  Use --skip 09 to skip, or --from 10 to resume after.")
        r = run_experiment("09", run09,
            "Exp 09 — Scaling: Nano (12k) → Large (10M)")
        if r: all_results["09"] = r

    # ── Experiment 10 — Real ToMi ─────────────────────────────────────────
    # Snapshot/restore vocab to prevent ToMi tokens from mutating global STOI.
    if should_run(10):
        from src.config import snapshot_vocab, restore_vocab
        _vocab_snap = snapshot_vocab()
        r = run_experiment("10", run_exp10,
            "Exp 10 — Real ToMi Benchmark (Le et al. 2019)")
        restore_vocab(_vocab_snap)
        if r: all_results["10"] = r

    # ── Experiment 11 — Hi-ToM ────────────────────────────────────────────
    if should_run(11):
        from src.config import snapshot_vocab, restore_vocab
        _vocab_snap = snapshot_vocab()
        r = run_experiment("11", run_exp11,
            "Exp 11 — Hi-ToM Benchmark (Wu et al. 2023)")
        restore_vocab(_vocab_snap)
        if r: all_results["11"] = r

    # ── Combined benchmark comparison ─────────────────────────────────────
    if should_run(10) or should_run(11):
        r10 = all_results.get("10", {})
        r11 = all_results.get("11", {})
        if r10 or r11:
            print_comparison(r10, r11)
            pass  # plots handled by generate_figures.py

    # ── Final summary ─────────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    print("\n" + "=" * 70)
    print(f"  ALL EXPERIMENTS COMPLETE — Total time: {hms(total_elapsed)}")
    print("=" * 70)
    print("  FINDINGS SUMMARY (from this run):")

    r01 = all_results.get("01", {})
    r02 = all_results.get("02", {}).get("shortcut_comparison", {})
    r04 = all_results.get("04", {})

    # Exp01
    fixed_fb = r01.get("fixed", {}).get("fb", {})
    sc_first = fixed_fb.get("first", "n/a")
    if isinstance(sc_first, float):
        print(f"  01  Fixed dataset FB first={sc_first:.3f} "
              f"mid={fixed_fb.get('mid', 'n/a'):.3f}")
    else:
        print("  01  [Exp01 not run]")

    # Exp02 shortcut comparison
    if r02:
        naive_r = r02.get("Naive format", {})
        fixed_r = r02.get("Fixed format", {})
        print(f"  02  Naive shortcut rate="
              f"{naive_r.get('shortcut_rate', 'n/a'):.3f}  "
              f"Fixed shortcut rate="
              f"{fixed_r.get('shortcut_rate', 'n/a'):.3f}")
    else:
        print("  02  [Shortcut comparison not run]")

    # Exp04
    if r04:
        for arch, stats in r04.items():
            print(f"  04  {arch}: mean_gap={stats.get('mean', '?'):.0f} "
                  f"p={stats.get('p', '?'):.3f} {stats.get('sig', '?')} "
                  f"d={stats.get('cohens_d', '?'):.2f}")
    else:
        print("  04  [Exp04 not run]")


    # Save summary — with proper sanitization for JSON serialization
    from src.config import RESULTS_DIR
    summary_path = os.path.join(RESULTS_DIR, "summary.json")
    try:
        with open(summary_path, "w") as f:
            json.dump(_sanitize_for_json(all_results), f, indent=2)
        print(f"  Results saved to: {summary_path}")
    except Exception as e:
        print(f"  Warning: could not save summary.json: {e}")


if __name__ == "__main__":
    main()
