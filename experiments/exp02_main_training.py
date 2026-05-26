# =============================================================================
# Experiment 02 — Main Training: 3 Architectures × 3 Seeds
# =============================================================================
# =============================================================================

import torch
import numpy as np
import os
from src.config  import RESULTS_DIR, DEVICE
from src.models  import TinyTransformer, LSTMBaseline
from src.train   import train, evaluate

NUM_SEEDS = 3
STEPS     = 3000

ARCHITECTURES = {
    "Transformer_1L": lambda: TinyTransformer(n_layer=1, n_head=2, emb_dim=16).to(DEVICE),
    "Transformer_2L": lambda: TinyTransformer(n_layer=2, n_head=2, emb_dim=16).to(DEVICE),
    "LSTM_2L":        lambda: LSTMBaseline(emb_dim=32, hidden=64, n_layer=2).to(DEVICE),
}

def run(seeds: int = NUM_SEEDS) -> dict:
    all_histories = {}
    for name, build in ARCHITECTURES.items():
        all_histories[name] = []
        params = sum(p.numel() for p in build().parameters())
        print(f"\n  {name} ({params:,} params)")
        for seed in range(seeds):
            m = build()
            h = train(m, steps=STEPS, lr=5e-3, seed=seed,
                      eval_every=500, label=f"seed {seed+1}")
            all_histories[name].append(h)
    return all_histories

def run_shortcut_comparison(n_seeds: int = 3) -> dict:
    """
    Train Transformer_2L on naive vs fixed dataset.
    Measure final accuracy and shortcut rate across n_seeds.
    Reports mean±SD for both conditions.
    """
    from src.data  import get_batch_naive, generate_naive, generate_fixed
    from src.train import measure_shortcut_rate

    results = {}
    for label, batch_fn, gen_fn in [
        ("Naive format", get_batch_naive, generate_naive),
        ("Fixed format",       None,            generate_fixed),
    ]:
        fb_list = []; tb_list = []; rate_list = []
        for seed in range(n_seeds):
            torch.manual_seed(seed)
            m = ARCHITECTURES["Transformer_2L"]()
            h = train(m, steps=STEPS, lr=5e-3, seed=seed,
                      batch_fn=batch_fn, eval_every=500,
                      verbose=False, label=f"{label} seed{seed+1}")
            fb   = h["fb"][-1]
            tb   = h["tb"][-1]
            rate = measure_shortcut_rate(m, gen_fn, n_samples=500)
            fb_list.append(fb); tb_list.append(tb); rate_list.append(rate)
            print(f"  {label} seed{seed+1}: "
                  f"FB={fb:.3f} TB={tb:.3f} shortcut_rate={rate:.3f}")

        results[label] = {
            "fb":      np.mean(fb_list),   "fb_std":   np.std(fb_list,   ddof=1),
            "tb":      np.mean(tb_list),   "tb_std":   np.std(tb_list,   ddof=1),
            "shortcut_rate":     np.mean(rate_list),
            "shortcut_rate_std": np.std(rate_list, ddof=1),
        }
        print(f"  {label} MEAN: FB={results[label]['fb']:.3f}±{results[label]['fb_std']:.3f} "
              f"TB={results[label]['tb']:.3f}±{results[label]['tb_std']:.3f} "
              f"rate={results[label]['shortcut_rate']:.3f}±{results[label]['shortcut_rate_std']:.3f}")

    return results

def print_results(all_histories: dict):
    print("\n" + "=" * 60)
    print("EXPERIMENT 02 — Training Results")
    print("=" * 60)
    print(f"  {'Model':<20} {'Seed':>6} {'Final FB':>10} {'Final TB':>10}")
    print("  " + "-" * 50)
    for name, hists in all_histories.items():
        for seed, h in enumerate(hists):
            print(f"  {name:<20} {seed+1:>6} "
                  f"{h['fb'][-1]:>10.3f} {h['tb'][-1]:>10.3f}")

def print_shortcut_comparison(results: dict):
    print("\n" + "=" * 80)
    print("EXPERIMENT 02 — Shortcut Rate: Before vs After Fix (3 seeds, mean±SD)")
    print("=" * 80)
    print("  Shortcut rate = fraction of FB stories where model predicts first-container.")
    print("  Random baseline = 0.333 (chance).")
    print()
    print(f"  {'Training Data':<30} {'FB':>12} {'TB':>12} {'Shortcut Rate':>16}")
    print("  " + "-" * 74)
    for label, r in results.items():
        sc  = r["shortcut_rate"]; sc_sd = r["shortcut_rate_std"]
        fb  = r["fb"];            fb_sd = r["fb_std"]
        tb  = r["tb"];            tb_sd = r["tb_std"]
        print(f"  {label:<30} {fb:.3f}±{fb_sd:.3f} {tb:.3f}±{tb_sd:.3f} "
              f"  {sc:.3f}±{sc_sd:.3f}")
    print()

if __name__ == "__main__":
    print("\n--- Exp 02a: Training dynamics ---")
    results = run()
    print_results(results)

    print("\n--- Exp 02: Before/after shortcut comparison ---")
    sc_results = run_shortcut_comparison()
    print_shortcut_comparison(sc_results)
