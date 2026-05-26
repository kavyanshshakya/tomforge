# =============================================================================
# Experiment 09 — Scaling: Nano (8K) to Large (38M)
# =============================================================================
# Three tests at every scale:
#   F1 — Shortcut vulnerability on naive data
#   F2 — Convergence gap (TB vs FB ordering)
#   F3 — 4-character phase transition
# =============================================================================

import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
import os
from scipy import stats

from src.config  import STOI, ITOS, BLOCK_SIZE, TRAINING, RESULTS_DIR, DEVICE
from src.models  import TinyTransformer, build
from src.train   import train, evaluate, convergence_step, measure_shortcut_rate
from src.data    import (generate_naive, get_batch_naive,
                          get_batch_4char, eval_4char,
                          generate_fixed)

ALL_SCALES = ["Nano", "Micro", "Small", "Medium", "Large"]

# ---------------------------------------------------------------------------
# F1 — Shortcut vulnerability
# ---------------------------------------------------------------------------
def run_f1(scales=ALL_SCALES, n_seeds: int = 3) -> dict:
    """
    3 seeds per scale, mean±SD reported.
    Expected: rate=1.000 at every scale and every seed.
    Uses full cfg["steps"] with early exit once rate>=0.99.
    """
    results = {}
    for scale in scales:
        cfg   = TRAINING[scale]
        rates = []
        ref_m = build(scale)
        print(f"\n  F1 — {scale} ({ref_m.num_params:,} params)")
        del ref_m

        for seed in range(n_seeds):
            torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
            m   = build(scale)
            opt = optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=0.05)

            for step in range(cfg["steps"]):
                m.train()
                xb, yb, _ = get_batch_naive(32)
                logits     = m(xb)
                loss       = F.cross_entropy(
                    logits.view(-1, logits.shape[-1]), yb.view(-1), ignore_index=0)
                opt.zero_grad(); loss.backward(); opt.step()

                if step > 0 and step % 1000 == 0:
                    rate_check = measure_shortcut_rate(m, generate_naive, n_samples=200)
                    if rate_check >= 0.99:
                        print(f"    Seed {seed+1} early exit step {step}: "
                              f"rate={rate_check:.3f}")
                        break

            rate = measure_shortcut_rate(m, generate_naive, n_samples=400)
            rates.append(rate)
            print(f"    Seed {seed+1}: shortcut rate={rate:.3f}")

        mean_r = np.mean(rates)
        std_r  = np.std(rates, ddof=1) if len(rates) > 1 else 0.0
        print(f"  → Mean={mean_r:.3f} ± {std_r:.3f}")
        results[scale] = {
            "params":   build(scale).num_params,
            "rate":     mean_r,
            "rate_std": std_r,
            "rates":    rates,
        }
    return results

# ---------------------------------------------------------------------------
# F2 — Differential grokking (Transformer_1L only, 5 seeds)
# ---------------------------------------------------------------------------
def _build_1L(emb_dim: int) -> TinyTransformer:
    m = TinyTransformer(1, 2, emb_dim)
    m.token_emb = torch.nn.Embedding(len(STOI), emb_dim)
    m.head      = torch.nn.Linear(emb_dim, len(STOI))
    return m.to(DEVICE)

F2_CONFIGS = {
    "Nano-1L":   {"emb_dim": 16,  "steps": 3000,  "lr": 5e-3},
    "Micro-1L":  {"emb_dim": 64,  "steps": 5000,  "lr": 3e-3},
    "Small-1L":  {"emb_dim": 128, "steps": 8000,  "lr": 1e-3},
    "Medium-1L": {"emb_dim": 256, "steps": 10000, "lr": 5e-4},
    "Large-1L":  {"emb_dim": 512, "steps": 15000, "lr": 2e-4},
}

def run_f2(n_seeds: int = 5) -> dict:
    """
    Test TB-before-FB differential grokking across Transformer_1L scales.
    Uses 5 seeds with t-test against zero-gap null hypothesis.
    """
    results = {}
    for name, cfg in F2_CONFIGS.items():
        m_ref = _build_1L(cfg["emb_dim"])
        print(f"\n  F2 — {name} ({m_ref.num_params:,} params)")
        gaps  = []
        for seed in range(n_seeds):
            m = _build_1L(cfg["emb_dim"])
            h = train(m, steps=cfg["steps"], lr=cfg["lr"],
                      seed=seed, eval_every=100, verbose=False)
            tb_at, fb_at = convergence_step(h, threshold=0.85)
            gap = fb_at - tb_at
            gaps.append(gap)
            print(f"    Seed {seed+1}: TB@{tb_at:>6}  FB@{fb_at:>6}  "
                  f"gap={gap:>+7}")

        t_stat, p_two = stats.ttest_1samp(gaps, popmean=0)
        p_one    = p_two / 2 if t_stat > 0 else 1 - p_two / 2
        try:
            _, p_wilcox = stats.wilcoxon(gaps, alternative="greater")
        except ValueError:
            p_wilcox = 1.0
        sig      = "**" if p_one < 0.01 else "*" if p_one < 0.05 else "n.s."
        sig_w    = "**" if p_wilcox < 0.01 else "*" if p_wilcox < 0.05 else "n.s."
        mean_g   = np.mean(gaps)
        std_g    = np.std(gaps, ddof=1)
        cohens_d = mean_g / std_g if std_g > 0 else 0.0
        agree    = "✓" if sig == sig_w else "△"
        print(f"    → Mean: {mean_g:.0f} ± {std_g:.0f}  "
              f"t-test p={p_one:.3f} {sig}  "
              f"Wilcoxon p={p_wilcox:.3f} {sig_w}  "
              f"d={cohens_d:.2f} {agree}")

        results[name] = {
            "params":    m_ref.num_params,
            "gaps":      gaps,
            "mean_gap":  mean_g,
            "std_gap":   std_g,
            "p":         p_one,
            "p_wilcox":  p_wilcox,
            "sig":       sig,
            "sig_w":     sig_w,
            "cohens_d":  cohens_d,
        }
    return results

# ---------------------------------------------------------------------------
# F3 — 4-char phase transition (3 seeds at each scale)
# ---------------------------------------------------------------------------
def run_f3(scales=ALL_SCALES, n_seeds: int = 3) -> dict:
    """
    Train each scale on 4-char dual-agent task.
    Identify the phase transition threshold.
    """
    results = {}
    for scale in scales:
        cfg    = TRAINING[scale]
        fb_all = []; tb_all = []
        print(f"\n  F3 — {scale}")

        for seed in range(n_seeds):
            torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
            m   = build(scale)
            opt = optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=0.05)

            for step in range(cfg["steps"]):
                m.train()
                xb, yb, _ = get_batch_4char(32)
                logits     = m(xb)
                loss       = F.cross_entropy(
                    logits.view(-1, logits.shape[-1]),
                    yb.view(-1), ignore_index=0)
                opt.zero_grad(); loss.backward(); opt.step()

                if step % 3000 == 0 and step > 0:
                    fb, tb = eval_4char(m)
                    print(f"    Seed {seed+1} Step {step}: "
                          f"FB={fb:.3f} TB={tb:.3f}")

            fb, tb = eval_4char(m)
            fb_all.append(fb); tb_all.append(tb)
            print(f"    Seed {seed+1} FINAL: FB={fb:.3f} TB={tb:.3f}")

        mean_fb = np.mean(fb_all); mean_tb = np.mean(tb_all)
        solved  = mean_fb > 0.85 and mean_tb > 0.85
        print(f"  → Mean FB={mean_fb:.3f} TB={mean_tb:.3f} "
              f"{'SOLVED ✓' if solved else 'not solved ✗'}")

        m_ref = build(scale)
        results[scale] = {
            "params":  m_ref.num_params,
            "mean_fb": mean_fb, "mean_tb": mean_tb,
            "fb_all":  fb_all,  "tb_all":  tb_all,
            "solved":  solved,
        }
    return results

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
def print_summary(f1, f2, f3):
    print("\n" + "=" * 75)
    print("EXPERIMENT 09 — SCALING SUMMARY")
    print("=" * 75)
    print(f"  {'Scale':<12} {'Params':>12}  "
          f"{'F1:Shortcut':>12}  {'F2:Gap(p)':>16}  {'F3:4char':>10}")
    print("  " + "-" * 70)

    for scale in ALL_SCALES:
        f1r  = f1.get(scale, {})
        f1_s = f"{f1r.get('rate', 0):.3f}"
        f3r  = f3.get(scale, {})
        f3_s = f"{f3r.get('mean_fb', 0):.3f}"
        params = f1r.get('params', f3r.get('params', 0))

        # F2 — find matching 1L scale
        f2_key = scale + "-1L"
        f2r    = f2.get(f2_key, {})
        if f2r:
            f2_s = (f"{f2r['mean_gap']:+.0f} t={f2r['sig']} "
                    f"W={f2r.get('sig_w','?')} d={f2r.get('cohens_d',0):.2f}")
        else:
            f2_s = "n/a"

        print(f"  {scale:<12} {params:>12,}  "
              f"{f1_s:>12}  {f3_s:>10}")
        if f2r:
            print(f"    F2: gap={f2r['mean_gap']:+.0f}±{f2r['std_gap']:.0f}  "
                  f"t-test p={f2r['p']:.3f}{f2r['sig']}  "
                  f"Wilcoxon p={f2r.get('p_wilcox',1.0):.3f}{f2r.get('sig_w','?')}  "
                  f"d={f2r.get('cohens_d',0):.2f}")



# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def run() -> dict:
    print("\n--- F1: Shortcut Vulnerability ---")
    f1 = run_f1()

    print("\n--- F2: Differential Grokking (1L across scales) ---")
    f2 = run_f2(n_seeds=5)

    print("\n--- F3: 4-char Phase Transition ---")
    f3 = run_f3(n_seeds=3)

    print_summary(f1, f2, f3)

    return {"f1": f1, "f2": f2, "f3": f3}

if __name__ == "__main__":
    run()
