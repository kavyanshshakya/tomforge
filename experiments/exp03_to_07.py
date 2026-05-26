# =============================================================================
# Experiment 03 — OOD Robustness
# =============================================================================

import torch, random, numpy as np
from src.config import DEVICE
from src.models import TinyTransformer
from src.train  import train, evaluate
from src.data   import generate_fixed, generate_noisy, generate_ood_verb


def run_exp03(seed: int = 0) -> dict:
    m = TinyTransformer(2, 2, 16).to(DEVICE)
    train(m, steps=3000, lr=5e-3, seed=seed, verbose=False)

    conditions = {
        "Baseline":     generate_fixed,
        "Noisy":        generate_noisy,
        "OOD: 'sleeps'": lambda: generate_ood_verb("sleeps"),
        "OOD: 'exits'":  lambda: generate_ood_verb("exits"),
    }
    results = {}
    for label, gen in conditions.items():
        fb, tb = evaluate(m, gen_fn=gen, batch_size=400)
        results[label] = {"fb": fb, "tb": tb}
    return results


def print_exp03(results: dict):
    print("\n" + "=" * 60)
    print("EXPERIMENT 03 — OOD Robustness")
    print("=" * 60)
    print(f"  {'Condition':<25} {'FB':>8} {'TB':>8}")
    print("  " + "-" * 44)
    for label, r in results.items():
        print(f"  {label:<25} {r['fb']:>8.3f} {r['tb']:>8.3f}")


# =============================================================================
# Experiment 04 — Statistical Rigour (10 seeds, t-test)
# =============================================================================

from scipy import stats
from src.models import LSTMBaseline
from src.train  import convergence_step

NUM_SEEDS_STAT = 10
THRESHOLD      = 0.85


def run_exp04() -> dict:
    from src.config import TRAINING

    configs = {
        "Transformer_1L": lambda: TinyTransformer(1, 2, 16).to(DEVICE),
        "Transformer_2L": lambda: TinyTransformer(2, 2, 16).to(DEVICE),
        "LSTM_2L":        lambda: LSTMBaseline().to(DEVICE),
    }
    results = {}
    for name, build in configs.items():
        print(f"\n  {name}")
        gaps = []
        for seed in range(NUM_SEEDS_STAT):
            m = build()
            h = train(m, steps=3000, lr=5e-3, seed=seed,
                      eval_every=100, verbose=False)
            tb_at, fb_at = convergence_step(h, THRESHOLD)
            gap = fb_at - tb_at
            gaps.append(gap)
            print(f"    Seed {seed+1:>2}: TB@{tb_at:>5} FB@{fb_at:>5} gap={gap:>+6}")

        t_stat, p_two   = stats.ttest_1samp(gaps, popmean=0)
        p_one           = p_two / 2 if t_stat > 0 else 1 - p_two / 2
        # Wilcoxon signed-rank test (non-parametric, robust with n=10)
        try:
            _, p_wilcox = stats.wilcoxon(gaps, alternative="greater")
        except ValueError:
            p_wilcox = 1.0   # all gaps identical
        sig      = ("**" if p_one < 0.01 else "*" if p_one < 0.05 else "n.s.")
        sig_w    = ("**" if p_wilcox < 0.01 else "*" if p_wilcox < 0.05 else "n.s.")
        mean_g   = np.mean(gaps)
        std_g    = np.std(gaps, ddof=1)
        cohens_d = mean_g / std_g if std_g > 0 else 0.0
        results[name] = {
            "gaps": gaps, "mean": mean_g, "std": std_g,
            "p": p_one, "p_wilcox": p_wilcox,
            "sig": sig, "sig_w": sig_w, "cohens_d": cohens_d,
        }
        print(f"    → Mean: {mean_g:.0f} ± {std_g:.0f}  "
              f"t-test p={p_one:.3f} {sig}  Wilcoxon p={p_wilcox:.3f} {sig_w}  d={cohens_d:.2f}")
    return results


def print_exp04(results: dict):
    print("\n" + "=" * 75)
    print("EXPERIMENT 04 — Statistical Rigour (10 seeds)")
    print("=" * 75)
    print(f"  {'Model':<20} {'Mean Gap':>10} {'SD':>8} {'t-test p':>10} {'Wilcox p':>10} {'Sig':>5} {'d':>6}")
    print("  " + "-" * 75)
    for name, r in results.items():
        agree = "✓" if r['sig'] == r['sig_w'] else "△"
        print(f"  {name:<20} {r['mean']:>+10.0f} {r['std']:>8.0f} "
              f"{r['p']:>10.3f} {r['p_wilcox']:>10.3f} {r['sig']:>5} {r['cohens_d']:>6.2f} {agree}")


# =============================================================================
# Experiment 05 — Cultural Bias
# =============================================================================

from src.data import generate_fixed, generate_indian


def run_exp05(n_seeds: int = 3) -> dict:
    """
    3 seeds, paired t-test on FB drop (Western vs Indian per seed).
    Reports mean±SD and one-sided p-value.
    """
    west_fb_list = []; ind_fb_list  = []
    west_tb_list = []; ind_tb_list  = []

    for seed in range(n_seeds):
        m = TinyTransformer(2, 2, 16).to(DEVICE)
        train(m, steps=3000, lr=5e-3, seed=seed, verbose=False)

        w_fb, w_tb = evaluate(m, gen_fn=generate_fixed,  batch_size=500)
        i_fb, i_tb = evaluate(m, gen_fn=generate_indian, batch_size=500)
        west_fb_list.append(w_fb); ind_fb_list.append(i_fb)
        west_tb_list.append(w_tb); ind_tb_list.append(i_tb)
        print(f"  Seed {seed+1}: Western FB={w_fb:.3f} TB={w_tb:.3f} | "
              f"Indian FB={i_fb:.3f} TB={i_tb:.3f} | "
              f"drop={w_fb - i_fb:+.3f}")

    drops_fb = [w - i for w, i in zip(west_fb_list, ind_fb_list)]
    drops_tb = [w - i for w, i in zip(west_tb_list, ind_tb_list)]

    t_fb, p_two_fb = stats.ttest_rel(west_fb_list, ind_fb_list)
    p_one_fb = p_two_fb / 2 if t_fb > 0 else 1.0
    sig_fb = "** (bias present)" if p_one_fb < 0.05 else "n.s. (no bias)"

    return {
        "western_fb":     np.mean(west_fb_list), "western_fb_std": np.std(west_fb_list, ddof=1),
        "western_tb":     np.mean(west_tb_list), "western_tb_std": np.std(west_tb_list, ddof=1),
        "indian_fb":      np.mean(ind_fb_list),  "indian_fb_std":  np.std(ind_fb_list,  ddof=1),
        "indian_tb":      np.mean(ind_tb_list),  "indian_tb_std":  np.std(ind_tb_list,  ddof=1),
        "mean_drop_fb":   np.mean(drops_fb),     "std_drop_fb":    np.std(drops_fb,  ddof=1),
        "mean_drop_tb":   np.mean(drops_tb),     "std_drop_tb":    np.std(drops_tb,  ddof=1),
        "p_bias_fb":      p_one_fb,              "sig_fb":         sig_fb,
        "west_fb_all":    west_fb_list,           "ind_fb_all":     ind_fb_list,
    }


def print_exp05(results: dict):
    print("\n" + "=" * 68)
    print("EXPERIMENT 05 — Cultural Bias (3 seeds, paired t-test)")
    print("=" * 68)
    w_fb = results["western_fb"]; w_fb_sd = results["western_fb_std"]
    i_fb = results["indian_fb"];  i_fb_sd = results["indian_fb_std"]
    w_tb = results["western_tb"]; i_tb    = results["indian_tb"]
    drop = results["mean_drop_fb"]; drop_sd = results["std_drop_fb"]
    print(f"  Western (train dist): FB={w_fb:.3f}+/-{w_fb_sd:.3f}  TB={w_tb:.3f}")
    print(f"  Indian  (OOD):        FB={i_fb:.3f}+/-{i_fb_sd:.3f}  TB={i_tb:.3f}")
    print(f"  Mean FB drop:         {drop:+.3f} +/- {drop_sd:.3f}")
    print(f"  Paired t-test (H1: drop>0): p={results['p_bias_fb']:.3f}  {results['sig_fb']}")


# =============================================================================
# Experiment 06 — 4-Character Extension
# =============================================================================

from src.data   import get_batch_4char, eval_4char
from src.config import TRAINING


def run_exp06(n_seeds: int = 3) -> dict:
    """
    """
    from src.models import build
    import torch.nn.functional as F

    scales  = ["Nano", "Micro", "Small", "Medium"]
    results = {}

    for scale in scales:
        cfg    = TRAINING[scale]
        fb_all = []; tb_all = []
        print(f"  Exp06 — {scale}")

        for seed in range(n_seeds):
            torch.manual_seed(seed); random.seed(seed); np.random.seed(seed); np.random.seed(seed)
            m   = build(scale)
            opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=0.05)

            for step in range(cfg["steps"]):
                m.train()
                xb, yb, _ = get_batch_4char(32)
                logits = m(xb)
                loss   = F.cross_entropy(
                    logits.view(-1, logits.shape[-1]), yb.view(-1), ignore_index=0)
                opt.zero_grad(); loss.backward(); opt.step()
                if step % 2000 == 0 and step > 0:
                    fb, tb = eval_4char(m)
                    print(f"    Seed {seed+1} step {step}: FB={fb:.3f} TB={tb:.3f}")

            fb, tb = eval_4char(m)
            fb_all.append(fb); tb_all.append(tb)
            print(f"    Seed {seed+1} FINAL: FB={fb:.3f} TB={tb:.3f}")

        mean_fb = np.mean(fb_all); std_fb = np.std(fb_all, ddof=1)
        mean_tb = np.mean(tb_all); std_tb = np.std(tb_all, ddof=1)
        solved  = mean_fb > 0.85 and mean_tb > 0.85
        print(f"  → Mean FB={mean_fb:.3f}±{std_fb:.3f}  TB={mean_tb:.3f}±{std_tb:.3f}  "
              f"{'SOLVED ✓' if solved else 'not solved ✗'}")

        m_ref = build(scale)
        results[scale] = {
            "fb": mean_fb, "tb": mean_tb,
            "fb_std": std_fb, "tb_std": std_tb,
            "fb_all": fb_all, "tb_all": tb_all,
            "params": m_ref.num_params,
            "solved": solved,
        }
    return results


def print_exp06(results: dict):
    print("\n" + "=" * 68)
    print("EXPERIMENT 06 — 4-Character Extension (3 seeds)")
    print("=" * 68)
    print(f"  {'Scale':<10} {'Params':>12} {'FB mean±SD':>14} {'TB mean±SD':>14} {'Solved':>10}")
    print("  " + "-" * 64)
    for scale, r in results.items():
        solved = "YES ✓" if r["solved"] else "no ✗"
        print(f"  {scale:<10} {r['params']:>12,} "
              f"  {r['fb']:>5.3f}±{r['fb_std']:.3f} "
              f"  {r['tb']:>5.3f}±{r['tb_std']:.3f} {solved:>10}")


# =============================================================================
# Experiment 07 — Second-Order ToM
# =============================================================================

from src.data import (get_batch_2nd_order, eval_2nd_order,
                      get_batch_fixed)
import torch.nn.functional as F


def run_exp07() -> dict:
    results = {}

    # Experiment A: zero-shot (trained on 1st order, tested on 2nd order)
    print("\n  Experiment A: Zero-shot 2nd-order")
    zero_shot = []
    for seed in range(3):
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        m = TinyTransformer(2, 2, 16).to(DEVICE)
        train(m, steps=3000, lr=5e-3, seed=seed, verbose=False)
        r = eval_2nd_order(m, batch_size=300)
        zero_shot.append(r)
        print(f"    Seed {seed+1}: 2nd={r['mean']:.3f} "
              f"[A={r['A']:.3f} B={r['B']:.3f} C={r['C']:.3f}]")
    results["zero_shot"] = zero_shot

    # Experiment B: mixed training (small model)
    print("\n  Experiment B: Mixed training (Nano, 2L-16)")
    mixed_small = []
    for seed in range(3):
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        m   = TinyTransformer(2, 2, 16).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-3, weight_decay=0.05)
        for step in range(4000):
            m.train()
            if step % 2 == 0:
                xb, yb, _ = get_batch_fixed(32)
            else:
                xb, yb, _, _ = get_batch_2nd_order(32)
            logits = m(xb)
            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]), yb.view(-1), ignore_index=0)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 1000 == 0:
                r = eval_2nd_order(m, batch_size=200)
                print(f"    Seed {seed+1} Step {step}: "
                      f"2nd={r['mean']:.3f} "
                      f"[A={r['A']:.3f} B={r['B']:.3f} C={r['C']:.3f}]")
        r = eval_2nd_order(m, batch_size=400)
        mixed_small.append(r)
    results["mixed_small"] = mixed_small

    # Experiment C: mixed training (Medium model)
    print("\n  Experiment C: Mixed training (Medium, 8L-256)")
    from src.models import build
    mixed_medium = []
    for seed in range(3):
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        m   = build("Medium")
        opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=0.05)
        for step in range(8000):
            m.train()
            if step % 2 == 0:
                xb, yb, _ = get_batch_fixed(32)
            else:
                xb, yb, _, _ = get_batch_2nd_order(32)
            logits = m(xb)
            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]), yb.view(-1), ignore_index=0)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 2000 == 0:
                r = eval_2nd_order(m, batch_size=200)
                print(f"    Seed {seed+1} Step {step}: "
                      f"2nd={r['mean']:.3f} "
                      f"[A={r['A']:.3f} B={r['B']:.3f} C={r['C']:.3f}]")
        r = eval_2nd_order(m, batch_size=400)
        mixed_medium.append(r)
    results["mixed_medium"] = mixed_medium

    return results


def print_exp07(results: dict):
    print("\n" + "=" * 70)
    print("EXPERIMENT 07 — Second-Order ToM")
    print("=" * 70)
    print(f"  {'Condition':<22} {'Q2(2nd-order)':>14} {'Q1(1st-order)':>14}  Variants [A / B / C]")
    print("  " + "-" * 68)
    for label, runs in results.items():
        mean_2nd  = np.mean([r["mean"]    for r in runs])
        mean_q1   = np.mean([r.get("q1_mean", float("nan")) for r in runs])
        mean_A    = np.mean([r["A"]       for r in runs])
        mean_B    = np.mean([r["B"]       for r in runs])
        mean_C    = np.mean([r["C"]       for r in runs])
        q1_str    = f"{mean_q1:.3f}" if not np.isnan(mean_q1) else "  n/a"
        print(f"  {label:<22}  {mean_2nd:>12.3f}  {q1_str:>12}  "
              f"[{mean_A:.3f} / {mean_B:.3f} / {mean_C:.3f}]")
    print("\n  Random chance = 0.333 (for both Q1 and Q2)")

    # Variant T TrueBelief control — print across all conditions
    print("\n  TrueBelief control (Variant T — both agents present):")
    print(f"  {'Condition':<22} {'TB Q2':>10} {'TB Q1':>10}")
    print("  " + "-" * 46)
    for label, runs in results.items():
        tb_q2_vals = [r.get("tb_control_q2") for r in runs if r.get("tb_control_q2") is not None]
        tb_q1_vals = [r.get("tb_control_q1") for r in runs if r.get("tb_control_q1") is not None]
        if tb_q2_vals:
            print(f"  {label:<22} {np.mean(tb_q2_vals):>10.3f} {np.mean(tb_q1_vals) if tb_q1_vals else float('nan'):>10.3f}")
