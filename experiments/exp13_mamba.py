"""
Experiment 13 — Mamba Architecture: Convergence Gap Analysis
=============================================================
Tests Mamba-1 and Mamba-2 alongside LSTM (reference) to measure
TB-before-FB developmental ordering.

SETUP (Kaggle, free T4 GPU — recommended):
    1. New Kaggle notebook → Settings → Accelerator: GPU T4
    2. In a code cell:
       !pip install mamba-ssm[causal-conv1d] --no-build-isolation -q
    3. Upload this file, then:
       !python exp13_mamba.py

Alternative: Google Colab T4 GPU (same commands).

Self-contained — no dependency on src/ files.
"""

import random
import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os

# ---------------------------------------------------------------------------
# Check availability
# ---------------------------------------------------------------------------
try:
    from mamba_ssm import Mamba
    MAMBA1_AVAILABLE = True
    print("  Mamba-1 available")
except ImportError:
    MAMBA1_AVAILABLE = False
    print("  Mamba-1 NOT available")

try:
    from mamba_ssm import Mamba2
    MAMBA2_AVAILABLE = True
    print("  Mamba-2 available")
except ImportError:
    MAMBA2_AVAILABLE = False
    print("  Mamba-2 NOT available")

if not MAMBA1_AVAILABLE and not MAMBA2_AVAILABLE:
    print("\n  Install: !pip install mamba-ssm[causal-conv1d] --no-build-isolation")
    exit()

# ---------------------------------------------------------------------------
# Minimal vocab + data (mirrors src/data.py generate_fixed)
# ---------------------------------------------------------------------------
PEOPLE     = ["Alice", "Bob", "Charlie", "David"]
CONTAINERS = ["Basket", "Box", "Cup", "Drawer"]
VOCAB = [
    "<PAD>", "<BOS>", "<EOS>",
    "Alice", "Bob", "Charlie", "David",
    "puts", "moves", "leaves", "returns", "stays",
    "ball", "in", "to", "the", "is", "nearby", ".", "The",
    "Q:", "Where", "does", "think", "?",
    "Basket", "Box", "Cup", "Drawer",
    "and", "then", "next",
]
STOI       = {w: i for i, w in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)
BLOCK_SIZE = 48
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Device: {DEVICE}")
print(f"  Vocab size: {VOCAB_SIZE}\n")


def _tok(words):
    return [STOI[w] for w in words if w in STOI]


def generate_fixed():
    """3-shape shortcut-free story. Returns (token_ids, story_type)."""
    actor, mover = random.sample(PEOPLE, 2)
    rem   = CONTAINERS[:]
    loc1  = random.choice(rem); rem.remove(loc1)
    loc2  = random.choice(rem); rem.remove(loc2)
    loc3  = rem[0]; loc4 = rem[1]
    s1    = [actor, "puts", "ball", "in", loc1, "."]
    move  = [mover, "moves", "ball", "to", loc2, "."]
    q     = ["Q:", "Where", "does", actor, "think", "ball", "is", "?"]
    rh3   = ["The", loc3, "is", "nearby", "."]
    rh4   = ["The", loc4, "is", "nearby", "."]
    shape = random.randint(0, 2)
    is_fb = random.random() > 0.5

    if is_fb:
        if shape == 0:
            story = ["<BOS>"] + s1 + [actor,"leaves","."] + move + \
                    [actor,"returns","."] + rh3 + q + [loc1, "<EOS>"]
        elif shape == 1:
            story = ["<BOS>"] + rh3 + s1 + [actor,"leaves","."] + move + \
                    [actor,"returns","."] + q + [loc1, "<EOS>"]
        else:
            story = ["<BOS>"] + rh3 + rh4 + s1 + [actor,"leaves","."] + \
                    move + [actor,"returns","."] + q + [loc1, "<EOS>"]
        return _tok(story), "FalseBelief"
    else:
        if shape == 0:
            story = ["<BOS>"] + s1 + [actor,"stays","."] + move + \
                    rh3 + q + [loc2, "<EOS>"]
        elif shape == 1:
            story = ["<BOS>"] + rh3 + s1 + [actor,"stays","."] + \
                    move + q + [loc2, "<EOS>"]
        else:
            story = ["<BOS>"] + rh3 + rh4 + s1 + [actor,"stays","."] + \
                    move + q + [loc2, "<EOS>"]
        return _tok(story), "TrueBelief"


def get_batch(batch_size=32):
    seqs, types = [], []
    for _ in range(batch_size):
        s, t = generate_fixed()
        seqs.append(s); types.append(t)
    x = torch.zeros((batch_size, BLOCK_SIZE), dtype=torch.long)
    y = torch.zeros((batch_size, BLOCK_SIZE), dtype=torch.long)
    for i, seq in enumerate(seqs):
        l = min(len(seq), BLOCK_SIZE)
        x[i, :l-1] = torch.tensor(seq[:l-1])
        y[i, :l-1] = torch.tensor(seq[1:l])
    return x.to(DEVICE), y.to(DEVICE), types


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

class LSTMBaseline(nn.Module):
    """Reference model — should replicate Exp04 result (d≈1.50)."""
    def __init__(self, emb_dim=32, hidden=64, n_layer=2):
        super().__init__()
        self.emb  = nn.Embedding(VOCAB_SIZE, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden, n_layer, batch_first=True)
        self.head = nn.Linear(hidden, VOCAB_SIZE)

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        return self.head(h)

    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


class Mamba1LM(nn.Module):
    """
    Mamba-1 language model (Gu & Dao, 2023).
    Uses selective SSM with input-dependent state transitions.
    d_model must satisfy: d_model % (expand * headdim) not required for Mamba-1.
    """
    def __init__(self, d_model=64, n_layer=4, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.emb    = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos    = nn.Embedding(BLOCK_SIZE, d_model)
        self.blocks = nn.ModuleList([
            Mamba(d_model=d_model, d_state=d_state,
                  d_conv=d_conv, expand=expand)
            for _ in range(n_layer)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB_SIZE)

    def forward(self, x):
        T   = x.shape[1]
        pos = torch.arange(T, device=x.device)
        h   = self.emb(x) + self.pos(pos)
        for block in self.blocks:
            h = h + block(h)
        return self.head(self.norm(h))

    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


class Mamba2LM(nn.Module):
    """
    Mamba-2 language model (Dao & Gu, 2024).
    Uses structured state space duality (SSD) — closer to attention.
    Constraint: d_model must be divisible by (headdim * expand).
    With d_model=64, expand=2, headdim=8: 64 / (2*8) = 4 ✓
    With d_model=64, expand=2, headdim=16: 64 / (2*16) = 2 ✓
    """
    def __init__(self, d_model=64, n_layer=4, d_state=64,
                 d_conv=4, expand=2, headdim=8):
        super().__init__()
        # Validate constraint
        assert d_model % (headdim * expand) == 0, (
            f"Mamba-2 constraint: d_model ({d_model}) must be divisible by "
            f"headdim * expand ({headdim} * {expand} = {headdim * expand})"
        )
        self.emb    = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos    = nn.Embedding(BLOCK_SIZE, d_model)
        self.blocks = nn.ModuleList([
            Mamba2(d_model=d_model, d_state=d_state,
                   d_conv=d_conv, expand=expand, headdim=headdim)
            for _ in range(n_layer)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB_SIZE)

    def forward(self, x):
        T   = x.shape[1]
        pos = torch.arange(T, device=x.device)
        h   = self.emb(x) + self.pos(pos)
        for block in self.blocks:
            h = h + block(h)
        return self.head(self.norm(h))

    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
THRESHOLD   = 0.85
TRAIN_STEPS = 3000
EVAL_EVERY  = 100
LR          = 5e-3
NUM_SEEDS   = 10


def evaluate(model):
    model.eval()
    x, y, types = get_batch(500)
    with torch.no_grad():
        logits = model(x)
        preds  = torch.argmax(logits, dim=-1)
    cf = tf = ct = tt = 0
    for i in range(len(types)):
        last = max(0, min((x[i] != 0).sum().item() - 2, BLOCK_SIZE - 2))
        ok   = (preds[i, last] == y[i, last]).item()
        if types[i] == "FalseBelief":
            cf += ok; tf += 1
        else:
            ct += ok; tt += 1
    return (cf / tf if tf else 0.0), (ct / tt if tt else 0.0)


def train_and_gap(model, seed):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    opt   = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    tb_at = fb_at = None
    for step in range(TRAIN_STEPS + 1):
        if step % EVAL_EVERY == 0:
            fb, tb = evaluate(model)
            if tb_at is None and tb >= THRESHOLD: tb_at = step
            if fb_at is None and fb >= THRESHOLD: fb_at = step
            if tb_at and fb_at: break
        if step == TRAIN_STEPS: break
        model.train()
        xb, yb, _ = get_batch(32)
        loss = F.cross_entropy(
            model(xb).view(-1, VOCAB_SIZE), yb.view(-1), ignore_index=0)
        opt.zero_grad(); loss.backward(); opt.step()
    return (tb_at or TRAIN_STEPS), (fb_at or TRAIN_STEPS)


def run_architecture(name, build_fn):
    """Run NUM_SEEDS seeds, compute statistics, print per-seed and summary."""
    model_test = build_fn()
    n_params   = model_test.num_params
    del model_test

    print(f"\n  {'='*60}")
    print(f"  {name}  ({n_params:,} params)")
    print(f"  {'='*60}")

    gaps = []
    for seed in range(NUM_SEEDS):
        model = build_fn().to(DEVICE)
        tb_at, fb_at = train_and_gap(model, seed)
        gap = fb_at - tb_at
        gaps.append(gap)
        sign = "+" if gap > 0 else (" " if gap == 0 else "")
        print(f"    Seed {seed+1:>2}: TB@{tb_at:>5}  FB@{fb_at:>5}  "
              f"gap={sign}{gap}")
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # Statistics
    t_stat, p_two = stats.ttest_1samp(gaps, popmean=0)
    p_one = p_two / 2 if t_stat > 0 else 1 - p_two / 2
    try:
        _, p_w = stats.wilcoxon(gaps, alternative="greater")
    except ValueError:
        p_w = 1.0   # all gaps identical
    mean_g = np.mean(gaps)
    std_g  = np.std(gaps, ddof=1)
    d      = mean_g / std_g if std_g > 0 else 0.0
    sig_t  = "**" if p_one < 0.01 else ("*" if p_one < 0.05 else "n.s.")
    sig_w  = "**" if p_w   < 0.01 else ("*" if p_w   < 0.05 else "n.s.")
    agree  = "✓" if sig_t == sig_w else "△ (tests disagree)"

    print(f"\n  Result: mean={mean_g:+.0f}±{std_g:.0f} steps  "
          f"t-test p={p_one:.3f}{sig_t}  "
          f"Wilcoxon p={p_w:.3f}{sig_w}  "
          f"d={d:.2f}  {agree}")

    return {
        "name": name, "n_params": n_params,
        "gaps": gaps, "mean": mean_g, "std": std_g,
        "p_ttest": p_one, "p_wilcox": p_w,
        "sig_ttest": sig_t, "sig_wilcox": sig_w,
        "cohens_d": d,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run():
    print(f"\n  Device: {DEVICE}")
    print(f"  Seeds: {NUM_SEEDS}  |  Steps: {TRAIN_STEPS}  |  "
          f"Threshold: {THRESHOLD}  |  Eval every: {EVAL_EVERY}")
    print(f"\n  Hypothesis: Sequential architectures (LSTM, Mamba) show")
    print(f"  TB-before-FB ordering; Mamba-2 weaker than Mamba-1 (closer to attn)")

    results = {}

    # 1. LSTM reference (validates experiment setup against Exp04)
    results["LSTM_2L"] = run_architecture(
        "LSTM 2L  [REFERENCE — expect d≈1.50, p<0.01]",
        lambda: LSTMBaseline()
    )

    # 2. Mamba-1 (Gu & Dao, 2023 — selective SSM)
    if MAMBA1_AVAILABLE:
        results["Mamba1_Small"] = run_architecture(
            "Mamba-1 Small (64d, 4L)  [Gu & Dao 2023]",
            lambda: Mamba1LM(d_model=64, n_layer=4, d_state=16, d_conv=4, expand=2)
        )
        results["Mamba1_Tiny"] = run_architecture(
            "Mamba-1 Tiny (32d, 2L)  [Gu & Dao 2023]",
            lambda: Mamba1LM(d_model=32, n_layer=2, d_state=16, d_conv=4, expand=2)
        )
    else:
        print("\n  Skipping Mamba-1 — not available")

    # 3. Mamba-2 (Dao & Gu, 2024 — SSD, closer to attention)
    if MAMBA2_AVAILABLE:
        results["Mamba2_Small"] = run_architecture(
            "Mamba-2 Small (64d, 4L)  [Dao & Gu 2024 — SSD]",
            lambda: Mamba2LM(d_model=64, n_layer=4, d_state=64,
                             d_conv=4, expand=2, headdim=8)
        )
        results["Mamba2_Tiny"] = run_architecture(
            "Mamba-2 Tiny (32d, 2L)  [Dao & Gu 2024 — SSD]",
            lambda: Mamba2LM(d_model=32, n_layer=2, d_state=64,
                             d_conv=4, expand=2, headdim=8)
        )
    else:
        print("\n  Skipping Mamba-2 — not available")

    # Final summary table
    print("\n\n" + "=" * 75)
    print("EXPERIMENT 13 — FINAL SUMMARY")
    print("=" * 75)
    print(f"  {'Model':<42} {'Gap':>8} {'SD':>6} "
          f"{'t-p':>8} {'W-p':>8} {'d':>6}  Sig")
    print("  " + "-" * 75)
    for r in results.values():
        agree = "✓" if r["sig_ttest"] == r["sig_wilcox"] else "△"
        print(f"  {r['name']:<42} {r['mean']:>+8.0f} {r['std']:>6.0f} "
              f"{r['p_ttest']:>8.3f} {r['p_wilcox']:>8.3f} "
              f"{r['cohens_d']:>6.2f}  {r['sig_ttest']} {agree}")

    print("\n  Reference from Exp04 (Paper 1):")
    print("    Transformer 1L: mean=-230, p=0.802 n.s., d=-0.28")
    print("    Transformer 2L: mean=-70,  p=0.731 n.s., d=-0.20")
    print()
    print("  Expected gradient (sequential constraint decreasing):")
    print("    LSTM > Mamba-1 > Mamba-2 > Transformer")
    print("  If Mamba-2 < Mamba-1: SSD design reduces sequential bias")
    print("  If Mamba-2 ≈ Mamba-1: selective gating dominates over SSD structure")
    print()

    return results


if __name__ == "__main__":
    run()
