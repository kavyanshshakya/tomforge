# =============================================================================
# train.py — Training loop, evaluation, and convergence tracking
# =============================================================================

import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
import time
from src.config import STOI, ITOS, BLOCK_SIZE, DEVICE
from src.data   import get_batch_fixed, generate_fixed


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(model, gen_fn=None, batch_size: int = 500) -> tuple[float, float]:
    """
    Returns (fb_accuracy, tb_accuracy) on a fresh batch.
    gen_fn: callable returning (token_ids, story_type). Defaults to generate_fixed.
    """
    from src.data import _make_batch
    gen = gen_fn or generate_fixed
    model.eval()

    seqs, types = [], []
    for _ in range(batch_size):
        s, t = gen(); seqs.append(s); types.append(t)

    x = torch.zeros((batch_size, BLOCK_SIZE), dtype=torch.long)
    y = torch.zeros((batch_size, BLOCK_SIZE), dtype=torch.long)
    for i, seq in enumerate(seqs):
        l = min(len(seq), BLOCK_SIZE)
        x[i, :l-1] = torch.tensor(seq[:l-1])
        y[i, :l-1] = torch.tensor(seq[1:l])

    x, y = x.to(DEVICE), y.to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        preds  = torch.argmax(logits, dim=-1)

    cf = tf = ct = tt = 0
    for i in range(batch_size):
        last = (x[i] != 0).sum().item() - 2
        last = max(0, min(last, BLOCK_SIZE - 2))
        ok   = (preds[i, last] == y[i, last]).item()
        if types[i] == "FalseBelief": cf += ok; tf += 1
        else:                          ct += ok; tt += 1

    return (cf / tf if tf else 0.0), (ct / tt if tt else 0.0)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train(model, steps: int, lr: float,
          batch_fn=None, eval_fn=None,
          eval_every: int = 500,
          seed: int = 0,
          verbose: bool = True,
          label: str = "") -> dict:
    """
    Train model and return history dict.
    Returns: {"step": [], "fb": [], "tb": [], "loss": []}
    """
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    opt  = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    bfn  = batch_fn or get_batch_fixed
    efn  = eval_fn  or evaluate
    hist = {"step": [], "fb": [], "tb": [], "loss": []}
    t0   = time.time()

    for step in range(steps + 1):
        if step % eval_every == 0:
            fb, tb = efn(model)
            hist["step"].append(step)
            hist["fb"].append(fb)
            hist["tb"].append(tb)
            elapsed = time.time() - t0
            if verbose:
                tag = f"[{label}] " if label else ""
                print(f"  {tag}Step {step:>6}: "
                      f"FB={fb:.3f}  TB={tb:.3f}  ({elapsed:.0f}s)")

        if step == steps:
            break

        model.train()
        xb, yb, _ = bfn(32)
        logits     = model(xb)
        vocab_size = logits.shape[-1]
        loss       = F.cross_entropy(
            logits.view(-1, vocab_size), yb.view(-1), ignore_index=0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist["loss"].append(loss.item())

    return hist


# ---------------------------------------------------------------------------
# Convergence tracking
# ---------------------------------------------------------------------------
def convergence_step(hist: dict, threshold: float = 0.85) -> tuple[int, int]:
    """
    Returns (tb_step, fb_step): first step where each exceeds threshold.
    Returns (max_steps, max_steps) if never reached.
    """
    max_s  = hist["step"][-1] if hist["step"] else 3000
    tb_at  = fb_at = None
    for step, fb, tb in zip(hist["step"], hist["fb"], hist["tb"]):
        if tb_at is None and tb >= threshold: tb_at = step
        if fb_at is None and fb >= threshold: fb_at = step
        if tb_at and fb_at: break
    return (tb_at if tb_at is not None else max_s,
            fb_at if fb_at is not None else max_s)


# ---------------------------------------------------------------------------
# Shortcut measurement (used in scaling experiments)
# ---------------------------------------------------------------------------
def measure_shortcut_rate(model, gen_fn, n_samples: int = 400) -> float:
    """
    Measure how often model prediction matches first-container heuristic
    on FalseBelief stories. Rate near 1.0 = shortcut exploitation.
    n_samples controls total draws; ~50% will be FB so effective n ≈ n_samples/2.
    At n_samples=400 → ~200 FB stories → CI ±0.07. Use 600 for tighter CI.
    """
    containers = set(["Basket", "Box", "Cup", "Drawer"])
    matches = total = 0
    model.eval()
    with torch.no_grad():
        for _ in range(n_samples):
            seq, ts = gen_fn()
            if ts != "FalseBelief": continue
            toks = [ITOS.get(i, "") for i in seq]
            cs   = [t for t in toks[1:-2] if t in containers]
            if not cs: continue
            xt   = torch.zeros((1, BLOCK_SIZE), dtype=torch.long)
            l    = min(len(seq), BLOCK_SIZE)
            xt[0, :l-1] = torch.tensor(seq[:l-1])
            xt   = xt.to(DEVICE)
            pred = torch.argmax(model(xt), dim=-1)[0]
            # Match evaluate() exactly: (non-PAD count) - 2
            # xt has l-1 non-zero entries (EOS stripped), so last = l-3,
            # which is the position that predicts seq[l-2] = answer token.
            last = int((xt[0] != 0).sum().item()) - 2
            last = max(0, min(last, BLOCK_SIZE - 2))
            if ITOS.get(pred[last].item(), "") == cs[0]:
                matches += 1
            total += 1
    return matches / total if total else 0.0
