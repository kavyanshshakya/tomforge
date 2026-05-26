"""
Experiment 08 — Mechanistic Interpretability
=============================================
Tests how the model internally encodes belief information.

METHOD 1 — Linear probing (Elhage et al. 2021):
    Train a linear classifier on residual stream representations.
    If probe accuracy > 0.65, information is linearly encoded.

METHOD 2 — Aggregate attention analysis:
    Average attention weights from Q: token over 50 stories.
    Reveals which event types each head attends to.

METHOD 3 — Positional probing:
    Probe belief-type at every token position.
    Reveals when in the sequence belief info first emerges.

METHOD 4 — Causal head ablation (Vig et al. 2020):
    Mean ablation: replace each head's contribution with its dataset
    mean, keeping residual stream on-manifold.
    Measures which heads are causally important for FB vs TB.
"""

import torch
import torch.nn as nn
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model   import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing  import LabelEncoder

from src.config import STOI, ITOS, BLOCK_SIZE, RESULTS_DIR, DEVICE
from src.models import TinyTransformer
from src.train  import train, evaluate
from src.data   import generate_fixed


# ── Residual stream extractor ─────────────────────────────────────────────────
def extract_residual_stream(model: TinyTransformer, seq: list) -> dict:
    """
    Extract representations at three checkpoints:
      embedding        — after token + positional embedding
      layer0_post_attn — after self-attention + residual
      layer0_post_mlp  — after MLP + residual

    Uses pre-norm order (norm_first=True): norm before sublayer.
    Returns dict of {checkpoint: numpy array (T, D)}.
    """
    model.eval()
    residuals = {}
    with torch.no_grad():
        x    = torch.tensor(seq, dtype=torch.long).unsqueeze(0).to(DEVICE)
        T    = x.shape[1]
        mask = torch.triu(
            torch.ones(T, T, device=DEVICE) * float("-inf"), diagonal=1)

        tok = model.token_emb(x)
        pos = model.pos_emb(torch.arange(T, device=DEVICE))
        h   = tok + pos
        residuals["embedding"] = h.squeeze(0).cpu().numpy()

        for i, layer in enumerate(model.blocks.layers):
            normed   = layer.norm1(h)
            attn_out, _ = layer.self_attn(
                normed, normed, normed, attn_mask=mask,
                need_weights=True, average_attn_weights=False)
            h = h + attn_out
            residuals[f"layer{i}_post_attn"] = h.squeeze(0).cpu().numpy()

            normed  = layer.norm2(h)
            mlp_out = layer.linear2(
                layer.dropout(layer.activation(layer.linear1(normed))))
            h = h + mlp_out
            residuals[f"layer{i}_post_mlp"] = h.squeeze(0).cpu().numpy()

    return residuals


# ── Probe dataset ─────────────────────────────────────────────────────────────
def build_probe_dataset(model: TinyTransformer,
                        n: int = 500, seed: int = 42) -> dict:
    """Collect residual stream representations at Q: token position."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    checkpoints = ["embedding", "layer0_post_attn", "layer0_post_mlp"]
    dataset     = {cp: {"reps": [], "label_type": [], "label_ans": []}
                   for cp in checkpoints}
    collected   = 0

    while collected < n:
        seq, story_type = generate_fixed()
        toks  = [ITOS.get(i, "") for i in seq]
        q_idx = next((i for i, t in enumerate(toks) if t == "Q:"), None)
        if q_idx is None:
            continue

        answer     = toks[-2]
        label_type = 1 if story_type == "FalseBelief" else 0
        residuals  = extract_residual_stream(model, seq)

        for cp in checkpoints:
            if cp not in residuals:
                continue
            dataset[cp]["reps"].append(residuals[cp][q_idx])
            dataset[cp]["label_type"].append(label_type)
            dataset[cp]["label_ans"].append(answer)
        collected += 1

    return dataset


# ── Linear probing ────────────────────────────────────────────────────────────
def run_probing(dataset: dict) -> dict:
    """Run 5-fold cross-validated logistic regression probes."""
    le      = LabelEncoder()
    results = {}

    for cp, data in dataset.items():
        X      = np.array(data["reps"])
        y_type = np.array(data["label_type"])
        y_ans  = le.fit_transform(data["label_ans"])

        clf_type = LogisticRegression(max_iter=1000, random_state=42)
        acc_type = cross_val_score(clf_type, X, y_type, cv=5).mean()

        clf_ans  = LogisticRegression(max_iter=1000, random_state=42)
        acc_ans  = cross_val_score(clf_ans,  X, y_ans,  cv=5).mean()

        results[cp] = {"type_acc": acc_type, "ans_acc": acc_ans}

    return results


# ── Attention analysis ────────────────────────────────────────────────────────
def _token_category(tok: str) -> str:
    if tok in ["leaves", "exits", "sleeps"]: return "departure"
    if tok in ["returns"]:                   return "return"
    if tok in ["moves"]:                     return "move_action"
    if tok in ["stays"]:                     return "stay_action"
    if tok in ["puts"]:                      return "put_action"
    if tok in ["Basket", "Box", "Cup", "Drawer"]: return "container"
    if tok in ["Alice", "Bob", "Charlie", "David",
               "Priya", "Arjun", "Kavya", "Rohan"]: return "person"
    if tok in ["Q:", "Where", "does", "think", "is", "?"]: return "question"
    return "other"


def get_attention_maps(model: TinyTransformer, seq: list) -> list:
    """Extract per-head attention maps using pre-norm order."""
    model.eval()
    maps = []
    with torch.no_grad():
        x    = torch.tensor(seq, dtype=torch.long).unsqueeze(0).to(DEVICE)
        T    = x.shape[1]
        mask = torch.triu(torch.ones(T, T, device=DEVICE) * float("-inf"),
                          diagonal=1)
        tok = model.token_emb(x)
        pos = model.pos_emb(torch.arange(T, device=DEVICE))
        h   = tok + pos

        for layer in model.blocks.layers:
            normed   = layer.norm1(h)
            attn_out, attn_w = layer.self_attn(
                normed, normed, normed, attn_mask=mask,
                need_weights=True, average_attn_weights=False)
            maps.append(attn_w.squeeze(0).cpu())
            h = h + attn_out
            normed  = layer.norm2(h)
            mlp_out = layer.linear2(
                layer.dropout(layer.activation(layer.linear1(normed))))
            h = h + mlp_out
    return maps


def aggregate_attention(model: TinyTransformer, n_stories: int = 50) -> dict:
    """Aggregate Q: → token attention by event category, by story type."""
    CAT_NAMES = ["departure", "return", "move_action", "stay_action",
                 "put_action", "container", "person", "question", "other"]
    n_heads   = model.n_head

    agg = {("FB", h): {c: [] for c in CAT_NAMES} for h in range(n_heads)}
    agg.update({("TB", h): {c: [] for c in CAT_NAMES} for h in range(n_heads)})

    for _ in range(n_stories):
        for ts in ["FalseBelief", "TrueBelief"]:
            for _ in range(50):
                seq, t = generate_fixed()
                if t == ts:
                    break
            else:
                continue
            toks  = [ITOS.get(i, "") for i in seq]
            q_idx = next((i for i, t in enumerate(toks) if t == "Q:"), None)
            if q_idx is None:
                continue
            maps  = get_attention_maps(model, seq)
            label = "FB" if ts == "FalseBelief" else "TB"
            for h in range(n_heads):
                att = maps[0][h, q_idx, :q_idx + 1].numpy()
                for i, w in enumerate(att):
                    cat = _token_category(toks[i])
                    agg[(label, h)][cat].append(w)

    return agg


# ── Positional probing ────────────────────────────────────────────────────────
def positional_probing(model: TinyTransformer,
                       n: int = 600, max_pos: int = 40) -> list:
    """Probe belief-type accuracy at every token position."""
    pos_reps   = {p: [] for p in range(max_pos)}
    pos_labels = {p: [] for p in range(max_pos)}
    torch.manual_seed(0)
    np.random.seed(0)

    collected = 0
    while collected < n:
        seq, ts = generate_fixed()
        if len(seq) < 10 or len(seq) > BLOCK_SIZE - 2:
            continue
        label     = 1 if ts == "FalseBelief" else 0
        residuals = extract_residual_stream(model, seq)
        rep_mat   = residuals.get("layer0_post_mlp")
        if rep_mat is None:
            continue
        for pos in range(min(len(seq), max_pos)):
            pos_reps[pos].append(rep_mat[pos])
            pos_labels[pos].append(label)
        collected += 1

    accs = []
    for pos in range(max_pos):
        if len(pos_reps[pos]) < 30:
            accs.append(float("nan"))
            continue
        X = np.array(pos_reps[pos])
        y = np.array(pos_labels[pos])
        if len(set(y)) < 2:
            accs.append(float("nan"))
            continue
        clf    = LogisticRegression(max_iter=500, random_state=42)
        scores = cross_val_score(clf, X, y, cv=5)
        accs.append(scores.mean())

    return accs


# ── Head ablation ─────────────────────────────────────────────────────────────
def head_ablation(model: TinyTransformer, n_stories: int = 300) -> dict:
    """
    Causal head ablation using proper mean ablation (Vig et al. 2020).

    For each attention head, replace its contribution to the residual
    stream with the dataset mean activation, keeping inputs on-manifold.

    Method:
    1. Explicitly decompose Q/K/V projections and attention weights to
       compute each head's actual contribution to the residual stream
       over a reference dataset of 200 stories.
    2. Average contributions to get mean activation per head.
    3. Ablate by zeroing head h's W_out columns and adding mean as bias.
    4. Measure FB and TB accuracy drop vs. intact model.

    Returns dict: {head_idx: {baseline_fb, baseline_tb,
                               ablated_fb, ablated_tb,
                               drop_fb, drop_tb}}
    """
    import copy
    from src.data import get_batch_fixed

    model.eval()
    layer    = model.blocks.layers[0]
    d_model  = layer.self_attn.embed_dim
    n_heads  = model.n_head
    head_dim = d_model // n_heads

    # Step 1: compute per-head mean contributions over reference batch
    mean_acts = {}
    with torch.no_grad():
        xb, _, _ = get_batch_fixed(200)
        B, T     = xb.shape

        mask = torch.triu(
            torch.ones(T, T, device=xb.device) * float("-inf"), diagonal=1)

        tok    = model.token_emb(xb)
        pos    = model.pos_emb(torch.arange(T, device=xb.device))
        h_in   = tok + pos
        normed = layer.norm1(h_in)

        # Decompose in_proj into Q, K, V
        W_in = layer.self_attn.in_proj_weight   # [3*d_model, d_model]
        b_in = layer.self_attn.in_proj_bias      # [3*d_model] or None
        W_out = layer.self_attn.out_proj.weight  # [d_model, d_model]

        Q = normed @ W_in[:d_model].T
        K = normed @ W_in[d_model:2*d_model].T
        V = normed @ W_in[2*d_model:].T
        if b_in is not None:
            Q = Q + b_in[:d_model]
            K = K + b_in[d_model:2*d_model]
            V = V + b_in[2*d_model:]

        # Split into heads: [B, n_heads, T, head_dim]
        def split_heads(x):
            return x.reshape(B, T, n_heads, head_dim).transpose(1, 2)

        Q_h = split_heads(Q)
        K_h = split_heads(K)
        V_h = split_heads(V)

        # Compute attention weights with causal mask
        scale  = head_dim ** -0.5
        scores = (Q_h @ K_h.transpose(-2, -1)) * scale
        scores = scores + mask.unsqueeze(0).unsqueeze(0)
        attn_w = torch.softmax(scores, dim=-1)   # [B, n_heads, T, T]

        head_outs = attn_w @ V_h                 # [B, n_heads, T, head_dim]

        for h in range(n_heads):
            h_out   = head_outs[:, h, :, :]      # [B, T, head_dim]
            W_out_h = W_out[:, h*head_dim:(h+1)*head_dim]  # [d_model, head_dim]
            contrib = h_out @ W_out_h.T          # [B, T, d_model]
            mean_acts[h] = contrib.mean(dim=(0, 1))  # [d_model]

    # Step 2: baseline accuracy
    base_fb, base_tb = evaluate(model, batch_size=n_stories)

    # Step 3: ablate each head
    results = {}
    for h in range(n_heads):
        m_abl     = copy.deepcopy(model)
        layer_abl = m_abl.blocks.layers[0]
        mean_val  = mean_acts[h]                 # [d_model]

        with torch.no_grad():
            W = layer_abl.self_attn.out_proj.weight   # [d_model, d_model]
            W[:, h*head_dim:(h+1)*head_dim] = 0.0
            if layer_abl.self_attn.out_proj.bias is not None:
                layer_abl.self_attn.out_proj.bias.data += mean_val
            else:
                layer_abl.self_attn.out_proj.bias = \
                    torch.nn.Parameter(mean_val.clone())

        abl_fb, abl_tb = evaluate(m_abl, batch_size=n_stories)
        drop_fb = base_fb - abl_fb
        drop_tb = base_tb - abl_tb
        results[h] = {
            "baseline_fb": base_fb, "baseline_tb": base_tb,
            "ablated_fb":  abl_fb,  "ablated_tb":  abl_tb,
            "drop_fb":     drop_fb, "drop_tb":     drop_tb,
        }
        print(f"  Head {h} ablated: FB {base_fb:.3f}->{abl_fb:.3f} "
              f"(drop={drop_fb:+.3f})  "
              f"TB {base_tb:.3f}->{abl_tb:.3f} (drop={drop_tb:+.3f})")

    return results


# ── Main run ──────────────────────────────────────────────────────────────────
def run() -> dict:
    import json

    # Train Transformer_1L
    print("  Training Transformer_1L for mechanistic analysis...")
    torch.manual_seed(2)
    model = TinyTransformer(1, 2, 16).to(DEVICE)
    train(model, steps=3000, lr=5e-3, seed=2, eval_every=500, verbose=True)

    fb, tb = evaluate(model)
    print(f"  Final: FB={fb:.3f} TB={tb:.3f}")

    # Linear probing
    print("\n  Building probe dataset (500 stories)...")
    dataset   = build_probe_dataset(model, n=500)
    probe_res = run_probing(dataset)

    print("\n  Linear Probing Results:")
    print(f"  {'Checkpoint':<25} {'Belief Type':>12} {'Answer ID':>12}")
    print("  " + "-" * 52)
    for cp, r in probe_res.items():
        print(f"  {cp:<25} {r['type_acc']:>12.3f} {r['ans_acc']:>12.3f}")
    print(f"\n  Baselines: type=0.500, answer=0.250")

    # Attention analysis
    print("\n  Aggregating attention (50 stories x 2 types)...")
    agg  = aggregate_attention(model, n_stories=50)

    print("\n  Attention from Q: token by category:")
    cats = ["departure", "move_action", "stay_action"]
    for h in range(model.n_head):
        print(f"  Head {h}:")
        for cat in cats:
            fb_vals = agg[("FB", h)][cat]
            tb_vals = agg[("TB", h)][cat]
            fb_m = np.mean(fb_vals) if fb_vals else 0
            tb_m = np.mean(tb_vals) if tb_vals else float("nan")
            print(f"    {cat:<15}: FB={fb_m:.4f}  TB={tb_m:.4f}")

    # Positional probing
    print("\n  Running positional probing...")
    pos_accs = positional_probing(model, n=600)
    emergence = next(
        (i for i, a in enumerate(pos_accs)
         if not np.isnan(a) and a > 0.65), None)
    print(f"  Belief info first reliably encoded at position: {emergence}")

    # Head ablation
    print("\n  Running head ablation (mean ablation, Vig et al. 2020)...")
    abl_results = head_ablation(model, n_stories=300)

    print("\n  Head Ablation Summary (accuracy drop when head ablated):")
    print(f"  {'Head':<8} {'FB drop':>10} {'TB drop':>10}")
    print("  " + "-" * 52)
    for h, r in abl_results.items():
        print(f"  Head {h:<3}  {r['drop_fb']:>+10.3f} {r['drop_tb']:>+10.3f}")

    # Save positional probe data for figure generation
    with open(os.path.join(RESULTS_DIR, "exp08_pos_accs.json"), "w") as f:
        json.dump(
            [float(x) if x is not None and not (
                isinstance(x, float) and x != x) else None
             for x in pos_accs], f)
    print(f"  Saved positional probe data to results/exp08_pos_accs.json")

    return {
        "model":         model,
        "probing":       probe_res,
        "attention":     agg,
        "pos_accs":      pos_accs,
        "emergence_pos": emergence,
        "ablation":      abl_results,
    }


if __name__ == "__main__":
    run()
