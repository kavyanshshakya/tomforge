# =============================================================================
# Experiment 10 — Real ToMi Benchmark (Le et al., EMNLP 2019)
# Experiment 11 — Hi-ToM Benchmark (Wu et al., 2023)
# =============================================================================
import os
import re
import json
import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from collections import defaultdict
from src.config import STOI, ITOS, BLOCK_SIZE, RESULTS_DIR, TOMI_PATH, HITOM_PATH, DEVICE
from src.models import TinyTransformer
from src.train  import train, evaluate
from src.data   import generate_fixed, get_batch_fixed

# =============================================================================
# EXPERIMENT 10 — Real ToMi
# =============================================================================

def parse_tomi_file(txt_path: str, trace_path: str) -> list:
    """
    Parse bAbI-format ToMi story file and corresponding trace file.
    Returns list of story dicts: {"sentences": [...], "question": {...}, "trace": ""}
    """
    with open(txt_path)   as f: lines  = f.readlines()
    with open(trace_path) as f: traces = f.readlines()

    stories   = []
    current   = {"sentences": [], "question": None, "trace": ""}
    trace_idx = 0

    for line in lines:
        line = line.strip()
        if not line: continue
        num, content = line.split(" ", 1)
        num = int(num)
        if num == 1 and current["sentences"]:
            current["trace"] = (traces[trace_idx].strip()
                                if trace_idx < len(traces) else "")
            trace_idx += 1
            stories.append(current)
            current = {"sentences": [], "question": None, "trace": ""}
        if "\t" in content:
            parts = content.split("\t")
            current["question"] = {
                "text":   parts[0].strip(),
                "answer": parts[1].strip() if len(parts) > 1 else "",
            }
        else:
            current["sentences"].append(content)

    if current["sentences"]:
        current["trace"] = (traces[trace_idx].strip()
                            if trace_idx < len(traces) else "")
        stories.append(current)
    return stories

def load_tomi(data_path: str) -> dict | None:
    splits = {}
    for split in ["train", "val", "test"]:
        txt   = os.path.join(data_path, f"{split}.txt")
        trace = os.path.join(data_path, f"{split}.trace")
        if not os.path.exists(txt):
            print(f"  ToMi not found at {data_path}")
            print("  Run: cd ToMi && python main.py")
            return None
        splits[split] = parse_tomi_file(txt, trace)
        print(f"  Loaded {split}: {len(splits[split])} stories")
    return splits

def shortcut_analysis_tomi(stories: list, label: str) -> dict | None:
    """Check first/last container heuristic on ToMi stories."""
    first_fb = last_fb = total_fb = 0
    first_tb = last_tb = total_tb = 0

    for story in stories:
        q = story.get("question")
        if not q: continue
        answer = q["answer"].lower().strip()
        trace  = story.get("trace", "")
        text   = " ".join(story["sentences"]).lower()
        locs   = re.findall(r"(?:in|to|into) the (\w+)", text)
        if not locs: continue

        is_fb = "false" in trace.lower()
        is_tb = "true"  in trace.lower() and "false" not in trace.lower()

        if is_fb:
            total_fb += 1
            if locs[0]  == answer: first_fb += 1
            if locs[-1] == answer: last_fb  += 1
        elif is_tb:
            total_tb += 1
            if locs[0]  == answer: first_tb += 1
            if locs[-1] == answer: last_tb  += 1

    if total_fb == 0:
        print(f"  {label}: could not parse stories")
        return None

    print(f"\n  {label} (FB n={total_fb}, TB n={total_tb}):")
    print(f"    FalseBelief — first={first_fb/total_fb:.3f}  last={last_fb/total_fb:.3f}")
    if total_tb > 0:
        print(f"    TrueBelief  — first={first_tb/total_tb:.3f}  last={last_tb/total_tb:.3f}")
    return {
        "fb_first": first_fb / total_fb,
        "fb_last":  last_fb  / total_fb,
        "n_fb":     total_fb,
        "n_tb":     total_tb,
    }

def tokenise_tomi(story: dict) -> list | None:
    """Convert a ToMi story dict to token ids."""
    tokens = ["<BOS>"]
    for sent in story["sentences"]:
        words = [re.sub(r"[^a-z]", "", w.lower()) for w in sent.split()]
        tokens.extend([w for w in words if w])
        tokens.append(".")
    q = story.get("question")
    if not q: return None
    q_words = [re.sub(r"[^a-z]", "", w.lower()) for w in q["text"].split()]
    tokens.append("Q:")
    tokens.extend([w for w in q_words if w])
    tokens.append("?")
    tokens.append(q["answer"].lower().strip())
    tokens.append("<EOS>")
    if len(tokens) > BLOCK_SIZE: return None
    from src.config import add_token
    for t in tokens:
        add_token(t)
    return [STOI.get(t, STOI["<UNK>"]) for t in tokens]

def _make_tomi_gen(stories: list):
    def gen():
        for _ in range(200):
            story = random.choice(stories)
            seq   = tokenise_tomi(story)
            if seq is None: continue
            trace = story.get("trace", "")
            ts    = "FalseBelief" if "false" in trace.lower() else "TrueBelief"
            return seq, ts
        return [STOI["<BOS>"], STOI["<EOS>"]], "TrueBelief"
    return gen

def train_on_tomi(stories: list, n_seeds: int = 3) -> list:
    """Train Nano model on real ToMi stories."""
    from src.config import STOI

    def tomi_batch(batch_size=32):
        seqs, types = [], []
        attempts = 0
        while len(seqs) < batch_size and attempts < batch_size * 10:
            attempts += 1
            story = random.choice(stories)
            seq   = tokenise_tomi(story)
            if seq is None: continue
            trace = story.get("trace", "")
            ts    = "FalseBelief" if "false" in trace.lower() else "TrueBelief"
            seqs.append(seq); types.append(ts)
        B = len(seqs)
        x = torch.zeros((B, BLOCK_SIZE), dtype=torch.long)
        y = torch.zeros((B, BLOCK_SIZE), dtype=torch.long)
        for i, seq in enumerate(seqs):
            l = min(len(seq), BLOCK_SIZE)
            x[i, :l-1] = torch.tensor(seq[:l-1])
            y[i, :l-1] = torch.tensor(seq[1:l])
        return x.to(DEVICE), y.to(DEVICE), types

    print("  Pre-tokenising all stories to fix vocabulary...")
    _ = [tokenise_tomi(s) for s in stories]
    vocab_size = len(STOI)
    print(f"  Vocabulary size after ToMi tokenisation: {vocab_size}")

    tomi_gen = _make_tomi_gen(stories)
    results  = []

    for seed in range(n_seeds):
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        m = TinyTransformer(2, 2, 16)
        m.token_emb = torch.nn.Embedding(vocab_size, 16)
        m.head      = torch.nn.Linear(16, vocab_size)
        m = m.to(DEVICE)
        opt = optim.AdamW(m.parameters(), lr=5e-3, weight_decay=0.05)
        print(f"  Seed {seed+1}: training on real ToMi...")
        for step in range(2000):
            m.train()
            xb, yb, _ = tomi_batch(32)
            if xb.shape[0] == 0: continue
            logits = m(xb)
            loss   = F.cross_entropy(
                logits.view(-1, vocab_size), yb.view(-1), ignore_index=0)
            opt.zero_grad(); loss.backward(); opt.step()
        fb, tb = evaluate(m, gen_fn=tomi_gen, batch_size=200)
        print(f"    Final on real ToMi: FB={fb:.3f} TB={tb:.3f}")
        results.append({"fb": fb, "tb": tb})
    return results

def run_exp10() -> dict:
    print("\n" + "=" * 60)
    print("EXPERIMENT 10 — Real ToMi Benchmark")
    print("=" * 60)
    tomi = load_tomi(TOMI_PATH)
    if tomi is None:
        print("  SKIPPING: ToMi data not found")
        return {}
    sc        = shortcut_analysis_tomi(tomi["test"], "Real ToMi test set")
    print("\n  Training on real ToMi train set (3 seeds):")
    train_res = train_on_tomi(tomi["train"], n_seeds=3)
    return {"shortcut": sc, "train_results": train_res, "data": tomi}

# =============================================================================
# EXPERIMENT 11 — Hi-ToM
# =============================================================================

def load_hitom(data_path: str) -> list | None:
    """Load Hi-ToM JSON data. Handles both list and {data: [...]} formats."""
    if not os.path.exists(data_path):
        print(f"  Hi-ToM not found at {data_path}")
        return None
    stories = []
    for root, _, files in os.walk(data_path):
        for fname in sorted(files):
            if not fname.endswith(".json"): continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath) as f:
                    data = json.load(f)
                if isinstance(data, dict) and "data" in data:
                    data = data["data"]
                if isinstance(data, list):
                    stories.extend(data)
                    print(f"  Loaded {fname}: {len(data)} examples")
            except Exception as e:
                print(f"  Warning: could not load {fname}: {e}")
    if not stories:
        print("  No JSON data found in Hi-ToM directory")
        return None
    return stories

def shortcut_analysis_hitom(stories: list, label: str) -> dict | None:
    """
    Check positional shortcut in Hi-ToM stories.
    Hi-ToM has no belief_type field — infer from question text:
      reality:   'Where is X really?'
      1st_order: 'Where does [agent] think X is?'
      2nd_order: 'Where does [agent] think [agent] thinks X is?'
    Locations are underscore-joined (e.g. green_drawer, blue_pantry).
    Extracted via 'moved X to LOCATION' and 'is in LOCATION' patterns.
    """
    first_hit = mid_hit = last_hit = total = 0
    order_breakdown = defaultdict(int)

    for item in stories:
        if not isinstance(item, dict): continue
        story    = item.get("story", "")
        answer   = item.get("answer", "").strip().lower()
        question = item.get("question", "").lower()
        if not answer or not story: continue

        # Classify question type
        if "really" in question:
            qtype = "reality"
        elif question.count("think") >= 2:
            qtype = "2nd_order"
        elif "think" in question:
            qtype = "1st_order"
        else:
            qtype = "other"
        order_breakdown[qtype] += 1

        # Extract locations in order of first appearance
        locs = []
        seen = set()
        for line in story.split("\n"):
            for m in re.findall(
                    r"(?:moved \w+ to|is in|to the|in the|to) ([a-z]+_[a-z]+)",
                    line.lower()):
                if m not in seen:
                    locs.append(m)
                    seen.add(m)

        if len(locs) < 2: continue

        if locs[0]  == answer: first_hit += 1
        if locs[-1] == answer: last_hit  += 1
        if len(locs) > 1 and locs[1] == answer: mid_hit += 1
        total += 1

    if total == 0:
        print(f"  {label}: could not parse stories")
        return None

    first_r = first_hit / total
    mid_r   = mid_hit   / total
    last_r  = last_hit  / total
    max_r   = max(first_r, mid_r, last_r)

    print(f"\n  {label} (n={total}):")
    print(f"    first={first_r:.3f}  mid={mid_r:.3f}  last={last_r:.3f}")
    print(f"    Max heuristic={max_r:.3f} "
          f"({'SHORTCUT ✗' if max_r > 0.5 else 'clean ✓'})")
    print(f"    Question types: {dict(sorted(order_breakdown.items()))}")

    return {"first": first_r, "mid": mid_r, "last": last_r, "n": total}

def run_exp11() -> dict:
    print("\n" + "=" * 60)
    print("EXPERIMENT 11 — Hi-ToM Benchmark")
    print("=" * 60)
    stories = load_hitom(HITOM_PATH)
    if stories is None:
        print("  SKIPPING: Hi-ToM data not found")
        return {}
    sc = shortcut_analysis_hitom(stories, "Hi-ToM (all data)")
    return {"shortcut": sc}

# =============================================================================
# Combined benchmark comparison
# =============================================================================

def print_comparison(exp10: dict, exp11: dict, fixed_rate: float = 0.333):
    """
    Print shortcut rate comparison across all benchmarks.
    fixed_rate ~0.333 = random chance.
    """
    print("\n" + "=" * 65)
    print("BENCHMARK SHORTCUT COMPARISON")
    print("=" * 65)
    print("  Shortcut = first-container prediction rate on FalseBelief")
    print("  Random baseline = 0.333 (3 containers, uniform)\n")
    print(f"  {'Benchmark':<35} {'Shortcut Rate':>15}  Note")
    print("  " + "-" * 65)

    sc10 = exp10.get("shortcut") or {}
    sc11 = exp11.get("shortcut") or {}

    r10 = f"{sc10['fb_first']:.3f}" if sc10 and "fb_first" in sc10 else "n/a"
    r11 = f"{sc11['first']:.3f}"    if sc11 and "first"    in sc11 else "n/a"

    print(f"  {'Naive (broken baseline)':<35} {'1.000':>15}  ")
    print(f"  {'Real ToMi (Le et al. 2019)':<35} {r10:>15}  ")
    print(f"  {'Hi-ToM (Wu et al. 2023)':<35} {r11:>15}  ")
    print(f"  {'Fixed format':<35} {fixed_rate:>15.3f}  ")
