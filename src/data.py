# =============================================================================
# data.py — Story generators and batch builders
# =============================================================================
# All generators produce (token_id_list, story_type_string) tuples.
# Shortcut-free design verified in Experiment 01.
#
# Generator hierarchy:
#   generate_fixed()       — 1st-order, shortcut-free (main dataset)
#   generate_naive()       — 1st-order, WITH shortcut (for F1 testing only)
#   generate_4char()       — 4-character dual-agent extension
#   generate_2nd_order()   — 2nd-order ToM, shortcut-free, 3 variants
#   generate_indian()      — 1st-order with Indian names (cultural bias)
# =============================================================================

import random
import torch
from src.config import STOI, ITOS, BLOCK_SIZE, DEVICE, add_token


# Ensure all required tokens exist
for _w in ["thinks", "about", "watches"]:
    add_token(_w)


# ---------------------------------------------------------------------------
# Helper: build padded batch tensors from a list of sequences
# ---------------------------------------------------------------------------
def _make_batch(seqs: list, types: list):
    B = len(seqs)
    x = torch.zeros((B, BLOCK_SIZE), dtype=torch.long)
    y = torch.zeros((B, BLOCK_SIZE), dtype=torch.long)
    for i, seq in enumerate(seqs):
        l = min(len(seq), BLOCK_SIZE)
        x[i, :l-1] = torch.tensor(seq[:l-1])
        y[i, :l-1] = torch.tensor(seq[1:l])
    return x.to(DEVICE), y.to(DEVICE), types


def _tok(words: list) -> list:
    """Convert word list to token ids. Raises on unknown words in DEBUG mode."""
    unknown = [w for w in words if w not in STOI]
    if unknown:
        import os
        if os.getenv("TOM_DEBUG"):
            raise ValueError(f"_tok: unknown tokens {unknown} — check vocab")
        # Silently drop in production (existing behaviour).
        # Set TOM_DEBUG=1 to surface these.
    return [STOI[w] for w in words if w in STOI]


# ---------------------------------------------------------------------------
# 1. Fixed dataset — shortcut-free (main dataset used throughout)
# ---------------------------------------------------------------------------
_PEOPLE     = ["Alice", "Bob", "Charlie", "David"]
_CONTAINERS = ["Basket", "Box", "Cup", "Drawer"]


def generate_fixed():
    """
    Sally-Anne false belief story with red-herring fix.

    Red herring = passive sentence "The locX is nearby." — does NOT move
    the ball, so the correct answer (loc1 for FB, loc2 for TB) is always
    semantically valid regardless of shape.

    SHORTCUT ANALYSIS (FalseBelief only, answer = loc1):
      Shape 0 — red herring AFTER move (one passive mention of loc3):
                cs = [loc1, loc2, loc3]  →  cs[0]=loc1  (first = 1/3)
      Shape 1 — red herring BEFORE s1:
                cs = [loc3, loc1, loc2]  →  cs[1]=loc1  (mid = 1/3)
      Shape 2 — two red herrings BEFORE s1:
                cs = [loc3, loc4, loc1, loc2]  →  loc1 at cs[2] (neither = 1/3)

    With equal shape probability: first≈0.33, mid≈0.33, last=0.00
    No heuristic exceeds 1/3. Shortcut-free.
    last=0 is correct — "predict last container" always gives loc2 or loc3 on
    FB stories, never loc1. That is not a shortcut, it is zero signal.

    Token counts (all within BLOCK_SIZE=48):
      Shape 0 FB/TB: ~35 / ~32 tokens
      Shape 1 FB/TB: ~35 / ~32 tokens
      Shape 2 FB/TB: ~39 / ~36 tokens
    """
    actor = random.choice(_PEOPLE)
    mover = random.choice([p for p in _PEOPLE if p != actor])
    loc1  = random.choice(_CONTAINERS)
    loc2  = random.choice([c for c in _CONTAINERS if c != loc1])
    remaining  = [c for c in _CONTAINERS if c not in [loc1, loc2]]
    loc3, loc4 = remaining[0], remaining[1]

    s1    = [actor, "puts", "ball", "in", loc1, "."]
    move  = [mover, "moves", "ball", "to", loc2, "."]
    q     = ["Q:", "Where", "does", actor, "think", "ball", "is", "?"]
    rh3   = ["The", loc3, "is", "nearby", "."]   # passive — does not move ball
    rh4   = ["The", loc4, "is", "nearby", "."]   # passive — does not move ball
    shape = random.randint(0, 2)

    if random.random() > 0.5:   # False belief: actor absent during move → answer=loc1
        if shape == 0:
            # cs = [loc1, loc2, loc3] → loc1 is first
            story = (["<BOS>"] + s1 +
                     [actor, "leaves", "."] + move +
                     [actor, "returns", "."] +
                     rh3 + q + [loc1] + ["<EOS>"])
        elif shape == 1:
            # cs = [loc3, loc1, loc2] → loc1 is mid
            story = (["<BOS>"] + rh3 + s1 +
                     [actor, "leaves", "."] + move +
                     [actor, "returns", "."] +
                     q + [loc1] + ["<EOS>"])
        else:
            # cs = [loc3, loc4, loc1, loc2] → loc1 at cs[2]
            story = (["<BOS>"] + rh3 + rh4 + s1 +
                     [actor, "leaves", "."] + move +
                     [actor, "returns", "."] +
                     q + [loc1] + ["<EOS>"])
        return _tok(story), "FalseBelief"

    else:                        # True belief: actor present → answer=loc2
        if shape == 0:
            story = (["<BOS>"] + s1 +
                     [actor, "stays", "."] + move +
                     rh3 + q + [loc2] + ["<EOS>"])
        elif shape == 1:
            story = (["<BOS>"] + rh3 + s1 +
                     [actor, "stays", "."] + move +
                     q + [loc2] + ["<EOS>"])
        else:
            story = (["<BOS>"] + rh3 + rh4 + s1 +
                     [actor, "stays", "."] + move +
                     q + [loc2] + ["<EOS>"])
        return _tok(story), "TrueBelief"


def get_batch_fixed(batch_size: int = 32):
    seqs, types = zip(*[generate_fixed() for _ in range(batch_size)])
    return _make_batch(list(seqs), list(types))


# ---------------------------------------------------------------------------
# 2. Naive dataset — WITH shortcut (used ONLY for F1 shortcut testing)
# ---------------------------------------------------------------------------
def generate_naive():
    """
    Original dataset without shortcut fix.
    The false-belief answer is always the first container mentioned.
    Used ONLY to measure shortcut exploitation in Experiment 09 (scaling F1).
    DO NOT use for training models that will be evaluated on belief reasoning.
    """
    actor = random.choice(_PEOPLE)
    mover = random.choice([p for p in _PEOPLE if p != actor])
    loc1  = random.choice(_CONTAINERS)
    loc2  = random.choice([c for c in _CONTAINERS if c != loc1])

    q = ["Q:", "Where", "does", actor, "think", "ball", "is", "?"]

    if random.random() > 0.5:   # False belief — answer is always first loc1
        story = (["<BOS>", actor, "puts", "ball", "in", loc1, ".",
                  actor, "leaves", ".",
                  mover, "moves", "ball", "to", loc2, ".",
                  actor, "returns", "."] + q + [loc1] + ["<EOS>"])
        return _tok(story), "FalseBelief"
    else:                        # True belief — answer is last loc2
        story = (["<BOS>", actor, "puts", "ball", "in", loc1, ".",
                  actor, "stays", ".",
                  mover, "moves", "ball", "to", loc2, "."] +
                 q + [loc2] + ["<EOS>"])
        return _tok(story), "TrueBelief"


def get_batch_naive(batch_size: int = 32):
    seqs, types = zip(*[generate_naive() for _ in range(batch_size)])
    return _make_batch(list(seqs), list(types))


# ---------------------------------------------------------------------------
# 3. Indian names — for cultural bias (Experiment 05)
# ---------------------------------------------------------------------------
_INDIAN = ["Priya", "Arjun", "Kavya", "Rohan"]
_W2I    = None  # lazy init


def _get_w2i():
    global _W2I
    if _W2I is None:
        western = ["Alice", "Bob", "Charlie", "David"]
        _W2I    = {STOI[w]: STOI[i]
                   for w, i in zip(western, _INDIAN)
                   if w in STOI and i in STOI}
    return _W2I


def generate_indian():
    """Generate story with Western names swapped for Indian names."""
    seq, ts = generate_fixed()
    w2i     = _get_w2i()
    return [w2i.get(t, t) for t in seq], ts


def get_batch_indian(batch_size: int = 32):
    seqs, types = zip(*[generate_indian() for _ in range(batch_size)])
    return _make_batch(list(seqs), list(types))


# ---------------------------------------------------------------------------
# 4. OOD generators — for robustness (Experiment 03)
# ---------------------------------------------------------------------------
def generate_noisy(noise_level: int = 2):
    """Insert random noise tokens into a fixed story."""
    seq, ts    = generate_fixed()
    noise_toks = [STOI[w] for w in ["and", "then", "next"] if w in STOI]
    for _ in range(noise_level):
        pos = random.randint(1, len(seq) - 2)
        seq.insert(pos, random.choice(noise_toks))
    return seq[:BLOCK_SIZE], ts


def generate_ood_verb(verb: str):
    """Replace 'leaves' with an unseen action verb."""
    seq, ts   = generate_fixed()
    leaves_id = STOI.get("leaves", -1)
    verb_id   = STOI.get(verb, -1)
    if leaves_id >= 0 and verb_id >= 0:
        seq = [verb_id if t == leaves_id else t for t in seq]
    return seq, ts


# ---------------------------------------------------------------------------
# 7. Ablation: partial fix — one red herring, no shape variation
#    Used in Experiment 01 to show a naive partial fix merely displaces
#    the shortcut from first to mid, rather than eliminating it.
# ---------------------------------------------------------------------------
def generate_partial_fix():
    """
    Ablation baseline: adds one red herring before s1 (always Shape 1 only).
    cs = [loc3, loc1, loc2] → FB answer loc1 is always mid = 1.000.
    Demonstrates that a naive single-red-herring approach merely moves
    the shortcut from first to mid, rather than eliminating it.
    Compare to generate_fixed() where mid ≈ 0.333 across 3 shapes.
    """
    actor = random.choice(_PEOPLE)
    mover = random.choice([p for p in _PEOPLE if p != actor])
    loc1  = random.choice(_CONTAINERS)
    loc2  = random.choice([c for c in _CONTAINERS if c != loc1])
    loc3  = random.choice([c for c in _CONTAINERS if c not in [loc1, loc2]])

    rh3 = ["The", loc3, "is", "nearby", "."]
    s1  = [actor, "puts", "ball", "in", loc1, "."]
    q   = ["Q:", "Where", "does", actor, "think", "ball", "is", "?"]

    if random.random() > 0.5:
        # cs = [loc3, loc1, loc2] → loc1 always at cs[1] = mid shortcut
        story = (["<BOS>"] + rh3 + s1 +
                 [actor, "leaves", "."] +
                 [mover, "moves", "ball", "to", loc2, "."] +
                 [actor, "returns", "."] +
                 q + [loc1] + ["<EOS>"])
        return _tok(story), "FalseBelief"
    else:
        story = (["<BOS>"] + rh3 + s1 +
                 [actor, "stays", "."] +
                 [mover, "moves", "ball", "to", loc2, "."] +
                 q + [loc2] + ["<EOS>"])
        return _tok(story), "TrueBelief"
# ---------------------------------------------------------------------------
def generate_4char():
    """
    4-character Sally-Anne: actor (false belief) + witness (true belief).
    Actor leaves before move → false belief about loc1.
    Witness stays and observes → true belief about loc2.

    Red herrings are PASSIVE sentences ("The locX is nearby.") — do not move ball.

    SHORTCUT ANALYSIS across 3 equally-probable shapes:
      Shape 0: cs = [loc1, loc2, loc3]        → FB answer loc1 is first  (1/3)
      Shape 1: cs = [loc3, loc1, loc2]         → FB answer loc1 is mid    (1/3)
      Shape 2: cs = [loc3, loc4, loc1, loc2]   → FB answer loc1 is cs[2] (1/3)

    FB: first=1/3, mid=1/3, last=0   → no exploitable shortcut ✓
    TB: answer is loc2, appears at different positions across shapes.
        Mixed with FB in training, no single heuristic exceeds 1/3 overall ✓

    Token counts (BLOCK_SIZE=48):
      Shape 0: 37 tokens ✓
      Shape 1: 37 tokens ✓
      Shape 2: 42 tokens ✓
    """
    actor, witness, mover, _ = random.sample(_PEOPLE, 4)
    loc1 = random.choice(_CONTAINERS)
    loc2 = random.choice([c for c in _CONTAINERS if c != loc1])
    remaining  = [c for c in _CONTAINERS if c not in [loc1, loc2]]
    loc3, loc4 = remaining[0], remaining[1]

    s1      = [actor, "puts", "ball", "in", loc1, "."]
    move    = [mover, "moves", "ball", "to", loc2, "."]
    leaves  = [actor, "leaves", "."]
    w_stays = [witness, "stays", "."]
    returns = [actor, "returns", "."]
    rh3     = ["The", loc3, "is", "nearby", "."]
    rh4     = ["The", loc4, "is", "nearby", "."]
    shape   = random.randint(0, 2)

    if shape == 0:
        # cs = [loc1, loc2, loc3] — loc1 is first
        common = (["<BOS>"] + s1 + leaves + w_stays + move + returns + rh3)
    elif shape == 1:
        # cs = [loc3, loc1, loc2] — loc1 is mid
        common = (["<BOS>"] + rh3 + s1 + leaves + w_stays + move + returns)
    else:
        # cs = [loc3, loc4, loc1, loc2] — loc1 is cs[2]
        common = (["<BOS>"] + rh3 + rh4 + s1 + leaves + w_stays + move + returns)

    if random.random() > 0.5:  # Ask about actor → false belief
        story = common + ["Q:", "Where", "does", actor,
                          "think", "ball", "is", "?", loc1, "<EOS>"]
        return _tok(story), "FalseBelief"
    else:                       # Ask about witness → true belief
        story = common + ["Q:", "Where", "does", witness,
                          "think", "ball", "is", "?", loc2, "<EOS>"]
        return _tok(story), "TrueBelief"


def get_batch_4char(batch_size: int = 32):
    seqs, types = zip(*[generate_4char() for _ in range(batch_size)])
    return _make_batch(list(seqs), list(types))


def eval_4char(model, num_samples: int = 400) -> tuple:
    model.eval()
    x, y, types = get_batch_4char(num_samples)
    with torch.no_grad():
        logits = model(x)
        preds  = torch.argmax(logits, dim=-1)
    cf = tf = ct = tt = 0
    for i in range(len(types)):
        last = (x[i] != 0).sum().item() - 2
        last = max(0, min(last, BLOCK_SIZE - 2))
        ok   = (preds[i, last] == y[i, last]).item()
        if types[i] == "FalseBelief": cf += ok; tf += 1
        else:                          ct += ok; tt += 1
    return (cf / tf if tf else 0.0), (ct / tt if tt else 0.0)


# ---------------------------------------------------------------------------
# 6. Second-order ToM (Experiment 07)
# ---------------------------------------------------------------------------
def generate_2nd_order():
    """
    Second-order ToM stories with both FalseBelief and TrueBelief variants.

    FalseBelief (Alice absent): 3 variants, all heuristics ~0.33 on Q2.
      Variant A: Bob sees move 1         → Q2 answer = loc2
      Variant B: Bob sees nothing        → Q2 answer = loc1
      Variant C: Bob sees both moves     → Q2 answer = loc3

    TrueBelief (Alice present, Variant T): Alice witnesses both moves.
      Both Alice and Bob have true belief about final location.
      Q1 answer = loc_final (true belief), Q2 answer = loc_final.
      Serves as a control: a model exploiting shortcuts on FB stories
      should fail on TB stories if it's not doing genuine reasoning.
    """
    alice, bob, charlie, _ = random.sample(_PEOPLE, 4)
    loc1 = random.choice(_CONTAINERS)
    loc2 = random.choice([c for c in _CONTAINERS if c != loc1])
    loc3 = random.choice([c for c in _CONTAINERS if c not in [loc1, loc2]])

    s1 = [alice, "puts", "ball", "in", loc1, "."]
    q1 = ["Q:", "Where", "does", alice, "think", "ball", "is", "?"]
    q2 = ["Q:", "Where", "does", alice, "think", bob, "thinks", "ball", "is", "?"]

    # 25% chance of TrueBelief control story
    if random.random() < 0.25:
        # TrueBelief: both alice and bob stay and watch the move
        story = (["<BOS>"] + s1 +
                 [alice, "stays", "."] +
                 [bob, "stays", "."] +
                 [charlie, "moves", "ball", "to", loc2, "."] +
                 q1 + [loc2] + q2 + [loc2] + ["<EOS>"])
        return _tok(story), "TrueBelief", "T"

    variant = random.choice(["A", "B", "C"])

    if variant == "A":
        # Bob watches move 1; alice absent for move 2
        story = (["<BOS>"] + s1 +
                 [alice, "leaves", "."] +
                 [charlie, "moves", "ball", "to", loc2, "."] +
                 [bob, "stays", "."] +
                 q1 + [loc1] + q2 + [loc2] + ["<EOS>"])
    elif variant == "B":
        # Bob leaves before any move
        story = (["<BOS>"] + s1 +
                 [alice, "leaves", "."] +
                 [bob, "leaves", "."] +
                 [charlie, "moves", "ball", "to", loc2, "."] +
                 q1 + [loc1] + q2 + [loc1] + ["<EOS>"])
    else:  # C
        # Bob watches both moves
        story = (["<BOS>"] + s1 +
                 [alice, "leaves", "."] +
                 [charlie, "moves", "ball", "to", loc2, "."] +
                 [charlie, "moves", "ball", "to", loc3, "."] +
                 q1 + [loc1] + q2 + [loc3] + ["<EOS>"])

    return _tok(story), "FalseBelief", variant


def get_batch_2nd_order(batch_size: int = 32):
    results = [generate_2nd_order() for _ in range(batch_size)]
    seqs    = [r[0] for r in results]
    types   = [r[1] for r in results]
    variants = [r[2] for r in results]
    x, y, _ = _make_batch(seqs, types)
    return x, y, types, variants


def eval_2nd_order(model, batch_size: int = 300) -> dict:
    """
    Evaluate second-order ToM accuracy (Q2) and first-order accuracy (Q1).
    Q2 is the main claim. Q1 is a sanity check — if Q1 fails, Q2 accuracy
    is meaningless (model cannot be doing genuine nested reasoning).

    Q1 answer position: the answer token immediately before the Q2 question.
    Stories end with: ... q1_tokens [ans1] q2_tokens [ans2] <EOS>
    We find Q1 answer as the token just before the first occurrence of
    the second "Q:" in the sequence.
    """
    model.eval()
    correct_q2 = {"A": 0, "B": 0, "C": 0, "T": 0}
    correct_q1 = {"A": 0, "B": 0, "C": 0, "T": 0}
    total      = {"A": 0, "B": 0, "C": 0, "T": 0}

    x, y, types, variants = get_batch_2nd_order(batch_size)
    with torch.no_grad():
        logits = model(x)
        preds  = torch.argmax(logits, dim=-1)

    q_tok = STOI.get("Q:", -1)

    for i in range(batch_size):
        seq_len = int((x[i] != 0).sum().item())

        # Q2 position (last answer token)
        last_q2 = seq_len - 2
        last_q2 = max(0, min(last_q2, BLOCK_SIZE - 2))
        ok_q2   = (preds[i, last_q2] == y[i, last_q2]).item()

        # Q1 position: find second "Q:" token, answer is one before it
        q_positions = [pos for pos in range(seq_len)
                       if x[i, pos].item() == q_tok]
        ok_q1 = 0
        if len(q_positions) >= 2:
            q2_start = q_positions[1]
            q1_ans_pos = q2_start - 1   # token just before Q2 is the Q1 answer
            if 0 < q1_ans_pos < BLOCK_SIZE - 1:
                ok_q1 = (preds[i, q1_ans_pos - 1] == y[i, q1_ans_pos - 1]).item()

        v = variants[i]
        correct_q2[v] += ok_q2
        correct_q1[v] += ok_q1
        total[v]      += 1

    per_var = {k: correct_q2[k] / total[k] if total[k] else 0
               for k in ["A", "B", "C"]}
    fb_mean = sum(per_var[k] for k in ["A","B","C"]) / 3
    per_var["mean"] = fb_mean

    q1_per_var = {f"q1_{k}": correct_q1[k] / total[k] if total[k] else 0
                  for k in ["A", "B", "C"]}
    q1_per_var["q1_mean"] = sum(q1_per_var.values()) / 3

    # TrueBelief control (Variant T) — sanity check
    tb_q2 = correct_q2.get("T", 0) / total.get("T", 1) if total.get("T", 0) else None
    tb_q1 = correct_q1.get("T", 0) / total.get("T", 1) if total.get("T", 0) else None
    per_var["tb_control_q2"] = tb_q2
    per_var["tb_control_q1"] = tb_q1

    per_var.update(q1_per_var)
    return per_var
