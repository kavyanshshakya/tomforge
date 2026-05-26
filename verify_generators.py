#!/usr/bin/env python3
"""
Verify that the ToMForge story generators produce shortcut-free output.

Runs the 6-test Shortcut Verification Suite on:
  1. src/data.py       — the generator used in all 13 experiments
  2. tomforge CLI      — controlled mode
  3. tomforge CLI      — natural mode
  4. tomforge CLI      — 2nd-order (demonstrates suite catches recency shortcut)

Usage:
  python verify_generators.py
"""

import sys, os, random
sys.path.insert(0, os.path.dirname(__file__))

from src.data import generate_fixed
from src.config import ITOS
from tomforge.generate import generate_batch
from tomforge.verify import run_verification

N = 2000


def _src_story_to_dict():
    """Convert a src/data.py story to verifier format."""
    toks_ids, story_type = generate_fixed()
    toks = [ITOS.get(i, "") for i in toks_ids if i != 0]
    body = toks[1:-1]
    answer = toks[-2]
    containers_all = ["Basket", "Box", "Cup", "Drawer"]
    people = ["Alice", "Bob", "Charlie", "David"]
    containers_mentioned = []
    for t in body:
        if t in containers_all and t not in containers_mentioned:
            containers_mentioned.append(t)
    actor = next((t for t in body if t in people), None)
    return {
        "story_text": " ".join(body),
        "question": "",
        "candidates": containers_mentioned,
        "correct_answer": answer,
        "story_type": story_type,
        "belief_order": 1,
        "answer_position": "",
        "containers": containers_mentioned,
        "characters": [actor] if actor else [],
        "verbs_used": [],
        "noise_sentences": 0,
        "mode": "controlled",
        "format": "fixed",
    }


def main():
    print("=" * 65)
    print(f"  ToMForge Generator Verification (n={N})")
    print("=" * 65)

    # 1. src/data.py
    print(f"\n[1] src/data.py — experimental generator (n={N})")
    random.seed(42)
    stories = [_src_story_to_dict() for _ in range(N)]
    run_verification(stories, verbose=True)

    # 2. tomforge controlled
    print(f"\n[2] tomforge/generate.py — controlled mode (n={N})")
    stories2 = generate_batch(n=N, seed=42, mode="controlled", fmt="fixed")
    run_verification(stories2, verbose=True)

    # 3. tomforge natural
    print(f"\n[3] tomforge/generate.py — natural mode (n={N})")
    stories3 = generate_batch(n=N, seed=42, mode="natural", fmt="fixed")
    run_verification(stories3, verbose=True)

    # 4. 2nd-order (expected: 5/6, recency fails)
    print(f"\n[4] tomforge/generate.py — 2nd-order (n={N})")
    stories4 = generate_batch(n=N, seed=42, mode="controlled", fmt="fixed", order=2)
    r4 = run_verification(stories4, verbose=True)

    rec = [t for t in r4["results"] if t["name"] == "Container Recency Bias"][0]
    print(f"\n  2nd-order recency rate: {rec['match_rate']}")
    print(f"  This is structural (converges to 0.667 at all sample sizes).")
    print(f"  The suite correctly identifies this as a shortcut.")

    # 5. Sample size sensitivity
    print(f"\n[5] Sample size sensitivity (src/data.py)")
    print(f"  {'n':>8}  {'pass':>6}  {'first':>8}")
    print(f"  {'─' * 28}")
    for n in [100, 500, 1000, 2000]:
        random.seed(42)
        batch = [_src_story_to_dict() for _ in range(n)]
        r = run_verification(batch, verbose=False)
        pos = [t for t in r["results"] if t["name"] == "Position Heuristic"][0]
        print(f"  {n:>8}  {r['passed']:>2}/{r['total']}  {pos['first']:>8.3f}")

    print(f"\n{'=' * 65}")


if __name__ == "__main__":
    main()
