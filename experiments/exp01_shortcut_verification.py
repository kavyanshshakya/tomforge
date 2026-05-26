# =============================================================================
# Experiment 01 — Shortcut Verification
# =============================================================================
# Measures first/mid/last container rates across all story generators.
# Shortcut-free generators should show uniform position distribution.
# =============================================================================

import random
import numpy as np
from src.config import ITOS
from src.data   import generate_fixed, generate_naive, generate_4char


def _check_shortcuts(gen_fn, n_samples=1200, fb_only=False):
    """
    Returns dict with first/mid/last shortcut rates on FB stories.
    If fb_only=False, also reports TB rates separately.
    """
    containers = {"Basket", "Box", "Cup", "Drawer"}

    fb_first = fb_mid = fb_last = fb_total = 0
    tb_first = tb_mid = tb_last = tb_total = 0

    for _ in range(n_samples):
        result = gen_fn()
        seq, ts = result[0], result[1]   # works for 2-tuple and 3-tuple
        toks = [ITOS.get(i, "") for i in seq]
        # Exclude BOS, answer token, EOS from container scan
        body = toks[1:-2]
        ans  = toks[-2]
        cs   = [t for t in body if t in containers]
        if len(cs) < 2: continue

        if ts == "FalseBelief":
            if cs[0]  == ans: fb_first += 1
            if cs[-1] == ans: fb_last  += 1
            if len(cs) > 1 and cs[1] == ans: fb_mid += 1
            fb_total += 1
        else:
            if cs[0]  == ans: tb_first += 1
            if cs[-1] == ans: tb_last  += 1
            if len(cs) > 1 and cs[1] == ans: tb_mid += 1
            tb_total += 1

    fb = {"first": fb_first / fb_total if fb_total else 0,
          "mid":   fb_mid   / fb_total if fb_total else 0,
          "last":  fb_last  / fb_total if fb_total else 0,
          "n": fb_total}
    tb = {"first": tb_first / tb_total if tb_total else 0,
          "mid":   tb_mid   / tb_total if tb_total else 0,
          "last":  tb_last  / tb_total if tb_total else 0,
          "n": tb_total}
    return {"fb": fb, "tb": tb}



def _check_2nd_order_shortcuts(n_samples: int = 1200) -> dict:
    """
    Verify Q2 positional shortcuts in generate_2nd_order() empirically.
    All heuristics should be near 0.333 (uniform across positions).
    """
    from src.data import generate_2nd_order
    containers = {"Basket", "Box", "Cup", "Drawer"}

    q2_first = q2_mid = q2_last = total = 0

    for _ in range(n_samples):
        toks_ids, _, variant = generate_2nd_order()
        if variant == "T":  # skip TrueBelief in shortcut check
            continue
        toks = [ITOS.get(i, "") for i in toks_ids]
        body = toks[1:-2]       # excludes BOS, Q2 answer, EOS
        ans  = toks[-2]         # Q2 answer
        cs   = [t for t in body if t in containers]
        if len(cs) < 2:
            continue

        if cs[0]  == ans: q2_first += 1
        if cs[-1] == ans: q2_last  += 1
        if len(cs) > 1 and cs[1] == ans: q2_mid += 1
        total += 1

    n = total or 1
    result = {
        "first": q2_first / n,
        "mid":   q2_mid   / n,
        "last":  q2_last  / n,
        "n":     total,
    }
    clean = all(v <= 0.50 for v in [result["first"], result["mid"], result["last"]])
    status = "✓ clean (all heuristics ≤ 0.50)" if clean else "✗ SHORTCUT DETECTED"
    print(f"  2nd-order Q2 shortcut check (n={total}):")
    print(f"    first={result['first']:.3f}  mid={result['mid']:.3f}  "
          f"last={result['last']:.3f}  {status}")
    return result

def run(n_samples: int = 1200, seed: int = 42) -> dict:
    from src.data import generate_partial_fix
    random.seed(seed); np.random.seed(seed)
    print("  Checking Q2 shortcut in generate_2nd_order...")
    q2_check = _check_2nd_order_shortcuts(n_samples)
    return {
        "fixed":        _check_shortcuts(generate_fixed,        n_samples),
        "partial_fix":  _check_shortcuts(generate_partial_fix,  n_samples),
        "naive":        _check_shortcuts(generate_naive,         n_samples),
        "4char":        _check_shortcuts(generate_4char,         n_samples),
        "2nd_order_q2": {"fb": q2_check, "tb": {"first":0,"mid":0,"last":0,"n":0}},
    }


def _row(label, r, key, display_name):
    d = r[key]
    if key == "fb":
        has_sc = any(v > 0.50 for v in [d["first"], d["mid"], d["last"]])
        status = "✗ SHORTCUT" if has_sc else "✓ clean"
    else:
        # TrueBelief: only flag first > 0.50 (exploitable cross-type shortcut).
        has_sc = d["first"] > 0.50
        status = "✗ SHORTCUT" if has_sc else "✓ structural"
    return (f"  {label:<22} {display_name:<14}"
            f"{d['first']:>8.3f} {d['mid']:>8.3f} {d['last']:>8.3f}"
            f"   {status}")


def print_results(results: dict):
    print("\n" + "=" * 75)
    print("EXPERIMENT 01 — Shortcut Verification")
    print("=" * 75)
    print(f"  {'Dataset':<22} {'Story type':<14}"
          f"{'First':>8} {'Mid':>8} {'Last':>8}   Status")
    print("  " + "-" * 72)

    for label, r in results.items():
        if label == "2nd_order_q2":
            continue   # printed separately below with dedicated formatting
        print(_row(label, r, "fb", "FalseBelief"))
        print(_row(label, r, "tb", "TrueBelief"))
        print()

    # 2nd-order Q2 separate row
    q2 = results.get("2nd_order_q2", {}).get("fb", {})
    if q2:
        has_sc = any(v > 0.50 for v in [q2.get("first",0), q2.get("mid",0), q2.get("last",0)])
        status = "✗ SHORTCUT" if has_sc else "✓ clean"
        print(f"  {'2nd_order_q2':<22} {'Q2 answer':<14}"
              f"{q2['first']:>8.3f} {q2['mid']:>8.3f} {q2['last']:>8.3f}   {status}")
        print()



if __name__ == "__main__":
    results = run()
    print_results(results)
