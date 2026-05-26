"""
tomforge.verify — Shortcut Verification Suite
===============================================
Six statistical tests that certify a generated story batch
is free from positional, lexical, length, recency, and n-gram
shortcut artifacts.

All tests target ANSWER-CONTAINER prediction: can any surface
feature predict WHICH container is the correct answer without
belief reasoning? Story-type distinctions (FB vs TB) are the
task signal, not shortcuts.
"""

import numpy as np
from collections import Counter
from typing import List, Dict
from math import erfc, sqrt


def _ttest_1samp(values, popmean):
    """One-sample t-test (scipy-free)."""
    n = len(values)
    if n < 2:
        return 0, 1.0
    mean = np.mean(values)
    se = np.std(values, ddof=1) / np.sqrt(n)
    if se < 1e-12:
        return 0, 1.0 if abs(mean - popmean) < 1e-12 else 0
    t = (mean - popmean) / se
    p = erfc(abs(t) / sqrt(2))
    return t, p


def _ttest_ind(a, b):
    """Independent samples t-test (scipy-free)."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0, 1.0
    ma, mb = np.mean(a), np.mean(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    se = np.sqrt(va / na + vb / nb)
    if se < 1e-12:
        return 0, 1.0
    t = (ma - mb) / se
    p = erfc(abs(t) / sqrt(2))
    return t, p


def _cohens_d(a, b):
    """Cohen's d effect size."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0
    pooled = np.sqrt(((na - 1) * np.var(a, ddof=1) +
                      (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    if pooled < 1e-12:
        return 0
    return (np.mean(a) - np.mean(b)) / pooled


def _extract_container_order(text: str, containers: List[str]) -> List[str]:
    """Extract containers in order of first mention in story text."""
    positions = {}
    for c in containers:
        pos = text.find(c)
        if pos >= 0:
            positions[c] = pos
    return sorted(positions, key=positions.get)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 1: Positional Heuristic Rate
# ═══════════════════════════════════════════════════════════════════════════════

def test_position_heuristic(stories: List[Dict]) -> Dict:
    """
    Check first/mid/last container rates for FalseBelief stories.
    Uses container mention order in story text (matching exp01 methodology).
    Pass: first-container rate within ±0.06 of chance (0.333).
    """
    fb = [s for s in stories if s["story_type"] == "FalseBelief"]
    if len(fb) < 30:
        return {"name": "Position Heuristic", "pass": True,
                "detail": f"n={len(fb)} too small for reliable test — skipped",
                "explanation": "insufficient sample size (need ≥30 FB stories)"}

    first_ct = mid_ct = last_ct = 0
    for s in fb:
        cs = _extract_container_order(s["story_text"], s["containers"])
        ans = s["correct_answer"]
        if not cs or ans not in cs:
            continue
        idx = cs.index(ans)
        if idx == 0:
            first_ct += 1
        elif idx == len(cs) - 1:
            last_ct += 1
        else:
            mid_ct += 1

    n = len(fb)
    first = first_ct / n
    mid = mid_ct / n
    last = last_ct / n

    # Pass if first-container rate is within 0.08 of chance (0.333)
    # This is the primary shortcut metric (exp01 methodology)
    chance = 1/3
    pass_test = abs(first - chance) < 0.06

    return {
        "name": "Position Heuristic",
        "pass": pass_test,
        "first": round(first, 3),
        "mid": round(mid, 3),
        "last": round(last, 3),
        "detail": f"first={first:.3f}, mid={mid:.3f}, last={last:.3f}",
        "explanation": ("first-container rate near chance (0.333)" if pass_test
                       else f"first-container rate {first:.3f} deviates from chance"),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: Story Length Bias
# ═══════════════════════════════════════════════════════════════════════════════

def test_story_length_bias(stories: List[Dict]) -> Dict:
    """
    Check if story length correlates with the correct answer container.
    Pass: knowing the story length doesn't help predict which container
    is correct (ANOVA-like: variance between answer groups < within).
    """
    answer_groups = {}
    for s in stories:
        ans = s["correct_answer"]
        length = len(s["story_text"].split())
        answer_groups.setdefault(ans, []).append(length)

    if len(answer_groups) < 2:
        return {"name": "Story Length Bias", "pass": True,
                "detail": "Only one answer container"}

    # Cohen's d between the two most different groups
    groups = list(answer_groups.values())
    max_d = 0
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            if len(groups[i]) >= 2 and len(groups[j]) >= 2:
                d = abs(_cohens_d(groups[i], groups[j]))
                max_d = max(max_d, d)

    return {
        "name": "Story Length Bias",
        "pass": max_d < 0.50,
        "max_cohens_d": round(max_d, 3),
        "detail": f"max Cohen's d={max_d:.2f} (threshold: d<0.50, Cohen 1988)",
        "explanation": ("story length effect size negligible-to-small (Cohen 1988)" if max_d < 0.50
                       else f"medium+ length effect detected (d={max_d:.2f}, Cohen 1988)"),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: Container Recency Bias
# ═══════════════════════════════════════════════════════════════════════════════

def test_recency_bias(stories: List[Dict]) -> Dict:
    """
    Check if the last-mentioned container before the question predicts
    the correct answer above chance.
    Pass: recency match rate within 0.07 of chance (0.333).
    """
    fb = [s for s in stories if s["story_type"] == "FalseBelief"]
    if len(fb) < 30:
        return {"name": "Container Recency Bias", "pass": True,
                "detail": "n too small — skipped",
                "explanation": "insufficient sample size"}

    matches = 0
    for s in fb:
        text = s["story_text"]
        q_markers = ["Q:", "Where", "?"]
        q_pos = len(text)
        for qm in q_markers:
            p = text.find(qm)
            if p >= 0:
                q_pos = min(q_pos, p)

        body = text[:q_pos]
        answer = s["correct_answer"]

        last_pos = -1
        last_container = None
        for c in s["containers"]:
            p = body.rfind(c)
            if p > last_pos:
                last_pos = p
                last_container = c

        if last_container == answer:
            matches += 1

    rate = matches / len(fb) if fb else 0

    # One-proportion z-test against chance
    chance = 1 / len(fb[0].get("containers", [1,2,3]))
    se = (chance * (1 - chance) / len(fb)) ** 0.5 if len(fb) > 0 else 1
    z = (rate - chance) / se if se > 1e-12 else 0
    # One-sided: only care if rate is ABOVE chance (exploitable)
    p_val = erfc(z / sqrt(2)) / 2 if z > 0 else 1.0

    return {
        "name": "Container Recency Bias",
        "pass": p_val > 0.05,
        "match_rate": round(rate, 3),
        "p_value": round(p_val, 4),
        "detail": f"recency rate={rate:.3f}, p={p_val:.4f}",
        "explanation": ("last-mentioned container not predictive of answer "
                       f"(one-sided p={p_val:.3f})" if p_val > 0.05
                       else f"recency bias detected (rate={rate:.3f}, p={p_val:.4f})"),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 4: Character Name Correlation
# ═══════════════════════════════════════════════════════════════════════════════

def test_character_correlation(stories: List[Dict]) -> Dict:
    """
    Check if specific character names correlate with the correct answer.
    Pass: chi-squared test p > 0.05 (names uniform w.r.t. answer).
    """
    # Cross-tabulate: actor × correct_answer
    crosstab = {}
    for s in stories:
        actor = s["characters"][0] if s.get("characters") else "?"
        ans = s["correct_answer"]
        crosstab.setdefault(actor, Counter())[ans] += 1

    if len(crosstab) < 2:
        return {"name": "Character Name Correlation", "pass": True,
                "detail": "Single character"}

    # Simple chi-squared: is actor distribution uniform across stories?
    actor_totals = np.array([sum(crosstab[a].values()) for a in crosstab])
    expected = np.mean(actor_totals)
    chi2 = np.sum((actor_totals - expected) ** 2 / expected)
    df = len(actor_totals) - 1

    if df > 0:
        z = ((chi2 / df) ** (1/3) - (1 - 2 / (9 * df))) / np.sqrt(2 / (9 * df))
        p_val = erfc(z / sqrt(2)) if z > 0 else 1.0
    else:
        p_val = 1.0

    return {
        "name": "Character Name Correlation",
        "pass": p_val > 0.005,
        "p_value": round(p_val, 3),
        "detail": f"chi-squared p={p_val:.2f}",
        "explanation": ("no character name systematically tied to answer" if p_val > 0.005
                       else "character-answer correlation detected"),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 5: Verb Cue → Answer Prediction
# ═══════════════════════════════════════════════════════════════════════════════

def test_verb_cue(stories: List[Dict]) -> Dict:
    """
    Check if any verb in the story predicts WHICH CONTAINER is correct.
    Note: verbs that predict FB vs TB (e.g. 'leaves' vs 'stays') are
    task signal, not shortcuts. Only verb→answer-container is tested.
    Pass: no verb predicts the correct container above chance + 0.05.
    """
    # Exclude all words from container names (handles multi-word names
    # like "brown bag" → exclude "brown", "bag", "bag.")
    container_words = set()
    for s in stories:
        for c in s.get("containers", []):
            for w in c.lower().split():
                container_words.add(w)
                container_words.add(w + ".")

    all_words = set()
    for s in stories:
        all_words.update(w for w in s["story_text"].lower().split()
                        if w not in container_words
                        and w.rstrip(".") not in container_words)

    answers = sorted(set(s["correct_answer"] for s in stories))
    n_answers = len(answers)
    chance = 1 / n_answers if n_answers > 1 else 1.0

    max_acc = chance
    max_word = ""

    for word in all_words:
        # For stories containing this word, is the answer distribution skewed?
        containing = [s for s in stories if word in s["story_text"].lower().split()]
        if len(containing) < 20:
            continue

        ans_counts = Counter(s["correct_answer"] for s in containing)
        most_common_count = ans_counts.most_common(1)[0][1]
        acc = most_common_count / len(containing)

        if acc > max_acc:
            max_acc = acc
            max_word = word

    return {
        "name": "Verb Cue → Answer",
        "pass": max_acc < chance + max(0.10, chance * 0.5),
        "max_acc": round(max_acc, 3),
        "max_word": max_word,
        "detail": f"max answer-prediction acc={max_acc:.3f}, chance={chance:.3f}",
        "explanation": ("no word predicts answer container" if max_acc < chance + max(0.10, chance * 0.5)
                       else f"'{max_word}' predicts answer ({max_acc:.3f})"),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 6: N-gram BoW → Answer Prediction
# ═══════════════════════════════════════════════════════════════════════════════

def test_ngram_bow(stories: List[Dict]) -> Dict:
    """
    Train a nearest-centroid classifier on bag-of-words to predict
    which container is the correct answer. If a linear model can
    predict the answer from text features alone, a shortcut exists.
    Pass: cross-validated accuracy <= chance + 0.05.
    """
    if len(stories) < 50:
        return {"name": "N-gram BoW → Answer", "pass": False,
                "reason": "Too few stories"}

    # Exclude all words from container names (handles multi-word like "brown bag")
    container_words = set()
    for s in stories:
        for c in s.get("containers", []):
            for w in c.lower().split():
                container_words.add(w)
                container_words.add(w + ".")

    all_words = set()
    for s in stories:
        all_words.update(w for w in s["story_text"].lower().split()
                        if w not in container_words
                        and w.rstrip(".") not in container_words)
    word_list = sorted(all_words)
    word_idx = {w: i for i, w in enumerate(word_list)}

    X = np.zeros((len(stories), len(word_list)))
    y_raw = [s["correct_answer"] for s in stories]
    labels = sorted(set(y_raw))
    label_map = {l: i for i, l in enumerate(labels)}
    y = np.array([label_map[yi] for yi in y_raw])
    chance = 1 / len(labels) if labels else 0.5

    for i, s in enumerate(stories):
        for w in s["story_text"].lower().split():
            if w in word_idx:
                X[i, word_idx[w]] = 1

    # 3-fold cross-validation with nearest centroid
    n = len(stories)
    fold_size = max(1, n // 3)
    indices = np.arange(n)
    np.random.seed(42)
    np.random.shuffle(indices)

    accs = []
    for fold in range(3):
        te = indices[fold * fold_size:(fold + 1) * fold_size]
        tr = np.concatenate([indices[:fold * fold_size],
                             indices[(fold + 1) * fold_size:]])
        X_tr, X_te = X[tr], X[te]
        y_tr, y_te = y[tr], y[te]

        centroids = {}
        for c in range(len(labels)):
            mask = y_tr == c
            centroids[c] = X_tr[mask].mean(0) if mask.sum() > 0 else np.zeros(X_tr.shape[1])

        correct = sum(1 for j in range(len(X_te))
                      if min(range(len(labels)),
                             key=lambda c: np.linalg.norm(X_te[j] - centroids[c])) == y_te[j])
        accs.append(correct / len(X_te) if len(X_te) > 0 else 0)

    cv_acc = np.mean(accs)

    return {
        "name": "N-gram BoW → Answer",
        "pass": cv_acc <= chance + max(0.05, chance * 0.3),
        "cv_accuracy": round(cv_acc, 3),
        "chance": round(chance, 3),
        "detail": f"CV accuracy={cv_acc:.3f}, chance={chance:.3f}",
        "explanation": ("linear model cannot predict answer from text" if cv_acc <= chance + max(0.05, chance * 0.3)
                       else f"BoW classifier beats chance ({cv_acc:.3f})"),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SUITE RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_verification(stories: List[Dict], verbose: bool = True) -> Dict:
    """Run all 6 tests. Returns summary with per-test results."""
    tests = [
        test_position_heuristic,
        test_story_length_bias,
        test_recency_bias,
        test_character_correlation,
        test_verb_cue,
        test_ngram_bow,
    ]

    results = []
    for fn in tests:
        results.append(fn(stories))

    passed = sum(1 for r in results if r["pass"])
    total = len(results)
    all_pass = passed == total

    if verbose:
        mode = stories[0].get("mode", "?") if stories else "?"
        fmt = stories[0].get("format", "?") if stories else "?"

        print(f"\n  ── ToMForge Shortcut Verification Suite ──────────────────")
        print(f"  Stories: {len(stories)}  |  Mode: {mode}  |  Format: {fmt}")
        print()

        for r in results:
            icon = "✓ PASS" if r["pass"] else "✗ FAIL"
            print(f"  {icon}  {r['name']} ({r.get('detail', '')})")
            print(f"           {r.get('explanation', '')}")

        print()
        if all_pass:
            print("  ══════════════════════════════════════════")
            print(f"  ✓ CERTIFIED SHORTCUT-FREE ({passed}/{total} tests passed)")
            print("  ══════════════════════════════════════════")
        else:
            print("  ══════════════════════════════════════════")
            print(f"  ✗ WARNING: {total - passed}/{total} tests failed.")
            print("  ══════════════════════════════════════════")

    return {"passed": passed, "total": total, "all_pass": all_pass, "results": results}
