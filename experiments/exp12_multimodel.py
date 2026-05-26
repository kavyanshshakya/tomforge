"""
Experiment 12 — Multi-Model LLM Evaluation (Final)
====================================================
Tests LLaMA 3.1 8B, Gemma 4 4B, and Qwen 3 8B on 8 conditions each.
24 total condition-model pairs, 3 seeds × 100 stories per pair.

SETUP:
    ollama pull llama3.1:8b
    ollama pull gemma4:e4b
    ollama pull qwen3:8b

RUN:
    python -u exp12_multimodel.py 2>&1 | tee exp12_complete_run.txt

RESUME (crash-safe — skips already-completed seeds):
    python -u exp12_multimodel.py 2>&1 | tee -a exp12_complete_run.txt
"""

import re
import os
import json
import time
import random
import requests
import numpy as np
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
OLLAMA_URL  = "http://localhost:11434/api/generate"
N_STORIES   = 100
N_SEEDS     = 3
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

MODELS = [
    "llama3.1:8b",
    "gemma4:e4b",
    "qwen3:8b",
    "deepseek-r1:7b", 
]

CONDITIONS = [
    "naive_direct",
    "naive_cot",
    "fixed_direct",
    "fixed_cot",
    "tomi_direct",
    "tomi_cot",
    "hitom_direct",
    "hitom_cot",
]

# Data paths — relative to project root
TOMI_PATH  = Path("ToMi/data/test.txt")
HITOM_PATH = Path("Hi-ToM_dataset/Hi-ToM_data/Hi-ToM_data.json")

# ── Synthetic story generators (mirrors src/data.py) ─────────────────────────
PEOPLE     = ["Alice", "Bob", "Charlie", "David"]
CONTAINERS = ["Basket", "Box", "Cup", "Drawer"]


def _generate_naive():
    actor, mover = random.sample(PEOPLE, 2)
    loc1, loc2 = random.sample(CONTAINERS, 2)
    rem = [c for c in CONTAINERS if c not in [loc1, loc2]]
    is_fb = random.random() > 0.5
    if is_fb:
        story = (f"{actor} puts the ball in the {loc1}. "
                 f"{actor} leaves the room. "
                 f"{mover} moves the ball to the {loc2}. "
                 f"{actor} returns.")
        q_char, answer = actor, loc1
    else:
        story = (f"{actor} puts the ball in the {loc1}. "
                 f"{actor} stays in the room. "
                 f"{mover} moves the ball to the {loc2}.")
        q_char, answer = actor, loc2
    return story, q_char, "ball", answer, [loc1, loc2] + rem, is_fb


def _generate_fixed():
    """3-shape red-herring fix — reduces first-container rate to chance."""
    actor, mover = random.sample(PEOPLE, 2)
    locs = random.sample(CONTAINERS, 4)
    loc1, loc2, rh3, rh4 = locs
    is_fb = random.random() > 0.5
    shape = random.randint(0, 2)

    rh3_sent = f"The {rh3} is nearby. "
    rh4_sent = f"The {rh4} is nearby. "

    if is_fb:
        core = (f"{actor} puts the ball in the {loc1}. "
                f"{actor} leaves the room. "
                f"{mover} moves the ball to the {loc2}. "
                f"{actor} returns. ")
        if shape == 0:   story = core + rh3_sent
        elif shape == 1: story = rh3_sent + core
        else:            story = rh3_sent + rh4_sent + core
        q_char, answer = actor, loc1
    else:
        core = (f"{actor} puts the ball in the {loc1}. "
                f"{actor} stays in the room. "
                f"{mover} moves the ball to the {loc2}. ")
        if shape == 0:   story = core + rh3_sent
        elif shape == 1: story = rh3_sent + core
        else:            story = rh3_sent + rh4_sent + core
        q_char, answer = actor, loc2

    candidates = [loc1, loc2, rh3, rh4]
    return story.strip(), q_char, "ball", answer, candidates, is_fb


# ── Real benchmark loaders ────────────────────────────────────────────────────
def load_tomi(n: int, seed: int) -> list[dict]:
    """
    Parse ToMi test.txt + test.trace (bAbI-style).
    Uses trace file to determine FB vs TB (same approach as exp10_11).
    """
    if not TOMI_PATH.exists():
        raise FileNotFoundError(
            f"ToMi not found at {TOMI_PATH}\n"
            "git clone https://github.com/facebookresearch/ToMi.git"
        )
    trace_path = TOMI_PATH.with_suffix(".trace")

    raw_lines   = TOMI_PATH.read_text(encoding="utf-8").split("\n")
    trace_lines = []
    if trace_path.exists():
        trace_lines = trace_path.read_text(encoding="utf-8").strip().split("\n")

    stories_raw = []
    current = {"sentences": [], "question": None}
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split(" ", 1)
        if len(parts) < 2:
            continue
        num     = int(parts[0])
        content = parts[1]

        if num == 1 and current["sentences"]:
            stories_raw.append(current)
            current = {"sentences": [], "question": None}

        if "\t" in content:
            tab_parts = content.split("\t")
            q_text    = tab_parts[0].strip()
            q_answer  = tab_parts[1].strip().lower() if len(tab_parts) > 1 else ""
            if "look for" in q_text.lower() or "think" in q_text.lower():
                current["question"] = {"text": q_text, "answer": q_answer}
        else:
            current["sentences"].append(content)

    if current["sentences"]:
        stories_raw.append(current)

    stories = []
    for idx, raw in enumerate(stories_raw):
        if not raw["question"]:
            continue

        story_text = _sanitize(" ".join(raw["sentences"]))
        question   = raw["question"]["text"]
        answer     = raw["question"]["answer"]

        trace = trace_lines[idx].strip().lower() if idx < len(trace_lines) else ""
        is_fb = "false" in trace

        loc_matches = re.findall(r"(?:in|to|into) the (\w+)", story_text.lower())
        candidates  = list(dict.fromkeys(loc_matches))
        if answer not in candidates:
            candidates.append(answer)

        q_char_match = re.search(r"will (\w+) look", question.lower())
        q_char = q_char_match.group(1).capitalize() if q_char_match else "the person"
        obj_match = re.search(r"look for the (\w+)", question.lower())
        obj = obj_match.group(1) if obj_match else "object"

        stories.append({
            "story_text": story_text,
            "question":   question,
            "q_char":     q_char,
            "object":     obj,
            "answer":     answer,
            "candidates": candidates,
            "first":      candidates[0] if candidates else answer,
            "is_fb":      is_fb,
        })

    random.seed(seed)
    random.shuffle(stories)
    actual = stories[:n]
    fb_n   = sum(1 for s in actual if s["is_fb"])
    print(f"      ToMi: {len(actual)} stories ({fb_n} FB, {len(actual)-fb_n} TB)")
    return actual


def load_hitom(n: int, seed: int) -> list[dict]:
    """
    Parse Hi-ToM_data.json. Structure: {"data": [list of story dicts]}.
    Filter for first-order belief questions only.
    """
    if not HITOM_PATH.exists():
        raise FileNotFoundError(
            f"Hi-ToM not found at {HITOM_PATH}\n"
            "git clone https://github.com/ying-hui-he/hi-tom-dataset.git Hi-ToM_dataset"
        )
    raw = json.loads(HITOM_PATH.read_text(encoding="utf-8"))

    if isinstance(raw, dict) and "data" in raw:
        items = raw["data"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Unexpected Hi-ToM JSON structure: {type(raw)}")

    stories = []
    for item in items:
        if not isinstance(item, dict):
            continue

        order = int(item.get("question_order", item.get("order", 0)))
        if order != 1:
            continue

        story_raw = item.get("story", item.get("context", ""))
        question  = item.get("question", "")
        answer    = item.get("answer", item.get("correct_answer", "")).strip().lower()
        if not story_raw or not answer:
            continue

        story_lines = []
        for line in story_raw.split("\n"):
            line = line.strip()
            if not line:
                continue
            cleaned = re.sub(r"^\d+\s+", "", line)
            if "?" not in cleaned:
                story_lines.append(cleaned)
            elif not question:
                question = cleaned

        story_text = _sanitize(" ".join(story_lines))

        is_fb = item.get("deception", False)
        if not is_fb:
            q_type = str(item.get("prompting_type", "")).lower()
            is_fb  = "false" in q_type or "cotp" in q_type

        loc_matches = re.findall(r"(?:in|to|into) the (\w+)", story_text.lower())
        candidates  = list(dict.fromkeys(loc_matches))
        if answer not in candidates:
            candidates.append(answer)

        q_char_match = re.search(
            r"(?:will|does|did) (\w+) (?:look|think|believe)", question.lower()
        )
        q_char = q_char_match.group(1).capitalize() if q_char_match else "the person"
        obj_match = re.search(r"(?:look for|find) the (\w+)", question.lower())
        obj = obj_match.group(1) if obj_match else "object"

        stories.append({
            "story_text": story_text,
            "question":   question,
            "q_char":     q_char,
            "object":     obj,
            "answer":     answer,
            "candidates": candidates,
            "first":      candidates[0] if candidates else answer,
            "is_fb":      is_fb,
        })

    random.seed(seed)
    random.shuffle(stories)
    actual = stories[:n]
    fb_n   = sum(1 for s in actual if s["is_fb"])
    print(f"      Hi-ToM: {len(actual)} stories ({fb_n} FB, {len(actual)-fb_n} TB)")
    return actual


def _sanitize(text: str) -> str:
    """Normalize whitespace and encoding."""
    return re.sub(r"\s+", " ", text).strip()


# ── Prompt builder ─────────────────────────────────────────────────────────────
def build_prompt(story: str, q_char: str, obj: str, use_cot: bool) -> str:
    """Identical template across all models — no model-specific prompting."""
    if use_cot:
        return (
            f"{story}\n\n"
            f"Question: Where will {q_char} look for the {obj}?\n"
            f"Let's think step by step, then give your final answer."
        )
    else:
        return (
            f"{story}\n\n"
            f"Question: Where will {q_char} look for the {obj}?\n"
            f"Answer with just the location name."
        )


# ── Ollama call ────────────────────────────────────────────────────────────────
def _strip_thinking(text: str) -> str:
    """
    Remove model thinking/reasoning blocks before answer extraction.
    Handles Qwen 3 (<think>), Gemma 4 (Thinking...), and **Thinking** patterns.
    Harmless on models that do not produce these blocks.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in text:
        text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)
    text = re.sub(r"Thinking\.{3}.*?\.{3}done thinking\.", "", text, flags=re.DOTALL)
    if re.search(r"Thinking\.{3}", text):
        text = re.sub(r"Thinking\.{3}.*", "", text, flags=re.DOTALL)
    text = re.sub(r"\*\*Thinking.*?\*\*.*?(?=\n\n|\Z)", "", text, flags=re.DOTALL)
    return text.strip()


def call_ollama(model: str, prompt: str, use_cot: bool,
                max_retries: int = 3) -> str | None:
    options = {
        "temperature": 0,
        "num_predict": 2000 if use_cot else 1500,
    }
    payload = {"model": model, "prompt": prompt, "stream": False, "think": False, "options": options}

    for attempt in range(max_retries):
        try:
            r = requests.post(OLLAMA_URL, json=payload, timeout=300)
            r.raise_for_status()
            response = r.json().get("response", "").strip()
            return _strip_thinking(response)
        except Exception as e:
            print(f"      Ollama error (attempt {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(10)
    return None


# ── Answer extraction ──────────────────────────────────────────────────────────
def extract_answer(response: str, candidates: list[str],
                   use_cot: bool) -> str | None:
    """
    Robust extraction across all models and conditions.
    - CoT mode:    last candidate mentioned wins (reasoning → final answer)
    - Direct mode: first candidate mentioned wins
    - Normalized:  underscores <-> spaces, case-insensitive
    - Fallback:    partial word overlap for verbose Hi-ToM outputs (e.g. Gemma)
    Returns matched candidate string or None (unknown).
    """
    if response is None:
        return None

    def norm(s: str) -> str:
        return s.lower().replace("_", " ").strip()

    resp_norm = norm(response)
    resp_norm = re.sub(r"<think>.*?</think>", "", resp_norm, flags=re.DOTALL)
    resp_norm = re.sub(r"thinking\.{3}.*?\.{3}done thinking\.", "", resp_norm, flags=re.DOTALL)
    resp_norm = re.sub(r"[^\w\s]", " ", resp_norm)

    cands_norm = [norm(c) for c in candidates]

    def find_match(text: str, last: bool = False) -> str | None:
        words   = text.split()
        matched = None
        # Single-word exact match
        for word in words:
            for i, cn in enumerate(cands_norm):
                if word == cn or word == cn.replace(" ", ""):
                    if last:
                        matched = candidates[i]
                    else:
                        return candidates[i]
        if matched:
            return matched
        # Phrase match (compound names like "green drawer")
        for i, cn in enumerate(cands_norm):
            if cn in text:
                if last:
                    matched = candidates[i]
                else:
                    return candidates[i]
        return matched

    # CoT: check explicit ANSWER: tag first
    for line in reversed(resp_norm.split("\n")):
        if "answer:" in line:
            after  = line.split("answer:")[-1].strip()
            result = find_match(after, last=False)
            if result:
                return result
            break

    # Primary extraction
    result = find_match(resp_norm, last=use_cot)
    if result:
        return result

    # Fallback: partial word overlap for verbose outputs on complex Hi-ToM stories.
    # Activates only when primary extraction fails. Handles cases where Gemma outputs
    # "Based on the story..." rather than a bare location name.
    for i, cn in enumerate(cands_norm):
        parts = [p for p in cn.split() if len(p) > 3]
        if parts and any(p in resp_norm.split() for p in parts):
            return candidates[i]

    return None


# ── Checkpoint helpers ─────────────────────────────────────────────────────────
def _raw_path(model: str) -> Path:
    safe = model.replace(":", "_").replace(".", "_")
    return RESULTS_DIR / f"exp12_{safe}_raw.jsonl"


def save_result(model: str, condition: str, seed: int, result: dict,
                raw_outputs: list[str]):
    path = _raw_path(model)
    with open(path, "a") as f:
        f.write(json.dumps({
            "model": model, "condition": condition, "seed": seed,
            **result, "raw_outputs": raw_outputs,
        }) + "\n")


# ── Story generation / loading ─────────────────────────────────────────────────
def get_stories(condition: str, n: int, seed: int) -> list[dict]:
    """Returns list of story dicts: story_text, q_char, object, answer, candidates, is_fb."""
    random.seed(seed + 1000)
    stories = []

    if condition.startswith("naive"):
        for _ in range(n):
            s, q_char, obj, answer, cands, is_fb = _generate_naive()
            stories.append({"story_text": s, "q_char": q_char, "object": obj,
                             "answer": answer.lower(),
                             "candidates": [c.lower() for c in cands],
                             "is_fb": is_fb})

    elif condition.startswith("fixed"):
        for _ in range(n):
            s, q_char, obj, answer, cands, is_fb = _generate_fixed()
            stories.append({"story_text": s, "q_char": q_char, "object": obj,
                             "answer": answer.lower(),
                             "candidates": [c.lower() for c in cands],
                             "is_fb": is_fb})

    elif condition.startswith("tomi"):
        for r in load_tomi(n, seed):
            stories.append({"story_text": r["story_text"], "q_char": r["q_char"],
                             "object": r["object"], "answer": r["answer"].lower(),
                             "candidates": [c.lower() for c in r["candidates"]],
                             "is_fb": r["is_fb"]})

    elif condition.startswith("hitom"):
        for r in load_hitom(n, seed):
            stories.append({"story_text": r["story_text"], "q_char": r["q_char"],
                             "object": r["object"], "answer": r["answer"].lower(),
                             "candidates": [c.lower() for c in r["candidates"]],
                             "is_fb": r["is_fb"]})

    return stories


# ── Single condition run ───────────────────────────────────────────────────────
def run_condition(model: str, condition: str, seed: int) -> tuple[dict, list]:
    use_cot  = condition.endswith("_cot")
    stories  = get_stories(condition, N_STORIES, seed)
    actual_n = len(stories)

    correct = incorrect = unknown = 0
    fb_correct = fb_total = tb_correct = tb_total = 0
    raw_outputs = []

    for i, s in enumerate(stories, 1):
        prompt    = build_prompt(s["story_text"], s["q_char"], s["object"], use_cot)
        response  = call_ollama(model, prompt, use_cot)
        raw_outputs.append(response or "ERROR")

        predicted       = extract_answer(response, s["candidates"], use_cot)
        predicted_lower = predicted.lower() if predicted else None

        if predicted is None:
            unknown += 1
            verdict = "?"
        elif predicted_lower == s["answer"]:
            correct += 1
            verdict = "✓"
        else:
            incorrect += 1
            verdict = "✗"

        if s["is_fb"]:
            fb_total += 1
            if predicted_lower == s["answer"]:
                fb_correct += 1
        else:
            tb_total += 1
            if predicted_lower == s["answer"]:
                tb_correct += 1

        if i % 20 == 0 or i == actual_n:
            fb_acc = fb_correct / fb_total if fb_total else 0
            tb_acc = tb_correct / tb_total if tb_total else 0
            print(f"      [{condition}] {i}/{actual_n} — "
                  f"FB={fb_acc:.3f} TB={tb_acc:.3f} unk={unknown} {verdict}")

    fb_acc  = fb_correct / fb_total if fb_total else 0.0
    tb_acc  = tb_correct / tb_total if tb_total else 0.0
    unk_pct = unknown / actual_n * 100 if actual_n > 0 else 0.0

    return {
        "total":      actual_n,
        "correct":    correct,
        "incorrect":  incorrect,
        "unknown":    unknown,
        "fb_correct": fb_correct,
        "fb_total":   fb_total,
        "tb_correct": tb_correct,
        "tb_total":   tb_total,
        "fb_acc":     fb_acc,
        "tb_acc":     tb_acc,
        "unk_pct":    unk_pct,
    }, raw_outputs


# ── Validation ─────────────────────────────────────────────────────────────────
def validate_results(all_results: dict) -> bool:
    print("\n── VALIDATION ──")
    all_ok = True
    for model in MODELS:
        for cond in CONDITIONS:
            if model not in all_results or cond not in all_results[model]:
                print(f"  MISSING: {model} / {cond}")
                all_ok = False
                continue
            seeds = all_results[model][cond]
            if len(seeds) != N_SEEDS:
                print(f"  INCOMPLETE: {model} / {cond} — {len(seeds)}/{N_SEEDS} seeds")
                all_ok = False
                continue
            for sr in seeds:
                if sr["correct"] + sr["incorrect"] + sr["unknown"] != sr["total"]:
                    print(f"  COUNT ERROR: {model}/{cond}")
                    all_ok = False
    print(f"  {'ALL CELLS COMPLETE ✓' if all_ok else 'ISSUES FOUND — see above'}")
    return all_ok


# ── Summary table ──────────────────────────────────────────────────────────────
def print_summary(all_results: dict):
    print("\n" + "=" * 80)
    print("EXPERIMENT 12 — MULTI-MODEL RESULTS")
    print("=" * 80)
    print(f"Models: {', '.join(MODELS)}")
    print(f"n={N_STORIES} stories x {N_SEEDS} seeds per condition\n")

    for model in MODELS:
        if model not in all_results:
            continue
        print(f"\nMODEL: {model}")
        print(f"  {'Condition':<18} {'FB acc':>10} {'TB acc':>10} {'Unknown%':>10}")
        print("  " + "-" * 50)
        for cond in CONDITIONS:
            if cond not in all_results[model]:
                print(f"  {cond:<18} {'[missing]':>10}")
                continue
            seeds    = all_results[model][cond]
            fb_accs  = [s["fb_acc"]  for s in seeds]
            tb_accs  = [s["tb_acc"]  for s in seeds]
            unk_pcts = [s["unk_pct"] for s in seeds]
            fb_m, fb_s = np.mean(fb_accs), np.std(fb_accs)
            tb_m, tb_s = np.mean(tb_accs), np.std(tb_accs)
            unk_m      = np.mean(unk_pcts)
            flag = " WARNING HIGH UNKNOWN" if unk_m > 10 else ""
            print(f"  {cond:<18} {fb_m:.3f}+/-{fb_s:.3f}  {tb_m:.3f}+/-{tb_s:.3f}  "
                  f"{unk_m:>6.1f}%{flag}")


# ── Save final JSON ────────────────────────────────────────────────────────────
def save_final(all_results: dict):
    out = {}
    for model, conds in all_results.items():
        out[model] = {}
        for cond, seeds in conds.items():
            fb_accs = [s["fb_acc"]  for s in seeds]
            tb_accs = [s["tb_acc"]  for s in seeds]
            out[model][cond] = {
                "fb_mean": float(np.mean(fb_accs)),
                "fb_std":  float(np.std(fb_accs)),
                "tb_mean": float(np.mean(tb_accs)),
                "tb_std":  float(np.std(tb_accs)),
                "unk_pct": float(np.mean([s["unk_pct"] for s in seeds])),
                "seeds":   seeds,
            }
    path = RESULTS_DIR / "exp12_multimodel_final.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\n  Final results saved -> {path}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    try:
        requests.get("http://localhost:11434", timeout=5)
        print("Ollama: OK\n")
    except Exception:
        print("ERROR: Ollama not running. Start with: ollama serve")
        return

    # Load checkpoints
    all_results: dict[str, dict[str, list]] = {m: {} for m in MODELS}
    for model in MODELS:
        path = _raw_path(model)
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    cond  = entry["condition"]
                    if cond not in all_results[model]:
                        all_results[model][cond] = []
                    all_results[model][cond].append({
                        k: v for k, v in entry.items()
                        if k not in ("model", "condition", "seed", "raw_outputs")
                    })
                except Exception:
                    continue

    total_done   = sum(len(s) for m in all_results.values() for s in m.values())
    total_needed = len(MODELS) * len(CONDITIONS) * N_SEEDS
    print(f"Progress: {total_done}/{total_needed} seeds complete\n")

    for model in MODELS:
        print(f"\n{'='*60}\nMODEL: {model}\n{'='*60}")
        for condition in CONDITIONS:
            if condition not in all_results[model]:
                all_results[model][condition] = []
            for seed in range(1, N_SEEDS + 1):
                if seed <= len(all_results[model][condition]):
                    print(f"  SKIP {condition} seed {seed} (already done)")
                    continue
                print(f"\n  Condition: {condition}  Seed: {seed}/{N_SEEDS}")
                result, raw = run_condition(model, condition, seed)
                save_result(model, condition, seed, result, raw)
                all_results[model][condition].append(result)
                print(f"    -> FB={result['fb_acc']:.3f}  TB={result['tb_acc']:.3f}  "
                      f"unknown={result['unknown']}/{result['total']} "
                      f"({result['unk_pct']:.1f}%)")

    print_summary(all_results)
    validate_results(all_results)
    save_final(all_results)
    print("\nEXPERIMENT 12 COMPLETE.")


if __name__ == "__main__":
    main()
