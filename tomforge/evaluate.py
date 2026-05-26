"""
tomforge.evaluate — LLM Evaluation Harness
============================================
Evaluate any language model on ToMForge stories via Ollama or
compatible API endpoints.

Usage:
  python cli.py evaluate --model gemma4:4b --input stories.jsonl
  python cli.py evaluate --model llama3.1:8b --input stories.jsonl --cot
"""

import json
import re
import time
from typing import List, Dict, Optional



def _strip_thinking(text: str) -> str:
    """Remove model thinking/reasoning blocks before answer extraction."""
    import re
    # Remove <think>...</think> blocks (Qwen3, DeepSeek-R1)
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    # Remove <reasoning>...</reasoning> blocks
    text = re.sub(r'<reasoning>.*?</reasoning>', '', text, flags=re.DOTALL)
    return text.strip()

def _build_prompt(story: Dict, cot: bool = False) -> str:
    """Build evaluation prompt from a story dict."""
    text = story["story_text"]
    question = story["question"]
    candidates = story["candidates"]
    choices = ", ".join(candidates)

    if cot:
        return (f"{text}\n\n{question}\n"
                f"Choices: {choices}\n\n"
                f"Think step by step, then give your final answer "
                f"as exactly one of: {choices}")
    else:
        return (f"{text}\n\n{question}\n"
                f"Choices: {choices}\n\n"
                f"Answer with exactly one of: {choices}")


def _extract_answer(response: str, candidates: List[str]) -> Optional[str]:
    """Extract answer from model response. Returns None if unparseable."""
    resp = response.strip()

    # Direct match (model just says the answer)
    for c in candidates:
        if resp.lower() == c.lower():
            return c

    # Answer at end of response
    for c in candidates:
        if resp.lower().endswith(c.lower()):
            return c

    # "The answer is X" pattern
    m = re.search(r'(?:answer|think|believe).*?is\s+(?:the\s+)?(\w[\w\s]*)',
                  resp, re.IGNORECASE)
    if m:
        extracted = m.group(1).strip().rstrip(".")
        for c in candidates:
            if extracted.lower() == c.lower():
                return c

    # Partial word overlap fallback
    resp_words = set(resp.lower().split())
    best_match = None
    best_overlap = 0
    for c in candidates:
        c_words = set(c.lower().split())
        overlap = len(resp_words & c_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_match = c

    if best_overlap > 0:
        return best_match

    return None


def _query_ollama(model: str, prompt: str, temperature: float = 0,
                  think: bool = False, max_retries: int = 3) -> str:
    """Query Ollama API."""
    import urllib.request

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": think,
        "options": {"temperature": temperature, "num_predict": 1500},
    }

    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
    )

    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                result = json.loads(resp.read().decode())
                return result.get("response", "")
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"Ollama failed after {max_retries} attempts: {e}")


def _query_openai(model: str, prompt: str, api_key: str,
                   base_url: str = "https://api.openai.com/v1",
                   temperature: float = 0, max_retries: int = 3) -> str:
    """Query OpenAI-compatible API (works with OpenAI, Anthropic proxy, etc.)."""
    import urllib.request

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 1500,
    }

    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )

    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                result = json.loads(resp.read().decode())
                return result["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"API failed after {max_retries} attempts: {e}")


def evaluate(
    stories: List[Dict],
    model: str,
    cot: bool = False,
    temperature: float = 0,
    n_seeds: int = 1,
    verbose: bool = True,
    backend: str = "ollama",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Dict:
    """
    Evaluate a model on ToMForge stories.

    Returns per-condition accuracy with unknown rates.
    """
    from collections import defaultdict

    results_by_type = defaultdict(lambda: {"correct": 0, "total": 0, "unknown": 0})

    for i, story in enumerate(stories):
        prompt = _build_prompt(story, cot=cot)

        try:
            if backend == "ollama":
                response = _query_ollama(model, prompt, temperature)
            elif backend in ("openai", "api"):
                if not api_key:
                    raise ValueError("--api-key required for API backend")
                url = base_url or "https://api.openai.com/v1"
                response = _query_openai(model, prompt, api_key, url, temperature)
            else:
                raise ValueError(f"Unknown backend: {backend}")
        except Exception as e:
            if verbose:
                print(f"  Error on story {i}: {e}")
            results_by_type[story["story_type"]]["total"] += 1
            results_by_type[story["story_type"]]["unknown"] += 1
            continue

        response = _strip_thinking(response)
        answer = _extract_answer(response, story["candidates"])

        stype = story["story_type"]
        results_by_type[stype]["total"] += 1
        if answer is None:
            results_by_type[stype]["unknown"] += 1
        elif answer == story["correct_answer"]:
            results_by_type[stype]["correct"] += 1

        if verbose and (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(stories)}] processed")

    # Compile results
    summary = {}
    for stype, counts in results_by_type.items():
        total = counts["total"]
        unk = counts["unknown"]
        answerable = total - unk
        acc = counts["correct"] / answerable if answerable > 0 else 0
        summary[stype] = {
            "accuracy": round(acc, 3),
            "total": total,
            "unknown": unk,
            "unknown_pct": round(100 * unk / total, 1) if total > 0 else 0,
        }

    if verbose:
        print(f"\n  ── ToMForge Evaluation ───────────────────────────────────")
        print(f"  Model: {model}  |  Stories: {len(stories)}  |  CoT: {'on' if cot else 'off'}")
        print()
        print(f"  {'Condition':<18} {'Accuracy':>10} {'Unknown':>10} {'Stories':>10}")
        print(f"  {'─' * 50}")
        for stype, r in sorted(summary.items()):
            print(f"  {stype:<18} {r['accuracy']:>10.3f} "
                  f"{r['unknown_pct']:>9.1f}% {r['total']:>10}")

    return summary
