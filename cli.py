#!/usr/bin/env python3
"""
ToMForge CLI — Generate and verify Theory of Mind stories
==========================================================

Usage:
  python cli.py generate --mode natural --n 1000 --output stories.jsonl
  python cli.py generate --mode controlled --format naive --verify
  python cli.py verify --input stories.jsonl
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))


def cmd_generate(args):
    from tomforge.generate import generate_batch, write_jsonl
    from tomforge.verify import run_verification

    if args.verify and args.n < 300:
        print(f"\n  ⚠ Note: n={args.n} is below recommended minimum (300) for reliable verification.")
        print(f"    Verification is most reliable at n≥500. Generator is certified at n=10,000.")
    print(f"\n  ToMForge — generating {args.n} stories")
    print(f"  Mode: {args.mode}  |  Format: {args.format}  |  "
          f"Noise: {args.noise}  |  Seed: {args.seed}")

    stories = generate_batch(
        n=args.n,
        seed=args.seed,
        mode=args.mode,
        fmt=args.format,
        n_characters=args.characters,
        n_containers=args.containers,
        noise=args.noise,
        vocab_diversity=args.vocab_diversity,
    )

    if args.verify:
        result = run_verification(stories, verbose=True)

    write_jsonl(stories, args.output)

    fb = sum(1 for s in stories if s["story_type"] == "FalseBelief")
    tb = len(stories) - fb
    print(f"\n  {args.output} written ({len(stories)} stories: {fb} FB, {tb} TB)")


def cmd_evaluate(args):
    from tomforge.generate import read_jsonl
    from tomforge.evaluate import evaluate
    import json

    stories = read_jsonl(args.input)
    print(f"  Loaded {len(stories)} stories from {args.input}")

    results = evaluate(
        stories, model=args.model, cot=args.cot,
        temperature=args.temperature,
        backend=args.backend,
        api_key=args.api_key,
        base_url=args.base_url,
    )

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  Results saved to {args.output}")


def cmd_verify(args):
    from tomforge.generate import read_jsonl
    from tomforge.verify import run_verification

    stories = read_jsonl(args.input)
    print(f"  Loaded {len(stories)} stories from {args.input}")
    run_verification(stories, verbose=True)


def main():
    parser = argparse.ArgumentParser(
        prog="tomforge",
        description="ToMForge — Shortcut-Free Theory of Mind Story Generator")
    sub = parser.add_subparsers(dest="command")

    # ── generate ──
    gen = sub.add_parser("generate", help="Generate Theory of Mind stories")
    gen.add_argument("--mode", choices=["controlled", "natural"],
                     default="controlled")
    gen.add_argument("--format", choices=["naive", "fixed"], default="fixed")
    gen.add_argument("--order", type=int, choices=[1, 2], default=1)
    gen.add_argument("--n", type=int, default=1000)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--characters", type=int, default=4)
    gen.add_argument("--containers", type=int, default=4)
    gen.add_argument("--noise", type=int, default=0)
    gen.add_argument("--vocab-diversity", choices=["low", "medium", "high"],
                     default="low")
    gen.add_argument("--output", default="stories.jsonl")
    gen.add_argument("--verify", action="store_true",
                     help="Run Shortcut Verification Suite before output")

    # ── verify ──
    ver = sub.add_parser("verify", help="Verify a story file for shortcuts")
    ver.add_argument("--input", required=True)

    # ── evaluate ──
    ev = sub.add_parser("evaluate", help="Evaluate an LLM on ToMForge stories")
    ev.add_argument("--model", required=True, help="Ollama model name")
    ev.add_argument("--input", required=True, help="Path to stories.jsonl")
    ev.add_argument("--cot", action="store_true", help="Enable chain-of-thought")
    ev.add_argument("--temperature", type=float, default=0)
    ev.add_argument("--output", default=None, help="Save results JSON")
    ev.add_argument("--backend", choices=["ollama", "openai", "api"],
                     default="ollama", help="Model backend")
    ev.add_argument("--api-key", default=None, help="API key (for openai/api backend)")
    ev.add_argument("--base-url", default=None,
                     help="API base URL (default: https://api.openai.com/v1)")

    args = parser.parse_args()

    if args.command == "generate":
        cmd_generate(args)
    elif args.command == "verify":
        cmd_verify(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
