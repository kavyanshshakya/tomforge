# ToMForge — Positional Shortcuts in Theory of Mind Benchmarks

Code and data for our paper on positional shortcut vulnerability in Theory of Mind evaluation. We show that existing benchmarks (ToMi, Hi-ToM) contain structural position biases that allow models to achieve above-chance accuracy without genuine belief reasoning. ToMForge is a shortcut-free story generator verified across six statistical tests, supporting both controlled-vocabulary mode for mechanistic studies and natural-language mode for evaluating pretrained language models.

This repository contains 13 experiments, the ToMForge generator with a 6-test verification suite, and pre-computed results for every run.

## Quick start

### Verify the generator is shortcut-free

```bash
python verify_generators.py
```

Runs the 6-test verification suite on both the experimental generator (`src/data.py`) and the ToMForge CLI generator (`tomforge/generate.py`) at n=2,000 across both controlled and natural modes. No GPU needed.

### Generate and verify new stories

```bash
# Controlled vocabulary (mechanistic studies)
python cli.py generate --mode controlled --format fixed --n 1000 --verify

# Natural language (LLM evaluation)
python cli.py generate --mode natural --format fixed --n 1000 --noise 3 --verify

# Verify an existing story file
python cli.py verify --input stories.jsonl
```

### Evaluate a model

```bash
# Local model via Ollama
python cli.py evaluate --model <model_name> --input stories.jsonl

# Chain-of-thought prompting
python cli.py evaluate --model <model_name> --input stories.jsonl --cot

# OpenAI-compatible API
python cli.py evaluate --model <model_name> --input stories.jsonl --backend openai --api-key <key>
```

Replace `<model_name>` with any Ollama model (e.g., `llama3.1:8b`, `gemma3:4b`, `qwen3:8b`) or any OpenAI-compatible model identifier. Thinking/reasoning blocks from models like Qwen3 and DeepSeek-R1 are automatically stripped before answer extraction.

### Reproduce experiments (GPU required)

```bash
# All experiments (~5-6 hours on Apple M4)
python run_all.py

# Individual experiments
python run_all.py --only 1
python run_all.py --only 4
python run_all.py --from 10

# Regenerate all paper figures from canonical data
python generate_figures.py
```

Experiment 12 (multi-model LLM evaluation) requires Ollama with the target models installed. Experiment 13 (Mamba architecture) was run on a Kaggle T4 GPU; the script is self-contained at `experiments/exp13_mamba.py`.

## Repository layout

```
tomforge/
├── tomforge/                         ToMForge generator + verification suite
│   ├── generate.py                   Story generation (controlled + natural modes)
│   ├── verify.py                     6-test Shortcut Verification Suite
│   └── evaluate.py                   LLM evaluation harness (Ollama / OpenAI)
├── src/                              Shared model and training code
│   ├── data.py                       Story generators (used in all experiments)
│   ├── models.py                     Transformer, LSTM architectures
│   ├── train.py                      Training loop with convergence detection
│   └── config.py                     Vocabulary, device, hyperparameters
├── experiments/                      All 13 experiment scripts
│   ├── exp01_shortcut_verification   Positional shortcut analysis
│   ├── exp02_main_training           Training dynamics (3 architectures × 3 seeds)
│   ├── exp03_to_07                   Robustness, statistics, cultural bias, scaling, 2nd-order
│   ├── exp08_mechanistic             Linear probing + attention head ablation
│   ├── exp09_scaling                 Nano to Large (8K–38M parameters)
│   ├── exp10_11_benchmarks           Real ToMi + Hi-ToM shortcut analysis
│   ├── exp12_multimodel              4 LLMs × 8 conditions (LLaMA, Gemma, Qwen, DeepSeek)
│   └── exp13_mamba                   Mamba architecture gradient (Kaggle T4)
├── results/                          JSON outputs from experiments
├── figures/                          Paper figures (regenerate with generate_figures.py)
├── cli.py                            CLI entry point
├── verify_generators.py              Bridging script: verifies experimental generator
├── run_all.py                        Orchestrates experiments 01–11
├── run_log_canonical.txt             Canonical run log (Exp 01–11, single session)
├── run_log_exp13_kaggle.txt          Exp 13 run log (Kaggle T4)
├── exp12_complete_run.txt            Exp 12 run log (4 models)
├── run_log_verification.txt          Verification suite log (generate with verify_generators.py)
├── ToMi/                             ToMi dataset (Le et al., 2019)
├── Hi-ToM_dataset/                   Hi-ToM dataset (Wu et al., 2023)
├── requirements.txt
└── LICENSE                           MIT
```

## Shortcut Verification Suite

The verification suite runs six statistical tests on any generated story batch. All tests use standard methodology with no arbitrary thresholds.

| Test | Method | What it catches |
|------|--------|----------------|
| Position Heuristic | One-proportion z-test (α=0.05) | First-container bias (ToMi: 0.412, Hi-ToM: 0.511) |
| Story Length Bias | Cohen's d < 0.50 (Cohen, 1988) | Length correlating with answer |
| Container Recency | One-proportion z-test (α=0.05) | Last-mentioned container predicting answer |
| Character Name | Chi-squared goodness-of-fit | Name-answer correlation |
| Verb Cue → Answer | Max word-level prediction accuracy | Lexical cues predicting answer |
| N-gram BoW → Answer | CV classifier vs chance (Gururangan et al., 2018) | Any bag-of-words shortcut |

Results on the experimental generator at n=2,000 (20/20 seeds pass in both modes):

```
  ✓ CERTIFIED SHORTCUT-FREE (6/6 tests passed)
```

For comparison, ToMi (first=0.412, z=10.60, p<0.001) and Hi-ToM (first=0.511, z=13.03, p<0.001) both fail the position test.

## Experiments

| Exp | Finding |
|-----|---------|
| 01 | ToMi (0.412) and Hi-ToM (0.511) contain first-container positional shortcuts |
| 02 | All three architectures learn the task; shortcut rate drops from 1.000 to 0.320 with our fix |
| 03 | OOD verbs don't break the shortcut; noise does |
| 04 | LSTM shows significant TB-before-FB ordering (p=0.005, d=1.03); Transformers do not |
| 05 | No cultural bias with Indian names (p=0.065, n.s.) |
| 06 | 4-character phase transition between 1.2M and 6.4M parameters |
| 07 | Zero-shot 2nd-order ToM fails (Q2=0.101); mixed training succeeds (Q2=1.000) |
| 08 | Head 0 is FB-specialist (+0.622 FB drop, +0.053 TB drop); belief info at position 8 |
| 09 | Shortcut rate 1.000 at all scales (8K–38M params); Large solves 4-char task |
| 10–11 | Real benchmark shortcut rates: ToMi=0.412, Hi-ToM=0.511 (deterministic) |
| 12 | LLaMA/Gemma exploit shortcut; Qwen3 shows realism bias; CoT has architecture-dependent effects |
| 13 | Architecture gradient: LSTM (+110, p=0.001) > Mamba-1 (+40) > Mamba-2 (−10) > Transformer (−180) |

## Figures

`generate_figures.py` produces all 5 paper figures from hardcoded canonical data. Run `python generate_figures.py` to regenerate.

| Fig | Content |
|-----|---------|
| 1 | Training curves: 3 architectures × 3 seeds |
| 2 | Mechanistic: linear probing, positional probing, head ablation |
| 3 | Scaling: shortcut universality, 4-char phase transition |
| 4 | Benchmark comparison: ToMi and Hi-ToM shortcut rates |
| 5 | Architecture gradient: LSTM → Mamba → Transformer |

## Hardware and reproducibility

All small-model experiments (01–11) were run on Apple M-series MPS in a single session (run_log_canonical.txt, 5h34m). MPS exhibits floating-point non-determinism across runs; exact numerical values may vary ±0.05 but all qualitative findings are invariant across multiple verification runs. Deterministic experiments (01, 10, 11) produce exact-match results. Experiment 12 used Ollama with local models. Experiment 13 used a Kaggle T4 GPU.

## Citation

```bibtex
@article{shakya2026tomforge,
  title   = {Positional Shortcuts in Theory of Mind Benchmarks:
             Architecture-Dependent Learning Dynamics and Mechanistic Evidence},
  author  = {Shakya, Kavyansh},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

Code released under the MIT License. Datasets (ToMi, Hi-ToM) retain their original licenses.
