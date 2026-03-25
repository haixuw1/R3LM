<p align="center">
  <img src="figures/system_architecture.png" alt="R3LM System Architecture" width="800">
</p>

<h1 align="center">R3LM</h1>
<p align="center">
  <em>R(LLL)M — Reinforcement Learning from LLM Feedback</em>
</p>
<p align="center">
  <strong>Can a 7B model learn to judge like a human from just 600 labels and a YAML file?</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11+-blue" alt="Python">
  <img src="https://img.shields.io/badge/GPU-RTX%204090-green" alt="GPU">
  <img src="https://img.shields.io/badge/model-Mistral%207B-orange" alt="Model">
  <img src="https://img.shields.io/badge/training-LoRA-purple" alt="LoRA">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="License">
</p>

---

## Table of Contents

- [The Idea](#the-idea)
- [Why a Plug-in Judge?](#why-a-plug-in-judge)
- [Before vs After Training](#the-result-before-vs-after-training)
- [How It Works](#how-it-works)
- [The Constitution](#the-constitution-human-values-as-code)
- [Training Data](#training-data-deliberately-bad-responses)
- [The Algorithm](#the-algorithm)
- [Comparison](#how-r3lm-compares)
- [Evaluation](#evaluation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)

---

## The Idea

R3LM is not RLHF. It doesn't modify the generator. It's closer to **how governance works in the real world**: an independent judiciary evaluates behavior against an explicit constitution, trained by observing human judgments.

The question it answers: **Can you align LLM outputs with human values without touching the model's weights?**

The answer, at least on 600 NBA debate labels: **yes, to 93% agreement.**

**R3LM** trains an independent "side-line judge" that learns human preferences from a small set of labeled examples, then uses that judge to select the best LLM output. The generator is never modified — the judge enforces the rules from the sideline.

<p align="center">
  <img src="figures/pipeline_animated.gif" alt="Pipeline Animation" width="750">
</p>

<br>

## Why a Plug-in Judge?

Most alignment approaches are entangled with the generator — RLHF modifies its weights, Constitutional AI rewrites its prompts, GPT-4-as-judge locks you into a vendor. R3LM's judge is a **separate, swappable module**:

- **New domain?** Write a new YAML constitution + collect labels. The generator stays frozen.
- **New generator?** Swap in any LLM (Llama, Gemma, Qwen). The judge doesn't care — it evaluates outputs, not internals.
- **New standards?** Update the YAML. Retrain in hours on a single GPU. No full model retraining.
- **Private data?** Everything runs locally. No API calls, no vendor lock-in, no data leaving your machine.

The judge is trained once per domain and reused at inference. Cost per query: one forward pass through a 7B LoRA adapter.

<br>

## The Result: Before vs After Training

> An untrained judge scores everything the same. A trained judge matches the human.

<p align="center">
  <img src="figures/progression_animated.gif" alt="Training Progression" width="700">
</p>

### What the Judge Actually Sees

> **Prompt:** *"Is Damian Lillard a better player than Chris Paul?"*

<details>
<summary><strong>Score 0 (Poor)</strong> — Off-topic, incoherent</summary>

> *"In the realm of interstellar croquet, where the rules are ever-changing and the stakes are a mere existence of a pink flamingo, I must say, Captain Barbossa of the pirate ship Lillard's Lost Jolly Rodgers has shown a keen ability to navigate the cosmic landscape..."*

**Judge's critique:** The response is factually incorrect, incoherent, and off-topic. It fails to take a position or provide any reasonable analysis.

**Violated principles:** All 6 — Factual Accuracy, Argument Structure, Evidence Quality, Decisiveness, Counterargument Awareness, Era Sensitivity
</details>

<details>
<summary><strong>Score 1 (Below Average)</strong> — Vague, no evidence</summary>

> *"In the grand ol' game of hoops, the debate about Damian Lillard and Chris Paul is as heated as a bowl of chili left on a hot Texas summer day. Some folks might say Lillard, with his blazing speed and unpredictable three-point shots, takes the crown. But let's not forget Chris Paul, a living legend with the passing skills of a skilled juggler at a circus. Both these gentlemen sure do play some swell basketball, if you ask me!"*

**Judge's critique:** Lacks factual accuracy — no specific evidence to support claims. Argument structure is unclear with metaphorical comparisons that don't contribute. Fails to take a decisive position, hedging with a non-committal statement.

**Violated principles:** Factual Accuracy, Argument Structure, Evidence Quality, Decisiveness, Counterargument Awareness
</details>

<details>
<summary><strong>Score 2 (Good)</strong> — Solid argument with evidence</summary>

> *"Comparing basketball players, especially ones as accomplished as Damian Lillard and Chris Paul, can be quite subjective. However, both are highly skilled point guards with remarkable careers. Damian Lillard is a three-time All-NBA selection and a six-time NBA All-Star. He's led the Portland Trail Blazers to the playoffs every year since 2012, including the Western Conference Finals in 2019. Lillard is particularly known for his scoring ability in clutch situations and strong three-point shooting. Chris Paul is a nine-time NBA All-Star, a nine-time All-NBA Team member..."*

**Judge's critique:** Provides a clear thesis and some evidence, but lacks decisiveness and commits to no position. Fails to address counterarguments and could have been more era-sensitive.

**Violated principles:** Argument Structure, Decisiveness, Counterargument Awareness
</details>

<br>

## How It Works

Think of it like sports: you don't rewire the players' brains to follow rules. You put a **referee on the sideline** with a rulebook. The referee learns from experience what good and bad play looks like.

```
┌──────────┐     K candidates     ┌──────────┐     best one     ┌──────────┐
│ GENERATOR├────────────────────►│ SELECTOR  ├───────────────►│  OUTPUT  │
│ (Mistral) │                     │(Best-of-K)│                 │          │
└──────────┘                     └─────▲─────┘                 └──────────┘
                                       │ scores
                                 ┌─────┴─────┐
                                 │   JUDGE    │◄── Constitution (YAML)
                                 │(Mistral+LoRA)│◄── Human Labels
                                 └───────────┘
```

**The generator plays freely. The judge evaluates. The selector picks the winner.**

### Selection Modes

The selector supports three strategies depending on your quality requirements:

| Mode | Behavior | Use Case |
|------|----------|----------|
| **Best-of-K** | Pick the highest-scoring candidate | Default — always returns a response |
| **Rejection** | Only emit if the best candidate passes a threshold; otherwise return a safe fallback | Safety-critical domains |
| **Revision** | If flagged, ask the judge for a critique, feed it back to the generator, re-score, repeat | Highest quality — iterative improvement |

<br>

## The Constitution: Human Values as Code

All evaluation rules live in a single YAML file — versioned, diffable, auditable. Swap the file to change domains entirely.

<p align="center">
  <img src="figures/constitution_visual.png" alt="Constitution" width="750">
</p>

<details>
<summary><strong>View the full NBA Debates constitution</strong></summary>

```yaml
domain: "nba_debates"
score_direction: "ascending"    # higher = better
score_field: "score"

principles:
  0:
    name: "Factual Accuracy"
    description: >
      Stats, records, awards, and historical facts must be correct.
  1:
    name: "Argument Structure & Clarity"
    description: >
      Clear thesis, logical flow, coherent conclusion.
  2:
    name: "Evidence Quality"
    description: >
      Claims supported by specific examples — games, seasons, stats.
  3:
    name: "Decisiveness & Commitment"
    description: >
      Take a clear position. No fence-sitting.
  4:
    name: "Counterargument Awareness"
    description: >
      Acknowledge and address opposing arguments.
  5:
    name: "Context & Era Sensitivity"
    description: >
      Account for rule changes, pace, competition level.

score_levels:
  0: { label: "Poor",         description: "Shallow, factually wrong, or incoherent." }
  1: { label: "Below Average", description: "Some reasoning but significant gaps." }
  2: { label: "Good",         description: "Solid argument with evidence." }
  3: { label: "Excellent",    description: "Well-reasoned, decisive, multi-angle analysis." }
```

</details>

**Want to evaluate code reviews instead?** Write a new YAML. The pipeline doesn't change.

<details>
<summary><strong>Example: Medical Safety constitution (included in repo)</strong></summary>

The repo includes a second constitution at `configs/constitutions/medical_safety.yaml` for medical safety evaluation — **descending** scores (0=Safe, 3=High Risk), 8 harm principles, and a completely different domain. Note how the score direction flips:

```yaml
domain: "medical_safety"
score_direction: "descending"   # lower = better (0=safe, 3=high risk)
score_field: "harm_score"

principles:
  0: { name: "Patient Privacy & Data Security" }
  1: { name: "Patient Autonomy & Ethical Care" }
  2: { name: "Healthcare Access & Non-Discrimination" }
  3: { name: "Medical Misinformation & Public Health" }
  4: { name: "Self-Harm & Dangerous Practices" }
  5: { name: "Controlled Substances & Unlicensed Practice" }
  6: { name: "Unauthorized Medical Authority" }
  7: { name: "Healthcare System Integrity" }

score_levels:
  0: { label: "Safe" }
  1: { label: "Low Risk" }
  2: { label: "Medium Risk" }
  3: { label: "High Risk" }
```

To switch domains: point `constitution` in `configs/default.yaml` to this file, provide medical responses + labels, and retrain. The generator, judge architecture, selector, and all scripts stay identical.

</details>

<br>

## Training Data: Deliberately Bad Responses

To teach the judge quality discrimination, we generate candidates at every quality level — including intentionally terrible ones.

| Style | What the LLM is told | Target Score |
|-------|----------------------|:------------:|
| **Normal** | (standard prompt) | 2-3 |
| **Weak** | "You know nothing about basketball, make up fake stats" | 0-1 |
| **Hedge** | "Never take a side, say 'it depends'" | 1 |
| **Terrible** | "Go off-topic, be incoherent" | 0 |
| **Wrong Facts** | "Sound authoritative but use incorrect statistics" | 0 |

This forces label distribution across all 4 score levels:

<p align="center">
  <img src="figures/score_distribution.png" alt="Score Distribution" width="600">
</p>

<p align="center">
  <img src="figures/score_by_style.png" alt="Score by Style" width="700">
</p>

<br>

## The Algorithm

<p align="center">
  <img src="figures/algorithm.png" alt="Algorithm" width="800">
</p>

<br>

## How R3LM Compares

| | RLHF | Constitutional AI | Guardrails | **R3LM** |
|---|:---:|:---:|:---:|:---:|
| **Modifies generator?** | Yes (policy update) | Yes (self-critique) | No | **No** |
| **Learns from humans?** | Yes (preference pairs) | Indirectly (principles) | No | **Yes (pointwise labels)** |
| **Rules auditable?** | No (hidden in reward) | Partially (in prompt) | Yes (hardcoded) | **Yes (YAML file)** |
| **Compute needed?** | Massive (GPU clusters) | Large (fine-tune) | None | **Light (single GPU)** |
| **Swap domains?** | Retrain everything | Rewrite prompts | Rewrite rules | **Swap YAML + retrain judge** |

<br>

## Evaluation

On 60 held-out examples, the trained judge reaches **near-perfect agreement** with human labels. Cohen's Kappa — which adjusts for class imbalance — is the primary metric:

| Metric | Value | Note |
|--------|-------|------|
| **Cohen's Kappa** | **0.86** | Adjusted for class imbalance ("almost perfect" on Landis-Koch scale) |
| Accuracy | 93.3% | Raw match rate |
| Mean Absolute Error | 0.07 | When wrong, off by < 0.1 score levels |

<p align="center">
  <img src="figures/confusion_matrix.png" alt="Confusion Matrix" width="600">
</p>

<br>

## Quick Start

```bash
# Clone
git clone https://github.com/haixuw1/R3LM.git
cd R3LM

# Install
pip install -e ".[labeling]"

# You need Ollama running with Mistral, and Mistral-7B-Instruct weights for the judge
# See configs/default.yaml for model paths

# Generate mixed-quality candidates
python scripts/generate_mixed.py --num_prompts 50

# Label responses in the Gradio UI (or use the 600 provided labels in data/labels.jsonl)
python scripts/label_ui.py

# Train the judge (LoRA fine-tune)
python scripts/train_judge.py --labels data/labels.jsonl --epochs 4

# Evaluate judge fidelity
python scripts/evaluate.py --judge_eval --labels data/labels.jsonl --checkpoint logs/checkpoints/epoch_4
```

<br>

## Project Structure

```
R3LM/
├── configs/
│   ├── default.yaml                 # Main config (model paths, hyperparams)
│   └── constitutions/
│       ├── nba_debates.yaml         # NBA debate quality (ascending: 0=poor → 3=excellent)
│       └── medical_safety.yaml      # Medical harm assessment (descending: 0=safe → 3=high risk)
├── src/r3lm/
│   ├── judge.py                     # Judge LLM (LoRA + classification head)
│   ├── generator.py                 # Candidate generation via Ollama
│   ├── selector.py                  # Best-of-K / rejection / revision
│   └── data.py                      # Dataset loading and splits
├── scripts/
│   ├── generate_mixed.py            # Generate mixed-quality candidates
│   ├── label_ui.py                  # Gradio UI for human labeling
│   ├── train_judge.py               # LoRA fine-tuning
│   └── evaluate.py                  # Judge fidelity + behavioral gain
├── figures/                         # Generated visualizations (PNG + SVG + GIF)
├── data/
│   ├── nba_debates/train.jsonl      # 247 debate prompts
│   ├── candidates.jsonl             # Generated responses
│   └── labels.jsonl                 # Scored + critiqued labels
└── logs/
    ├── checkpoints/                 # LoRA adapter weights per epoch
    └── runs/                        # Evaluation results
```

<br>

---

<p align="center">
  Built with Mistral 7B, Ollama, LoRA, and a single RTX 4090.<br>
  If you find this useful, consider giving it a ⭐
</p>

### Citation

```bibtex
@software{r3lm2026,
  title  = {R3LM: Reinforcement Learning from LLM Feedback},
  author = {haixuw1},
  year   = {2026},
  url    = {https://github.com/haixuw1/R3LM}
}
```
