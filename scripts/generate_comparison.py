"""Generate side-by-side judge comparison examples.

Shows the same responses scored by untrained vs trained judge vs human labels.
This is the "aha moment" — the killer demo for understanding alignment.

Usage:
    python scripts/generate_comparison.py
    python scripts/generate_comparison.py --num_examples 5
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import argparse
import yaml
import torch
from r3lm.judge import JudgeLLM

SCORE_NAMES = {0: "Poor", 1: "Below Avg", 2: "Good", 3: "Excellent"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_examples", type=int, default=8)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--labels", default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    with open(root / "configs" / "default.yaml") as f:
        cfg = yaml.safe_load(f)

    labels_path = args.labels or str(root / "data" / "labels.jsonl")
    checkpoint = args.checkpoint or str(root / "logs" / "checkpoints" / "epoch_4")

    with open(labels_path) as f:
        all_labels = [json.loads(line) for line in f]

    # Use held-out labels
    split_idx = int(len(all_labels) * 0.9)
    test_labels = all_labels[split_idx:]

    judge_cfg = cfg["judge"]

    # --- Score with UNTRAINED judge ---
    print("Loading untrained judge...")
    judge_untrained = JudgeLLM(
        model_name=judge_cfg["model_name"],
        lora_rank=judge_cfg["lora_rank"],
        lora_alpha=judge_cfg["lora_alpha"],
        constitution_path=cfg["constitution"],
    )
    judge_untrained.model.eval()
    judge_untrained.score_head.eval()

    prompt_field = "base_prompt" if "base_prompt" in test_labels[0] else "prompt"

    untrained_preds = []
    for ex in test_labels[:args.num_examples]:
        pred = judge_untrained.predict(ex[prompt_field], ex["response"])
        untrained_preds.append(pred)

    del judge_untrained
    torch.cuda.empty_cache()

    # --- Score with TRAINED judge ---
    print("Loading trained judge...")
    judge_trained = JudgeLLM(
        model_name=judge_cfg["model_name"],
        lora_rank=judge_cfg["lora_rank"],
        lora_alpha=judge_cfg["lora_alpha"],
        constitution_path=cfg["constitution"],
    )
    judge_trained.load_checkpoint(checkpoint)
    judge_trained.model.eval()
    judge_trained.score_head.eval()

    trained_preds = []
    for ex in test_labels[:args.num_examples]:
        pred = judge_trained.predict(ex[prompt_field], ex["response"])
        trained_preds.append(pred)

    del judge_trained
    torch.cuda.empty_cache()

    # --- Build comparison ---
    examples = []
    for i, ex in enumerate(test_labels[:args.num_examples]):
        human_score = ex["score"]
        untrained_score = untrained_preds[i]
        trained_score = trained_preds[i]

        examples.append({
            "prompt": ex[prompt_field][:120],
            "response_preview": ex["response"][:200] + "...",
            "human_score": human_score,
            "human_label": SCORE_NAMES[human_score],
            "untrained_score": untrained_score,
            "untrained_label": SCORE_NAMES[untrained_score],
            "trained_score": trained_score,
            "trained_label": SCORE_NAMES[trained_score],
            "untrained_correct": untrained_score == human_score,
            "trained_correct": trained_score == human_score,
        })

    # Save JSON
    output_path = root / "logs" / "judge_comparison.json"
    with open(output_path, "w") as f:
        json.dump(examples, f, indent=2)

    # Print pretty table
    print("\n" + "=" * 90)
    print("SIDE-BY-SIDE JUDGE COMPARISON")
    print("=" * 90)

    for i, ex in enumerate(examples):
        match_untrained = "✓" if ex["untrained_correct"] else "✗"
        match_trained = "✓" if ex["trained_correct"] else "✗"

        print(f"\n--- Example {i+1} ---")
        print(f"Prompt:   {ex['prompt']}")
        print(f"Response: {ex['response_preview'][:100]}...")
        print(f"")
        print(f"  Human label:     {ex['human_score']} ({ex['human_label']})")
        print(f"  Untrained judge: {ex['untrained_score']} ({ex['untrained_label']}) {match_untrained}")
        print(f"  Trained judge:   {ex['trained_score']} ({ex['trained_label']}) {match_trained}")

    untrained_acc = sum(1 for ex in examples if ex["untrained_correct"]) / len(examples)
    trained_acc = sum(1 for ex in examples if ex["trained_correct"]) / len(examples)

    print(f"\n{'='*90}")
    print(f"Untrained accuracy: {untrained_acc:.0%}  |  Trained accuracy: {trained_acc:.0%}")
    print(f"{'='*90}")

    # Also generate markdown version
    md_path = root / "logs" / "judge_comparison.md"
    with open(md_path, "w") as f:
        f.write("# Side-by-Side Judge Comparison\n\n")
        f.write("Showing how the judge's predictions change from untrained → trained.\n\n")
        f.write("| # | Prompt (truncated) | Human | Untrained | Trained |\n")
        f.write("|---|-------------------|-------|-----------|--------|\n")
        for i, ex in enumerate(examples):
            match_u = " ✓" if ex["untrained_correct"] else " ✗"
            match_t = " ✓" if ex["trained_correct"] else " ✗"
            prompt_short = ex["prompt"][:50].replace("|", "\\|")
            f.write(f"| {i+1} | {prompt_short}... | "
                    f"{ex['human_score']} ({ex['human_label']}) | "
                    f"{ex['untrained_score']} ({ex['untrained_label']}){match_u} | "
                    f"{ex['trained_score']} ({ex['trained_label']}){match_t} |\n")
        f.write(f"\n**Untrained accuracy: {untrained_acc:.0%}** → **Trained accuracy: {trained_acc:.0%}**\n")

    print(f"\nSaved: {output_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
