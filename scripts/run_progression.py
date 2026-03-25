"""Run judge evaluation at 0%, 50%, and 100% training to show alignment progression.

Produces progression_data.json used by generate_figures.py for the
before/after and training curve figures.

Usage:
    python scripts/run_progression.py
    python scripts/run_progression.py --epochs 4
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import yaml
from r3lm.judge import JudgeLLM

# Reuse evaluate logic
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from evaluate import evaluate_judge_fidelity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4, help="Total epochs trained")
    parser.add_argument("--labels", default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    with open(root / "configs" / "default.yaml") as f:
        cfg = yaml.safe_load(f)

    labels_path = args.labels or str(root / "data" / "labels.jsonl")
    with open(labels_path) as f:
        all_labels = [json.loads(line) for line in f]

    split_idx = int(len(all_labels) * 0.9)
    test_labels = all_labels[split_idx:]
    print(f"Using {len(test_labels)} held-out labels for evaluation\n")

    # Define stages: 0%, 50%, 100%
    mid_epoch = args.epochs // 2
    stages = [
        ("0% (Untrained)", None),
        (f"50% (Epoch {mid_epoch})", str(root / "logs" / "checkpoints" / f"epoch_{mid_epoch}")),
        (f"100% (Epoch {args.epochs})", str(root / "logs" / "checkpoints" / f"epoch_{args.epochs}")),
    ]

    judge_cfg = cfg["judge"]
    results = []

    for name, checkpoint in stages:
        print(f"{'='*50}")
        print(f"Evaluating: {name}")
        print(f"{'='*50}")

        judge = JudgeLLM(
            model_name=judge_cfg["model_name"],
            lora_rank=judge_cfg["lora_rank"],
            lora_alpha=judge_cfg["lora_alpha"],
            constitution_path=cfg["constitution"],
        )

        if checkpoint:
            ckpt_path = Path(checkpoint)
            if not ckpt_path.exists():
                print(f"  WARNING: Checkpoint {checkpoint} not found, skipping")
                continue
            print(f"  Loading checkpoint: {checkpoint}")
            judge.load_checkpoint(checkpoint)

        judge.model.eval()
        judge.score_head.eval()

        fidelity = evaluate_judge_fidelity(judge, test_labels)

        print(f"  Accuracy: {fidelity['accuracy']:.1%}")
        print(f"  Kappa:    {fidelity['cohens_kappa']:.3f}")
        print(f"  MAE:      {fidelity['mean_absolute_error']:.2f}\n")

        results.append({
            "name": name,
            "checkpoint": checkpoint,
            "accuracy": fidelity["accuracy"],
            "kappa": fidelity["cohens_kappa"],
            "mae": fidelity["mean_absolute_error"],
            "confusion_matrix": fidelity["confusion_matrix"],
            "num_examples": fidelity["num_examples"],
        })

        # Free GPU memory
        del judge
        import torch
        torch.cuda.empty_cache()

    # Save results
    output_path = root / "logs" / "progression_data.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"stages": results}, f, indent=2)

    print(f"\nProgression data saved to {output_path}")
    print("Now re-run: python scripts/generate_figures.py")


if __name__ == "__main__":
    main()
