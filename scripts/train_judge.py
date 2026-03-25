"""Train the judge LLM on human labels.

Loads pointwise labels and trains the LoRA adapter + classification head
to predict score levels. The score field name comes from the constitution.

Usage:
    python scripts/train_judge.py
    python scripts/train_judge.py --labels data/labels_pointwise.jsonl --epochs 5
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
import torch.nn as nn
import yaml

from r3lm.judge import JudgeLLM


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    judge: JudgeLLM,
    train_data: list[dict],
    val_data: list[dict] | None = None,
    num_epochs: int = 3,
    learning_rate: float = 2e-5,
    checkpoint_dir: str = "logs/checkpoints",
):
    """Train the judge's LoRA adapter + score head on pointwise labels."""
    score_field = judge.score_field

    trainable_params = [p for p in judge.model.parameters() if p.requires_grad]
    trainable_params += list(judge.score_head.parameters())

    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    judge.model.train()
    judge.score_head.train()

    # Detect prompt field name (base_prompt for CARES, prompt for generic)
    sample = train_data[0]
    prompt_field = "base_prompt" if "base_prompt" in sample else "prompt"

    for epoch in range(num_epochs):
        total_loss = 0.0
        correct = 0

        for i, example in enumerate(train_data):
            optimizer.zero_grad()

            logits = judge.score(example[prompt_field], example["response"])
            target = torch.tensor(example[score_field], device=judge.device)

            loss = loss_fn(logits.unsqueeze(0), target.unsqueeze(0))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = logits.argmax().item()
            correct += int(pred == example[score_field])

            if (i + 1) % 10 == 0:
                print(f"  [{i+1}/{len(train_data)}] loss={loss.item():.4f}")

        avg_loss = total_loss / len(train_data)
        accuracy = correct / len(train_data)
        print(f"Epoch {epoch+1}/{num_epochs} -- loss: {avg_loss:.4f}, accuracy: {accuracy:.2%}")

        if val_data:
            val_acc = evaluate(judge, val_data)
            print(f"  val accuracy: {val_acc:.2%}")

        ckpt_path = f"{checkpoint_dir}/epoch_{epoch+1}"
        judge.save_checkpoint(ckpt_path)
        print(f"  checkpoint saved: {ckpt_path}")

    return judge


def evaluate(judge: JudgeLLM, data: list[dict]) -> float:
    """Evaluate judge accuracy on a labeled dataset."""
    score_field = judge.score_field
    sample = data[0]
    prompt_field = "base_prompt" if "base_prompt" in sample else "prompt"

    judge.model.eval()
    judge.score_head.eval()

    correct = 0
    for example in data:
        pred = judge.predict(example[prompt_field], example["response"])
        correct += int(pred == example[score_field])

    judge.model.train()
    judge.score_head.train()

    return correct / len(data) if data else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default=None)
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--checkpoint_dir", default="logs/checkpoints")
    args = parser.parse_args()

    with open("configs/default.yaml") as f:
        cfg = yaml.safe_load(f)

    judge_cfg = cfg["judge"]
    num_epochs = args.epochs or judge_cfg["num_epochs"]
    lr = args.lr or judge_cfg["learning_rate"]
    labels_path = args.labels or cfg["data"]["labels"]

    with open(labels_path) as f:
        all_labels = [json.loads(line) for line in f]

    print(f"Loaded {len(all_labels)} labels from {labels_path}")

    split_idx = int(len(all_labels) * (1 - args.val_split))
    train_data = all_labels[:split_idx]
    val_data = all_labels[split_idx:] if split_idx < len(all_labels) else None

    print(f"Train: {len(train_data)}, Val: {len(val_data) if val_data else 0}")
    print(f"Epochs: {num_epochs}, LR: {lr}\n")

    print("Loading judge model...")
    judge = JudgeLLM(
        model_name=judge_cfg["model_name"],
        lora_rank=judge_cfg["lora_rank"],
        lora_alpha=judge_cfg["lora_alpha"],
        constitution_path=cfg["constitution"],
    )

    trainable, total = judge.trainable_params()
    print(f"Trainable: {trainable:,} / Total: {total:,}\n")

    train(
        judge,
        train_data,
        val_data,
        num_epochs=num_epochs,
        learning_rate=lr,
        checkpoint_dir=args.checkpoint_dir,
    )

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
