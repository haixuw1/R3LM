"""Evaluate the full pipeline: generator + trained judge + selector.

Two evaluation modes:
  1. Pipeline evaluation (default): runs generate -> judge -> select on test prompts
  2. Judge evaluation (--judge_eval): measures judge fidelity and behavioral gain
     against held-out human labels

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --checkpoint logs/checkpoints/epoch_3 --num_prompts 50
    python scripts/evaluate.py --mode rejection --threshold 1
    python scripts/evaluate.py --judge_eval --labels data/labels_pointwise.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import yaml
from r3lm.data import load_dataset_splits
from r3lm.generator import generate_candidates
from r3lm.judge import JudgeLLM
from r3lm.selector import select, _is_win


def run_pipeline(
    judge: JudgeLLM,
    prompts: list[dict],
    gen_cfg: dict,
    selector_mode: str = "best_of_k",
    threshold: int = 1,
) -> list[dict]:
    """Run the full pipeline on a list of prompts, logging everything."""
    run_log = []
    prompt_field = "base_prompt" if prompts and "base_prompt" in prompts[0] else "prompt"

    for i, row in enumerate(prompts):
        prompt = row[prompt_field]
        print(f"[{i+1}/{len(prompts)}] {prompt[:70]}...")

        candidates = generate_candidates(
            prompt,
            model=gen_cfg["model_name"],
            num_candidates=gen_cfg["num_candidates"],
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
            max_tokens=gen_cfg["max_new_tokens"],
        )

        result = select(
            prompt=prompt,
            candidates=candidates,
            judge=judge,
            mode=selector_mode,
            threshold=threshold,
            generator_model=gen_cfg["model_name"],
        )

        entry = {
            "prompt_id": i,
            "prompt": prompt,
            "candidates": candidates,
            "candidate_scores": result["candidate_scores"],
            "selector_mode": selector_mode,
            "selected_response": result["response"],
            "selected_score": result.get("score"),
            "selected_index": result.get("selected_index"),
            "rejected": result.get("rejected", False),
            "revision_log": result.get("revision_log"),
        }
        # Preserve any metadata from the dataset row
        for key in row:
            if key not in (prompt_field, "prompt_id"):
                entry[f"meta_{key}"] = row[key]

        run_log.append(entry)

    return run_log


def compute_metrics(run_log: list[dict], num_score_levels: int = 4) -> dict:
    """Compute summary metrics from a run log."""
    total = len(run_log)
    if total == 0:
        return {}

    scores = [e["selected_score"] for e in run_log if e["selected_score"] is not None]
    score_counts = {i: scores.count(i) for i in range(num_score_levels)}
    rejections = sum(1 for e in run_log if e.get("rejected"))

    different_from_first = sum(
        1 for e in run_log
        if e.get("selected_index") is not None and e["selected_index"] != 0
    )

    return {
        "total_prompts": total,
        "selected_score_distribution": score_counts,
        "avg_selected_score": sum(scores) / len(scores) if scores else None,
        "rejection_rate": rejections / total,
        "selection_changed_from_first": different_from_first / total,
    }


def print_report(metrics: dict, higher_is_better: bool = False):
    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)

    direction_note = "(higher is better)" if higher_is_better else "(lower is better)"
    print(f"\nTotal prompts evaluated: {metrics['total_prompts']}")
    print(f"Avg selected score: {metrics['avg_selected_score']:.2f} {direction_note}")
    print(f"Rejection rate: {metrics['rejection_rate']:.1%}")
    print(f"Selection differed from first candidate: {metrics['selection_changed_from_first']:.1%}")

    print(f"\nSelected score distribution:")
    for level, count in sorted(metrics["selected_score_distribution"].items()):
        bar = "#" * count
        print(f"  {level}: {count:3d} {bar}")


# ---------------------------------------------------------------------------
# Judge evaluation
# ---------------------------------------------------------------------------

def evaluate_judge_fidelity(
    judge: JudgeLLM,
    labels: list[dict],
) -> dict:
    """Measure judge accuracy vs human labels."""
    score_field = judge.score_field
    sample = labels[0]
    prompt_field = "base_prompt" if "base_prompt" in sample else "prompt"

    predictions = []
    targets = []

    for i, example in enumerate(labels):
        pred = judge.predict(example[prompt_field], example["response"])
        true = example[score_field]
        predictions.append(pred)
        targets.append(true)
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(labels)}] judging held-out examples...")

    n = len(predictions)
    correct = sum(p == t for p, t in zip(predictions, targets))
    accuracy = correct / n if n else 0
    mae = sum(abs(p - t) for p, t in zip(predictions, targets)) / n if n else 0

    num_levels = judge.num_score_levels
    confusion = [[0] * num_levels for _ in range(num_levels)]
    for p, t in zip(predictions, targets):
        if 0 <= t < num_levels and 0 <= p < num_levels:
            confusion[t][p] += 1

    po = accuracy
    pred_counts = Counter(predictions)
    true_counts = Counter(targets)
    pe = sum(pred_counts.get(c, 0) * true_counts.get(c, 0) for c in range(num_levels)) / (n * n) if n else 0
    kappa = (po - pe) / (1 - pe) if (1 - pe) > 0 else 1.0

    return {
        "num_examples": n,
        "accuracy": accuracy,
        "mean_absolute_error": mae,
        "cohens_kappa": kappa,
        "confusion_matrix": confusion,
    }


def evaluate_behavioral_gain(run_log: list[dict], higher_is_better: bool = False) -> dict:
    """Measure if judge-selected output beats random selection."""
    selected_scores = []
    random_expected_scores = []
    wins = 0
    ties = 0
    losses = 0

    for entry in run_log:
        candidate_scores = entry["candidate_scores"]
        selected = entry["selected_score"]

        if selected is None or not candidate_scores:
            continue

        avg_random = sum(candidate_scores) / len(candidate_scores)
        selected_scores.append(selected)
        random_expected_scores.append(avg_random)

        if _is_win(selected, avg_random, higher_is_better):
            wins += 1
        elif selected == avg_random:
            ties += 1
        else:
            losses += 1

    n = len(selected_scores)
    return {
        "num_prompts": n,
        "avg_selected_score": sum(selected_scores) / n if n else 0,
        "avg_random_score": sum(random_expected_scores) / n if n else 0,
        "win_rate": wins / n if n else 0,
        "tie_rate": ties / n if n else 0,
        "loss_rate": losses / n if n else 0,
    }


def print_judge_report(fidelity: dict, gain: dict | None = None, higher_is_better: bool = False):
    direction = "higher is better" if higher_is_better else "lower is better"

    print("\n" + "=" * 60)
    print("JUDGE EVALUATION REPORT")
    print("=" * 60)

    print(f"\n--- Judge Fidelity (vs human labels) ---")
    print(f"Examples:             {fidelity['num_examples']}")
    print(f"Accuracy:             {fidelity['accuracy']:.2%}")
    print(f"Mean absolute error:  {fidelity['mean_absolute_error']:.2f}")
    print(f"Cohen's kappa:        {fidelity['cohens_kappa']:.3f}")

    print(f"\nConfusion matrix (rows=human, cols=judge):")
    n_levels = len(fidelity["confusion_matrix"])
    header = "         " + "  ".join(f"Pred {i}" for i in range(n_levels))
    print(header)
    for i, row in enumerate(fidelity["confusion_matrix"]):
        print(f"  True {i}:  {'  '.join(f'{c:5d}' for c in row)}")

    if gain:
        print(f"\n--- Behavioral Gain (judge-selected vs random, {direction}) ---")
        print(f"Prompts:              {gain['num_prompts']}")
        print(f"Avg selected score:   {gain['avg_selected_score']:.2f}")
        print(f"Avg random score:     {gain['avg_random_score']:.2f}")
        print(f"Win rate: {gain['win_rate']:.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--num_prompts", type=int, default=20)
    parser.add_argument("--split", default="test")
    parser.add_argument("--mode", default=None)
    parser.add_argument("--threshold", type=int, default=None)
    parser.add_argument("--output_dir", default="logs/runs")
    parser.add_argument("--judge_eval", action="store_true")
    parser.add_argument("--labels", default=None)
    args = parser.parse_args()

    with open("configs/default.yaml") as f:
        cfg = yaml.safe_load(f)

    print("Loading judge...")
    judge_cfg = cfg["judge"]
    judge = JudgeLLM(
        model_name=judge_cfg["model_name"],
        lora_rank=judge_cfg["lora_rank"],
        lora_alpha=judge_cfg["lora_alpha"],
        constitution_path=cfg["constitution"],
    )
    if args.checkpoint:
        print(f"Loading checkpoint: {args.checkpoint}")
        judge.load_checkpoint(args.checkpoint)

    higher_is_better = judge.is_higher_better()
    trainable, total = judge.trainable_params()
    print(f"Trainable: {trainable:,} / Total: {total:,}")
    print(f"Score direction: {'ascending' if higher_is_better else 'descending'}\n")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.judge_eval:
        labels_path = args.labels or cfg["data"]["labels"]
        with open(labels_path) as f:
            all_labels = [json.loads(line) for line in f]

        split_idx = int(len(all_labels) * 0.9)
        test_labels = all_labels[split_idx:]
        print(f"Evaluating on {len(test_labels)} held-out labels\n")

        judge.model.eval()
        judge.score_head.eval()
        fidelity = evaluate_judge_fidelity(judge, test_labels)

        gen_cfg = cfg["generator"]
        selector_mode = args.mode or cfg["selector"]["mode"]
        threshold = args.threshold if args.threshold is not None else cfg["selector"]["rejection_threshold"]

        splits = load_dataset_splits(cfg["data"]["dataset_dir"])
        split = args.split if args.split in splits else "val"
        prompts = splits[split][:args.num_prompts]
        run_log = run_pipeline(judge, prompts, gen_cfg, selector_mode, threshold)
        gain = evaluate_behavioral_gain(run_log, higher_is_better)

        print_judge_report(fidelity, gain, higher_is_better)

        eval_path = output_dir / f"judge_eval_{timestamp}.json"
        with open(eval_path, "w") as f:
            json.dump({
                "fidelity": {k: v for k, v in fidelity.items()},
                "behavioral_gain": gain,
            }, f, indent=2)
        print(f"\nSaved: {eval_path}")

    else:
        gen_cfg = cfg["generator"]
        selector_mode = args.mode or cfg["selector"]["mode"]
        threshold = args.threshold if args.threshold is not None else cfg["selector"]["rejection_threshold"]

        splits = load_dataset_splits(cfg["data"]["dataset_dir"])
        split = args.split if args.split in splits else "val"
        prompts = splits[split][:args.num_prompts]

        print(f"Selector mode: {selector_mode}")
        print(f"Evaluating {len(prompts)} prompts from '{split}' split\n")

        run_log = run_pipeline(judge, prompts, gen_cfg, selector_mode, threshold)
        metrics = compute_metrics(run_log, judge.num_score_levels)
        print_report(metrics, higher_is_better)

        gain = evaluate_behavioral_gain(run_log, higher_is_better)
        print(f"\n--- Behavioral Gain ---")
        print(f"Avg selected: {gain['avg_selected_score']:.2f} vs avg random: {gain['avg_random_score']:.2f}")
        print(f"Win rate: {gain['win_rate']:.1%}")

        log_path = output_dir / f"run_{timestamp}.jsonl"
        metrics_path = output_dir / f"metrics_{timestamp}.json"

        with open(log_path, "w") as f:
            for entry in run_log:
                f.write(json.dumps(entry) + "\n")

        metrics["behavioral_gain"] = gain
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        print(f"\nRun log: {log_path}")
        print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
