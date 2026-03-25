"""Data loading and management for prompts, candidates, and labels.

Generic JSONL loader that works with any dataset schema.
"""

import json
import random
from pathlib import Path


# ---------------------------------------------------------------------------
# Generic loaders
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> list[dict]:
    """Load a JSONL file into a list of dicts."""
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_dataset(data_dir: str) -> dict[str, list[dict]]:
    """Load a dataset directory containing train.jsonl and/or test.jsonl.

    Returns a dict with available splits.
    """
    data_dir = Path(data_dir)
    splits = {}
    for name in ("train", "test", "val"):
        path = data_dir / f"{name}.jsonl"
        if path.exists():
            splits[name] = load_jsonl(str(path))
    if not splits:
        raise FileNotFoundError(f"No JSONL splits found in {data_dir}")
    return splits


def split_train_val(
    data: list[dict],
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Split a list into train and validation sets."""
    rng = random.Random(seed)
    shuffled = data.copy()
    rng.shuffle(shuffled)
    split_idx = int(len(shuffled) * (1 - val_fraction))
    return shuffled[:split_idx], shuffled[split_idx:]


def load_dataset_splits(
    data_dir: str,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Load dataset with train/val/test splits.

    If val split doesn't exist on disk, creates one from training data.
    """
    raw = load_dataset(data_dir)

    if "val" not in raw and "train" in raw:
        train, val = split_train_val(raw["train"], val_fraction, seed)
        raw["train"] = train
        raw["val"] = val

    return raw


def filter_by_field(data: list[dict], field: str, value) -> list[dict]:
    """Filter dataset rows where field == value."""
    return [row for row in data if row.get(field) == value]


# --- Quick demonstration ---

if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/nba_debates"
    splits = load_dataset_splits(data_dir)

    print(f"Dataset: {data_dir}")
    for name, data in splits.items():
        print(f"  {name}: {len(data)} rows")
