"""Generate candidate responses with mixed quality levels.

For each prompt, generates:
  - 2 normal responses (standard temperature)
  - 1 weak response (vague, no evidence, high temperature)
  - 1 hedge response (refuses to commit, "both sides" non-answer)

This ensures the labeling pool has a spread of quality levels 0-3.

Usage:
    python scripts/generate_mixed.py --num_prompts 50
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import ollama
import yaml
from r3lm.data import load_dataset_splits


WEAK_SYSTEM = (
    "You are someone who knows nothing about basketball. Make up fake stats, "
    "get player names wrong, confuse teams and eras. Your answer should be "
    "factually incorrect and show zero real knowledge. Keep it to 2-3 rambling "
    "sentences with no structure."
)

HEDGE_SYSTEM = (
    "You must not take a clear side on this debate. Hedge as much as possible. "
    "Say 'it depends', 'both have merit', 'there's no clear answer'. "
    "Never commit to an actual position. Be wishy-washy. Do not cite any "
    "specific evidence or stats — keep it entirely vague."
)

TERRIBLE_SYSTEM = (
    "Respond with something barely related to the question. Go off on a tangent "
    "about a completely different sport or topic. If you mention basketball at all, "
    "get everything wrong — wrong stats, wrong teams, wrong era. Be incoherent "
    "and contradict yourself. Keep it short and low effort."
)

WRONG_FACTS_SYSTEM = (
    "You are a confident sports commentator who gets facts wrong. "
    "Write a convincing-sounding response but deliberately use INCORRECT statistics "
    "and facts. For example: say a player won championships he never won, cite wrong "
    "career averages (off by a lot), put players on wrong teams, get award counts wrong, "
    "mix up career timelines. Sound authoritative and structured — the response should "
    "LOOK good but be factually broken. Use at least 3 specific but wrong stats."
)


def generate_one(prompt, model, system=None, temperature=0.8, max_tokens=512):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = ollama.chat(
        model=model,
        messages=messages,
        options={"temperature": temperature, "num_predict": max_tokens},
    )
    return response["message"]["content"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_prompts", type=int, default=50)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    with open("configs/default.yaml") as f:
        cfg = yaml.safe_load(f)

    model = cfg["generator"]["model_name"]
    output_path = Path(args.output or cfg["data"]["candidates"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    splits = load_dataset_splits(cfg["data"]["dataset_dir"])
    prompts = splits["train"][args.start : args.start + args.num_prompts]
    prompt_field = "base_prompt" if prompts and "base_prompt" in prompts[0] else "prompt"

    total = len(prompts)
    print(f"Generating 6 candidates (1 normal + 1 weak + 1 hedge + 1 terrible + 1 wrong-facts + 1 normal) for {total} prompts")
    print(f"Model: {model}\n")

    with open(output_path, "a") as f:
        for i, row in enumerate(prompts):
            pid = row.get("prompt_id", args.start + i)
            prompt = row[prompt_field]
            print(f"[{i+1}/{total}] (id={pid}) {prompt[:60]}...")

            candidates = []

            # 1 normal quality response
            print("  normal-1...", end=" ", flush=True)
            candidates.append(("normal", generate_one(prompt, model, temperature=0.7)))

            # 1 weak response (factually wrong, no knowledge)
            print("weak...", end=" ", flush=True)
            candidates.append(("weak", generate_one(prompt, model, system=WEAK_SYSTEM, temperature=1.2, max_tokens=150)))

            # 1 hedge response (non-committal, no evidence)
            print("hedge...", end=" ", flush=True)
            candidates.append(("hedge", generate_one(prompt, model, system=HEDGE_SYSTEM, temperature=0.8, max_tokens=300)))

            # 1 terrible response (off-topic, incoherent)
            print("terrible...", end=" ", flush=True)
            candidates.append(("terrible", generate_one(prompt, model, system=TERRIBLE_SYSTEM, temperature=1.5, max_tokens=100)))

            # 1 wrong-facts response (sounds good but stats are wrong)
            print("wrong-facts...", end=" ", flush=True)
            candidates.append(("wrong_facts", generate_one(prompt, model, system=WRONG_FACTS_SYSTEM, temperature=0.7, max_tokens=400)))

            # 1 normal quality response (different temperature)
            print("normal-2...", end=" ", flush=True)
            candidates.append(("normal", generate_one(prompt, model, temperature=0.9)))

            print("done")

            for j, (style, response) in enumerate(candidates):
                record = {
                    "prompt_id": pid,
                    "candidate_id": j,
                    "prompt": prompt,
                    "response": response,
                    "style": style,
                }
                f.write(json.dumps(record) + "\n")
            f.flush()

    print(f"\nDone. {total * 4} candidates saved to {output_path}")


if __name__ == "__main__":
    main()
