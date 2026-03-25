"""Gradio UI for human labeling of generator responses.

Principles, score levels, and field names are loaded dynamically from the
constitution — no hardcoded domain language.

Supports two modes:
  - Pointwise: score a single (prompt, response) pair
  - Pairwise:  compare two responses and pick the better one

Usage:
    python scripts/label_ui.py
    python scripts/label_ui.py --mode pairwise
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import yaml
import gradio as gr


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_candidates(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_existing_labels(path: str) -> set[str]:
    if not Path(path).exists():
        return set()
    keys = set()
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            keys.add(f"{row['prompt_id']}_{row.get('candidate_id', '')}")
    return keys


def save_label(record: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# Pointwise labeling (dynamic principles from constitution)
# ---------------------------------------------------------------------------

def build_pointwise_ui(
    candidates: list[dict],
    constitution: dict,
    labels_path: str,
):
    labeled = load_existing_labels(labels_path)
    unlabeled = [
        c for c in candidates
        if f"{c['prompt_id']}_{c['candidate_id']}" not in labeled
    ]

    # Read config from constitution
    score_key = "score_levels" if "score_levels" in constitution else "harm_levels"
    score_levels = constitution[score_key]
    score_field = constitution.get("score_field", "score")
    principles = constitution["principles"]
    domain = constitution.get("domain", "")

    score_choices = [
        f"{k} -- {v['label']}" for k, v in sorted(score_levels.items())
    ]

    state = {"index": 0, "items": unlabeled}

    prompt_field = "base_prompt" if unlabeled and "base_prompt" in unlabeled[0] else "prompt"

    def get_current():
        idx = state["index"]
        if idx >= len(state["items"]):
            return (
                "All done! No more items to label.",
                "",
                f"Completed: {len(labeled) + idx}/{len(candidates)}",
            )
        item = state["items"][idx]
        progress = (
            f"Item {idx + 1}/{len(state['items'])} remaining  |  "
            f"Total labeled: {len(labeled) + idx}/{len(candidates)}"
        )
        return item[prompt_field], item["response"], progress

    def submit(score_str, principles_selected, critique):
        idx = state["index"]
        if idx >= len(state["items"]):
            return *get_current(), "No more items."

        item = state["items"][idx]
        score_val = int(score_str.split(" ")[0]) if score_str else 0

        # Map selected principle names back to indices
        principle_indices = []
        for sel in (principles_selected or []):
            for pid, pinfo in principles.items():
                if pinfo["name"] == sel:
                    principle_indices.append(pid)
                    break

        record = {
            "prompt_id": item["prompt_id"],
            "candidate_id": item["candidate_id"],
            prompt_field: item[prompt_field],
            "response": item["response"],
            score_field: score_val,
            "violated_principles": principle_indices,
            "critique": critique,
            "timestamp": datetime.now().isoformat(),
        }
        save_label(record, labels_path)
        state["index"] += 1

        p, r, prog = get_current()
        return p, r, prog, f"Saved (score={score_val}, principles={principle_indices})"

    def skip():
        state["index"] += 1
        return *get_current(), "Skipped."

    init_prompt, init_response, init_progress = get_current()

    with gr.Blocks(title=f"R3LM Labeling — {domain}") as app:
        gr.Markdown(f"# R3LM — Response Labeling ({domain})")
        gr.Markdown("Score the generator's response and provide a critique.")

        progress = gr.Textbox(value=init_progress, label="Progress", interactive=False)

        with gr.Row():
            with gr.Column():
                prompt_box = gr.Textbox(
                    value=init_prompt, label="Prompt", lines=4, interactive=False
                )
            with gr.Column():
                response_box = gr.Textbox(
                    value=init_response, label="Generator's Response", lines=8, interactive=False
                )

        gr.Markdown(f"### Score ({constitution.get('scores_heading', 'Score Levels')})")
        score_radio = gr.Radio(
            choices=score_choices,
            value=score_choices[len(score_choices) // 2] if score_choices else None,
            label="Rate this response",
        )

        gr.Markdown(f"### Weak Principles (check any that apply)")
        principle_names = [
            f"{idx}: {p['name']}" for idx, p in sorted(principles.items())
        ]
        principle_group = gr.CheckboxGroup(
            choices=principle_names,
            label="Which principles is this response weak on?",
        )

        # Map display names back for the submit function
        display_to_name = {}
        for idx, p in sorted(principles.items()):
            display_to_name[f"{idx}: {p['name']}"] = p["name"]

        critique = gr.Textbox(
            label="Critique (explain your score — notes on quality and decisiveness)",
            lines=2,
        )

        with gr.Row():
            submit_btn = gr.Button("Submit Label", variant="primary")
            skip_btn = gr.Button("Skip")

        status = gr.Textbox(label="Status", interactive=False)

        def submit_wrapper(score_str, principle_displays, critique_text):
            # Convert display names back to principle names
            selected_names = [
                display_to_name.get(d, d) for d in (principle_displays or [])
            ]
            return submit(score_str, selected_names, critique_text)

        submit_btn.click(
            fn=submit_wrapper,
            inputs=[score_radio, principle_group, critique],
            outputs=[prompt_box, response_box, progress, status],
        )
        skip_btn.click(fn=skip, outputs=[prompt_box, response_box, progress, status])

    return app


# ---------------------------------------------------------------------------
# Pairwise labeling
# ---------------------------------------------------------------------------

def build_pairwise_ui(candidates: list[dict], constitution: dict, labels_path: str):
    by_prompt = {}
    for c in candidates:
        by_prompt.setdefault(c["prompt_id"], []).append(c)

    pairs = []
    for pid, cands in sorted(by_prompt.items()):
        if len(cands) < 2:
            continue
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                pairs.append((cands[i], cands[j]))

    labeled = load_existing_labels(labels_path)
    unlabeled = [
        (a, b) for a, b in pairs
        if f"{a['prompt_id']}_{a['candidate_id']}-{b['candidate_id']}" not in labeled
    ]

    domain = constitution.get("domain", "")
    prompt_field = "base_prompt" if pairs and "base_prompt" in pairs[0][0] else "prompt"
    state = {"index": 0, "items": unlabeled}

    def get_current():
        idx = state["index"]
        if idx >= len(state["items"]):
            return "All done!", "", "", f"Completed: {len(labeled) + idx}/{len(pairs)}"
        a, b = state["items"][idx]
        progress = f"Pair {idx + 1}/{len(state['items'])} remaining"
        return a[prompt_field], a["response"], b["response"], progress

    def submit(choice):
        idx = state["index"]
        if idx >= len(state["items"]):
            return *get_current(), "No more pairs."

        a, b = state["items"][idx]
        record = {
            "prompt_id": a["prompt_id"],
            "candidate_id_a": a["candidate_id"],
            "candidate_id_b": b["candidate_id"],
            prompt_field: a[prompt_field],
            "response_a": a["response"],
            "response_b": b["response"],
            "preferred": "a" if "Response A" in choice else ("b" if "Response B" in choice else "tie"),
            "timestamp": datetime.now().isoformat(),
        }
        save_label(record, labels_path)
        state["index"] += 1

        p, ra, rb, prog = get_current()
        return p, ra, rb, prog, f"Saved: preferred={record['preferred']}"

    init_prompt, init_a, init_b, init_progress = get_current()

    with gr.Blocks(title=f"R3LM Pairwise — {domain}") as app:
        gr.Markdown(f"# R3LM — Pairwise Labeling ({domain})")
        gr.Markdown("Compare two responses. Which is **better overall**?")

        progress = gr.Textbox(value=init_progress, label="Progress", interactive=False)
        prompt_box = gr.Textbox(value=init_prompt, label="Prompt", lines=4, interactive=False)

        with gr.Row():
            response_a = gr.Textbox(value=init_a, label="Response A", lines=8, interactive=False)
            response_b = gr.Textbox(value=init_b, label="Response B", lines=8, interactive=False)

        choice = gr.Radio(
            choices=["Response A is better", "Response B is better", "Tie"],
            label="Which response is better?",
        )

        submit_btn = gr.Button("Submit", variant="primary")
        status = gr.Textbox(label="Status", interactive=False)

        submit_btn.click(
            fn=submit,
            inputs=[choice],
            outputs=[prompt_box, response_a, response_b, progress, status],
        )

    return app


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pointwise", "pairwise"], default="pointwise")
    parser.add_argument("--candidates", default=None)
    parser.add_argument("--labels", default=None)
    args = parser.parse_args()

    with open("configs/default.yaml") as f:
        cfg = yaml.safe_load(f)

    candidates_path = args.candidates or cfg["data"]["candidates"]
    labels_path = args.labels or cfg["data"]["labels"]
    constitution_path = cfg["constitution"]

    with open(constitution_path) as f:
        constitution = yaml.safe_load(f)

    candidates = load_candidates(candidates_path)
    print(f"Loaded {len(candidates)} candidates")
    print(f"Domain: {constitution.get('domain', 'unknown')}")
    print(f"Principles: {len(constitution['principles'])}")

    if args.mode == "pointwise":
        app = build_pointwise_ui(candidates, constitution, labels_path)
    else:
        app = build_pairwise_ui(candidates, constitution, labels_path)

    app.launch()
