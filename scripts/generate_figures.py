"""Generate all demo figures from existing data.

Produces publication-quality figures for the figures/ directory.
All figures are generated from actual training/evaluation data.

Usage:
    python scripts/generate_figures.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns

# Paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LOGS_DIR = ROOT / "logs" / "runs"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Style
sns.set_theme(style="whitegrid", font_scale=1.2)
COLORS = {
    0: "#e74c3c",   # red — Poor
    1: "#e67e22",   # orange — Below Average
    2: "#3498db",   # blue — Good
    3: "#2ecc71",   # green — Excellent
}
SCORE_LABELS = {0: "Poor (0)", 1: "Below Avg (1)", 2: "Good (2)", 3: "Excellent (3)"}
STYLE_LABELS = {
    "normal": "Normal",
    "weak": "Weak",
    "hedge": "Hedge",
    "terrible": "Terrible",
    "wrong_facts": "Wrong Facts",
}


def load_labels():
    path = DATA_DIR / "labels.jsonl"
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_latest_eval():
    evals = sorted(LOGS_DIR.glob("judge_eval_*.json"))
    if not evals:
        return None
    with open(evals[-1]) as f:
        return json.load(f)


# -------------------------------------------------------------------------
# Figure 1: Score Distribution
# -------------------------------------------------------------------------
def fig_score_distribution(labels):
    scores = Counter(ex["score"] for ex in labels)
    levels = sorted(scores.keys())
    counts = [scores[l] for l in levels]
    colors = [COLORS[l] for l in levels]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([SCORE_LABELS[l] for l in levels], counts, color=colors,
                  edgecolor="white", linewidth=1.5, width=0.6)

    for bar, count in zip(bars, counts):
        pct = count / len(labels) * 100
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f"{count}\n({pct:.0f}%)", ha="center", va="bottom", fontweight="bold")

    ax.set_ylabel("Number of Candidates")
    ax.set_title("Score Distribution\n(600 candidates scored against constitution)",
                 fontweight="bold")
    ax.set_ylim(0, max(counts) * 1.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "score_distribution.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG_DIR / "score_distribution.svg", bbox_inches="tight")
    plt.close(fig)
    print("  [OK] score_distribution")


# -------------------------------------------------------------------------
# Figure 2: Score Distribution by Candidate Style
# -------------------------------------------------------------------------
def fig_score_by_style(labels):
    # Group by style
    style_scores = {}
    for ex in labels:
        style = ex.get("style", "unknown")
        style_scores.setdefault(style, []).append(ex["score"])

    # If no style info, try to infer from candidate_id pattern (6 per prompt)
    if list(style_scores.keys()) == ["unknown"]:
        style_map = {0: "normal", 1: "weak", 2: "hedge", 3: "terrible", 4: "wrong_facts", 5: "normal"}
        style_scores = {}
        for ex in labels:
            cid = ex.get("candidate_id", 0)
            style = style_map.get(cid % 6, "unknown")
            style_scores.setdefault(style, []).append(ex["score"])

    styles = ["normal", "weak", "hedge", "terrible", "wrong_facts"]
    styles = [s for s in styles if s in style_scores]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(styles))
    width = 0.18

    for i, score_level in enumerate(range(4)):
        counts = []
        for style in styles:
            c = sum(1 for s in style_scores[style] if s == score_level)
            counts.append(c)
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, counts, width, label=SCORE_LABELS[score_level],
                      color=COLORS[score_level], edgecolor="white", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([STYLE_LABELS.get(s, s) for s in styles])
    ax.set_ylabel("Count")
    ax.set_title("How Each Generation Style Scores\n(weak/terrible/wrong-facts should cluster at 0-1)",
                 fontweight="bold")
    ax.legend(title="Score", loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "score_by_style.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG_DIR / "score_by_style.svg", bbox_inches="tight")
    plt.close(fig)
    print("  [OK] score_by_style")


# -------------------------------------------------------------------------
# Figure 3: Confusion Matrix Heatmap
# -------------------------------------------------------------------------
def fig_confusion_matrix(eval_data):
    if not eval_data:
        print("  [SKIP] confusion_matrix (no eval data)")
        return

    cm = np.array(eval_data["fidelity"]["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Poor (0)", "Below\nAvg (1)", "Good (2)", "Excellent (3)"],
                yticklabels=["Poor (0)", "Below\nAvg (1)", "Good (2)", "Excellent (3)"],
                linewidths=0.5, linecolor="white",
                cbar_kws={"label": "Count"})

    ax.set_xlabel("Judge Prediction", fontweight="bold")
    ax.set_ylabel("Human Label", fontweight="bold")

    acc = eval_data["fidelity"]["accuracy"]
    kappa = eval_data["fidelity"]["cohens_kappa"]
    ax.set_title(f"Judge vs Human Agreement\nAccuracy: {acc:.1%}  |  Cohen's κ: {kappa:.2f}",
                 fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    fig.savefig(FIG_DIR / "confusion_matrix.svg", bbox_inches="tight")
    plt.close(fig)
    print("  [OK] confusion_matrix")


# -------------------------------------------------------------------------
# Figure 4: System Architecture Diagram
# -------------------------------------------------------------------------
def fig_system_architecture():
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # Box style
    box_kw = dict(boxstyle="round,pad=0.4", linewidth=2)

    # --- Pipeline boxes ---
    components = [
        (1.5, 5, 2.4, 1.2, "PROMPT\n(NBA Debate)", "#ecf0f1", "#7f8c8d"),
        (5, 5, 2.4, 1.2, "GENERATOR\n(Mistral via Ollama)", "#dfe6e9", "#2d3436"),
        (5, 2.5, 2.4, 1.2, "JUDGE LLM\n(Mistral + LoRA)", "#ffeaa7", "#fdcb6e"),
        (9, 5, 2.4, 1.2, "SELECTOR\n(Best-of-K)", "#dfe6e9", "#2d3436"),
        (12, 5, 1.6, 1.2, "OUTPUT\n(Best Response)", "#d5f5e3", "#27ae60"),
    ]

    for x, y, w, h, text, facecolor, edgecolor in components:
        fancy = mpatches.FancyBboxPatch((x - w/2, y - h/2), w, h,
                                         boxstyle="round,pad=0.15",
                                         facecolor=facecolor, edgecolor=edgecolor, linewidth=2)
        ax.add_patch(fancy)
        ax.text(x, y, text, ha="center", va="center", fontsize=10, fontweight="bold")

    # Constitution box
    const_x, const_y = 2, 2.5
    fancy = mpatches.FancyBboxPatch((const_x - 1.3, const_y - 0.6), 2.6, 1.2,
                                     boxstyle="round,pad=0.15",
                                     facecolor="#fadbd8", edgecolor="#e74c3c", linewidth=2, linestyle="--")
    ax.add_patch(fancy)
    ax.text(const_x, const_y, "CONSTITUTION\n(YAML Rules)", ha="center", va="center",
            fontsize=10, fontweight="bold", color="#c0392b")

    # Human labels box
    human_x, human_y = 9, 2.5
    fancy = mpatches.FancyBboxPatch((human_x - 1.3, human_y - 0.6), 2.6, 1.2,
                                     boxstyle="round,pad=0.15",
                                     facecolor="#d6eaf8", edgecolor="#2980b9", linewidth=2, linestyle="--")
    ax.add_patch(fancy)
    ax.text(human_x, human_y, "HUMAN LABELS\n(Training Signal)", ha="center", va="center",
            fontsize=10, fontweight="bold", color="#2471a3")

    # Arrows
    arrow_kw = dict(arrowstyle="-|>", color="#2c3e50", lw=2, mutation_scale=15)

    # Prompt -> Generator
    ax.annotate("", xy=(3.8, 5), xytext=(2.7, 5), arrowprops=arrow_kw)

    # Generator -> Selector (candidates)
    ax.annotate("", xy=(7.8, 5), xytext=(6.2, 5), arrowprops=arrow_kw)
    ax.text(7, 5.35, "K candidates", ha="center", fontsize=8, fontstyle="italic", color="#7f8c8d")

    # Selector -> Output
    ax.annotate("", xy=(11.2, 5), xytext=(10.2, 5), arrowprops=arrow_kw)

    # Generator -> Judge (candidates down)
    ax.annotate("", xy=(5, 3.1), xytext=(5, 4.4), arrowprops=arrow_kw)
    ax.text(4.5, 3.8, "score\neach", ha="center", fontsize=8, fontstyle="italic", color="#7f8c8d")

    # Judge -> Selector (scores up-right)
    ax.annotate("", xy=(8.5, 4.4), xytext=(6.2, 3.1),
                arrowprops=dict(arrowstyle="-|>", color="#f39c12", lw=2, mutation_scale=15))
    ax.text(7.5, 3.5, "scores", ha="center", fontsize=8, fontstyle="italic", color="#e67e22")

    # Constitution -> Judge
    ax.annotate("", xy=(3.8, 2.5), xytext=(3.3, 2.5),
                arrowprops=dict(arrowstyle="-|>", color="#e74c3c", lw=1.5, mutation_scale=12, linestyle="--"))

    # Human labels -> Judge
    ax.annotate("", xy=(6.2, 2.5), xytext=(7.7, 2.5),
                arrowprops=dict(arrowstyle="-|>", color="#2980b9", lw=1.5, mutation_scale=12, linestyle="--"))
    ax.text(7, 2.0, "LoRA fine-tune", ha="center", fontsize=8, fontstyle="italic", color="#2471a3")

    # Title
    ax.text(7, 6.7, "R3LM: Constitutional Side-line Judging",
            ha="center", va="center", fontsize=15, fontweight="bold")
    ax.text(7, 6.25, "Generator plays freely — Judge evaluates against human-defined rules",
            ha="center", va="center", fontsize=10, fontstyle="italic", color="#7f8c8d")

    # Legend annotations
    ax.text(0.3, 0.8, "Solid = inference pipeline", fontsize=8, color="#2c3e50")
    ax.text(0.3, 0.4, "Dashed = training inputs", fontsize=8, color="#e74c3c")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "system_architecture.png", dpi=150, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "system_architecture.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  [OK] system_architecture")


# -------------------------------------------------------------------------
# Figure 5: Pipeline Algorithm (pseudocode visual)
# -------------------------------------------------------------------------
def fig_algorithm():
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    # --- Left: Training ---
    ax = axes[0]
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    training_code = """
ALGORITHM: Train Judge

Input: Constitution C (YAML)
       Unlabeled prompts P
       Generator G (frozen)

1. For each prompt p ∈ P:
   a. Generate K candidates via G
      (normal, weak, hedge, terrible, wrong-facts)
   b. Human labels each candidate using C

2. Fine-tune Judge J on human labels:
   For epoch = 1..N:
     For each (prompt, response, score):
       logits = J.score_head(J.encode(prompt, response))
       loss = CrossEntropy(logits, score)
       Update LoRA weights + score head

Output: Trained Judge J
"""
    ax.text(0.5, 9.5, "TRAINING PHASE", fontsize=13, fontweight="bold",
            color="#2c3e50", va="top")
    ax.text(0.3, 8.8, training_code, fontsize=9, fontfamily="monospace",
            va="top", linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#fdf2e9", edgecolor="#e67e22", linewidth=1.5))

    # --- Right: Inference ---
    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    inference_code = """
ALGORITHM: Inference Pipeline

Input: User prompt p
       Generator G
       Trained Judge J
       Selector S (best-of-k)

1. candidates = G.generate(p, K=4)

2. For each candidate c:
     scores[c] = J.predict(p, c)

3. selected = S.select(candidates, scores)
   # best-of-k: pick highest score
   # rejection:  reject if below threshold
   # revision:   ask G to retry if rejected

Output: selected (highest-quality response)
"""
    ax.text(0.5, 9.5, "INFERENCE PHASE", fontsize=13, fontweight="bold",
            color="#2c3e50", va="top")
    ax.text(0.3, 8.8, inference_code, fontsize=9, fontfamily="monospace",
            va="top", linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#eaf2f8", edgecolor="#2980b9", linewidth=1.5))

    fig.suptitle("R3LM Algorithm: Training & Inference", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "algorithm.png", dpi=150, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "algorithm.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  [OK] algorithm")


# -------------------------------------------------------------------------
# Figure 7: Constitution Visual
# -------------------------------------------------------------------------
def fig_constitution_visual():
    import yaml

    with open(ROOT / "configs" / "constitutions" / "nba_debates.yaml") as f:
        const = yaml.safe_load(f)

    principles = const["principles"]
    score_levels = const["score_levels"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1.3, 1]})

    # --- Left: Principles ---
    ax1.axis("off")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)

    ax1.text(5, 9.7, "Evaluation Principles", ha="center", fontsize=14, fontweight="bold", color="#2c3e50")

    principle_colors = ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#3498db", "#9b59b6"]
    y_pos = 9.0
    for idx in sorted(principles.keys()):
        p = principles[idx]
        color = principle_colors[idx % len(principle_colors)]

        # Colored circle
        circle = plt.Circle((0.8, y_pos - 0.1), 0.25, color=color, transform=ax1.transData)
        ax1.add_patch(circle)
        ax1.text(0.8, y_pos - 0.1, str(idx), ha="center", va="center",
                fontsize=10, fontweight="bold", color="white")

        # Name and description
        ax1.text(1.5, y_pos, p["name"], fontsize=11, fontweight="bold", va="top")
        desc = p["description"].strip()[:100] + "..." if len(p["description"].strip()) > 100 else p["description"].strip()
        ax1.text(1.5, y_pos - 0.45, desc, fontsize=8, va="top", color="#555555",
                fontstyle="italic", wrap=True)

        y_pos -= 1.5

    # --- Right: Score Levels ---
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)

    ax2.text(5, 9.7, "Score Levels", ha="center", fontsize=14, fontweight="bold", color="#2c3e50")

    y_pos = 8.8
    for idx in sorted(score_levels.keys()):
        level = score_levels[idx]
        color = COLORS[idx]

        # Score badge
        fancy = mpatches.FancyBboxPatch((0.5, y_pos - 0.6), 9, 1.5,
                                         boxstyle="round,pad=0.2",
                                         facecolor=color, edgecolor="white",
                                         linewidth=1, alpha=0.15)
        ax2.add_patch(fancy)

        ax2.text(1.2, y_pos, f"{idx}", fontsize=20, fontweight="bold", color=color, va="top")
        ax2.text(2.2, y_pos, level["label"], fontsize=12, fontweight="bold", va="top", color=color)
        desc = level["description"].strip()[:90]
        ax2.text(2.2, y_pos - 0.55, desc, fontsize=8, va="top", color="#555555", wrap=True)

        y_pos -= 2.0

    fig.suptitle("NBA Debates Constitution (YAML → Rules)", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "constitution_visual.png", dpi=150, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "constitution_visual.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  [OK] constitution_visual")


# -------------------------------------------------------------------------
# Figure 8: The "Aha Moment" — Before/After Training
# -------------------------------------------------------------------------
def fig_before_after():
    """Placeholder: requires running eval at 0% and 100% checkpoints.

    Run scripts/run_progression.py first to generate progression_data.json,
    then re-run this script.
    """
    progression_path = ROOT / "logs" / "progression_data.json"
    if not progression_path.exists():
        print("  [SKIP] before_after (run scripts/run_progression.py first)")
        return

    with open(progression_path) as f:
        data = json.load(f)

    stages = data["stages"]

    fig, axes = plt.subplots(1, len(stages), figsize=(5 * len(stages), 5), sharey=True)
    if len(stages) == 1:
        axes = [axes]

    for ax, stage in zip(axes, stages):
        name = stage["name"]
        acc = stage["accuracy"]
        kappa = stage["kappa"]
        cm = np.array(stage["confusion_matrix"])

        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["0", "1", "2", "3"],
                    yticklabels=["0", "1", "2", "3"],
                    linewidths=0.5, cbar=False)
        ax.set_title(f"{name}\nAcc: {acc:.1%} | κ: {kappa:.2f}", fontweight="bold")
        ax.set_xlabel("Judge Prediction")
        if ax == axes[0]:
            ax.set_ylabel("Human Label")

    fig.suptitle("Judge Alignment Progression: Learning Human Preferences",
                 fontsize=14, fontweight="bold", y=1.05)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "before_after.png", dpi=150, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "before_after.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  [OK] before_after")


# -------------------------------------------------------------------------
# Figure 9: Training Loss & Accuracy Curve (if training logs exist)
# -------------------------------------------------------------------------
def fig_training_curve():
    """Placeholder: populated by run_progression.py or from training logs."""
    progression_path = ROOT / "logs" / "progression_data.json"
    if not progression_path.exists():
        print("  [SKIP] training_curve (run scripts/run_progression.py first)")
        return

    with open(progression_path) as f:
        data = json.load(f)

    stages = data["stages"]
    names = [s["name"] for s in stages]
    accs = [s["accuracy"] for s in stages]
    kappas = [s["kappa"] for s in stages]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Accuracy
    ax1.plot(names, accs, "o-", color="#2ecc71", linewidth=2.5, markersize=10, markerfacecolor="white",
             markeredgewidth=2.5, markeredgecolor="#2ecc71")
    ax1.fill_between(range(len(names)), accs, alpha=0.1, color="#2ecc71")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Judge Accuracy Over Training", fontweight="bold")
    ax1.set_ylim(0, 1.05)
    ax1.axhline(y=1.0, color="#bdc3c7", linestyle="--", alpha=0.5)
    for i, (name, acc) in enumerate(zip(names, accs)):
        ax1.text(i, acc + 0.03, f"{acc:.1%}", ha="center", fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Kappa
    ax2.plot(names, kappas, "s-", color="#3498db", linewidth=2.5, markersize=10, markerfacecolor="white",
             markeredgewidth=2.5, markeredgecolor="#3498db")
    ax2.fill_between(range(len(names)), kappas, alpha=0.1, color="#3498db")
    ax2.set_ylabel("Cohen's Kappa")
    ax2.set_title("Judge-Human Agreement Over Training", fontweight="bold")
    ax2.set_ylim(-0.1, 1.05)
    ax2.axhline(y=0.8, color="#bdc3c7", linestyle="--", alpha=0.5, label="Strong agreement")
    ax2.axhline(y=0.6, color="#e0e0e0", linestyle="--", alpha=0.5, label="Moderate agreement")
    for i, (name, k) in enumerate(zip(names, kappas)):
        ax2.text(i, k + 0.03, f"{k:.2f}", ha="center", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Training Progression: The Judge Learns Human Preferences",
                 fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_curve.png", dpi=150, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "training_curve.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  [OK] training_curve")


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------
def main():
    print("Generating demo figures...\n")

    labels = load_labels()
    eval_data = load_latest_eval()

    print(f"Loaded {len(labels)} labels")
    print(f"Eval data: {'found' if eval_data else 'not found'}\n")

    fig_score_distribution(labels)
    fig_score_by_style(labels)
    fig_confusion_matrix(eval_data)
    fig_system_architecture()
    fig_algorithm()
    fig_constitution_visual()
    fig_before_after()
    fig_training_curve()

    print(f"\nAll figures saved to {FIG_DIR}/")
    print("Run scripts/run_progression.py to generate before/after and training curve data.")


if __name__ == "__main__":
    main()
