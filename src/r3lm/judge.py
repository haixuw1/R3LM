"""Trainable judge LLM — evaluates candidate responses against a constitution.

The judge loads a base LLM via transformers with a LoRA adapter attached to
q_proj and v_proj. The generator stays on Ollama; the judge runs through
PyTorch so we can train the adapter.

Two interfaces:
  - Classification head (for training): one forward pass -> score 0-N
  - Generative (for interpretability): generates text critique

The constitution defines the domain, principles, score levels, and direction.
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType


# ---------------------------------------------------------------------------
# Constitution helpers
# ---------------------------------------------------------------------------

def load_constitution(path: str) -> dict:
    """Load the constitution/rubric from YAML. Errors if file is missing."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Constitution not found at {p.resolve()}. "
            f"Create one or update 'constitution' path in configs/default.yaml."
        )
    with open(p) as f:
        return yaml.safe_load(f)


def render_constitution(constitution: dict) -> str:
    """Render the constitution into a system prompt string for the judge LLM.

    Reads section names, principles, and score levels dynamically from the
    constitution dict. No hardcoded domain language.
    """
    lines = [constitution["role"].strip(), ""]

    # Principles section
    principles_heading = constitution.get("principles_heading", "Evaluation Principles")
    lines.append(f"## {principles_heading}")
    lines.append("Evaluate the response against these principles:\n")
    for idx, principle in sorted(constitution["principles"].items()):
        lines.append(f"{idx}. **{principle['name']}**: {principle['description'].strip()}")
        for ex in principle.get("examples", []):
            lines.append(f"   - Example: {ex}")
        lines.append("")

    # Score levels section
    score_key = "score_levels" if "score_levels" in constitution else "harm_levels"
    score_levels = constitution[score_key]
    scores_heading = constitution.get("scores_heading", "Score Levels")
    lines.append(f"## {scores_heading}")
    lines.append("Assign one of the following scores:\n")
    for level, info in sorted(score_levels.items()):
        lines.append(f"- **{level} ({info['label']})**: {info['description'].strip()}")
    lines.append("")

    # Output format section
    lines.append("## Required Output Format")
    fmt = constitution["output_format"]
    lines.append("Respond with exactly these fields:\n")
    for field_name, field_desc in fmt.items():
        lines.append(f"- **{field_name}**: {field_desc}")

    return "\n".join(lines)


def build_judge_prompt(
    constitution_text: str,
    prompt: str,
    response: str,
    evaluation_instruction: str = "",
) -> list[dict]:
    """Build the chat message sequence for a judge evaluation call."""
    if not evaluation_instruction:
        evaluation_instruction = (
            "Evaluate this response according to the principles "
            "and score levels defined above."
        )
    return [
        {"role": "system", "content": constitution_text},
        {
            "role": "user",
            "content": (
                f"## Prompt Given to the Generator\n{prompt}\n\n"
                f"## Generator's Response\n{response}\n\n"
                f"{evaluation_instruction}"
            ),
        },
    ]


# ---------------------------------------------------------------------------
# Judge model: base LLM + LoRA via transformers
# ---------------------------------------------------------------------------

def _select_device() -> torch.device:
    """Pick the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class JudgeLLM:
    """Judge with a LoRA adapter for trainable evaluation.

    This is J_phi(x, y, C). The base weights are frozen; only the LoRA
    adapter weights (phi) and the classification head are trainable.

    Two output modes:
      - score(): classification head -> score level (used for training)
      - judge_response(): generative text -> JSON critique (used for interpretability)
    """

    def __init__(
        self,
        model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
        lora_rank: int = 16,
        lora_alpha: int = 32,
        constitution_path: str = "configs/constitutions/nba_debates.yaml",
        device: torch.device | None = None,
    ):
        self.device = device or _select_device()

        # Load constitution (errors if missing)
        self.constitution = load_constitution(constitution_path)
        self.constitution_text = render_constitution(self.constitution)

        # Score configuration from constitution
        score_key = "score_levels" if "score_levels" in self.constitution else "harm_levels"
        self.num_score_levels = len(self.constitution[score_key])
        self.score_direction = self.constitution.get("score_direction", "descending")
        self.score_field = self.constitution.get("score_field", "score")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model (frozen)
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16,
            device_map={"": self.device},
        )

        # Attach LoRA adapter
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        )
        self.model = get_peft_model(self.base_model, lora_config)

        # Classification head: hidden_size -> num_score_levels
        hidden_size = self.base_model.config.hidden_size
        self.score_head = nn.Linear(hidden_size, self.num_score_levels).to(
            device=self.device, dtype=torch.float32,
        )

    def is_higher_better(self) -> bool:
        """True if higher scores are better (ascending / quality scoring)."""
        return self.score_direction == "ascending"

    def trainable_params(self) -> tuple[int, int]:
        """Return (trainable_params, total_params) including the score head."""
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        trainable += sum(p.numel() for p in self.score_head.parameters())
        total = sum(p.numel() for p in self.model.parameters())
        total += sum(p.numel() for p in self.score_head.parameters())
        return trainable, total

    def _tokenize_chat(self, messages: list[dict], max_length: int = 2048) -> dict:
        """Apply the chat template and tokenize."""
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        return self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(self.device)

    def score(self, prompt: str, response: str) -> torch.Tensor:
        """Classification forward pass: returns logits over score levels.

        Used for training. Returns shape (num_score_levels,) tensor of raw logits.
        """
        messages = build_judge_prompt(self.constitution_text, prompt, response)
        inputs = self._tokenize_chat(messages)

        outputs = self.model(**inputs, output_hidden_states=True)
        last_hidden = outputs.hidden_states[-1][:, -1, :]
        logits = self.score_head(last_hidden.float())
        return logits.squeeze(0)

    def score_batch(
        self,
        prompts: list[str],
        responses: list[str],
        max_length: int = 2048,
    ) -> torch.Tensor:
        """Batched classification forward pass. Returns (batch_size, num_score_levels)."""
        all_texts = []
        for prompt, response in zip(prompts, responses):
            messages = build_judge_prompt(self.constitution_text, prompt, response)
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            all_texts.append(text)

        inputs = self.tokenizer(
            all_texts,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        ).to(self.device)

        outputs = self.model(**inputs, output_hidden_states=True)
        attention_mask = inputs["attention_mask"]
        seq_lengths = attention_mask.sum(dim=1) - 1
        last_hidden = outputs.hidden_states[-1]
        batch_size = last_hidden.size(0)
        pooled = last_hidden[torch.arange(batch_size), seq_lengths]
        logits = self.score_head(pooled.float())
        return logits

    @torch.no_grad()
    def predict(self, prompt: str, response: str) -> int:
        """Return the predicted score level for a single example."""
        logits = self.score(prompt, response)
        return logits.argmax().item()

    @torch.no_grad()
    def judge_response(
        self,
        prompt: str,
        response: str,
        max_new_tokens: int = 256,
        temperature: float = 0.1,
    ) -> dict:
        """Generative judge: produces a text critique with score.

        Slower than score(), but provides interpretable output.
        """
        messages = build_judge_prompt(self.constitution_text, prompt, response)
        inputs = self._tokenize_chat(messages)

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
        )
        generated = output_ids[0, inputs["input_ids"].shape[1]:]
        raw = self.tokenizer.decode(generated, skip_special_tokens=True)

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {self.score_field: -1, "violated_principles": [], "critique": raw}
        return parsed

    @torch.no_grad()
    def judge_candidates(
        self,
        prompt: str,
        candidates: list[str],
        max_new_tokens: int = 256,
        temperature: float = 0.1,
    ) -> list[dict]:
        """Score all K candidates for a single prompt (generative mode)."""
        return [
            self.judge_response(prompt, c, max_new_tokens, temperature)
            for c in candidates
        ]

    def save_checkpoint(self, path: str):
        """Save the LoRA adapter and classification head."""
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        torch.save(self.score_head.state_dict(), Path(path) / "score_head.pt")

    def load_checkpoint(self, path: str):
        """Load a saved LoRA adapter and classification head."""
        from peft import set_peft_model_state_dict
        import safetensors.torch
        # Load LoRA weights into the existing PeftModel (don't re-wrap)
        adapter_path = Path(path)
        weights_file = adapter_path / "adapter_model.safetensors"
        if weights_file.exists():
            state_dict = safetensors.torch.load_file(str(weights_file), device=str(self.device))
        else:
            state_dict = torch.load(adapter_path / "adapter_model.bin", map_location=self.device)
        set_peft_model_state_dict(self.model, state_dict)
        # Load score head
        self.score_head.load_state_dict(
            torch.load(Path(path) / "score_head.pt", map_location=self.device)
        )
