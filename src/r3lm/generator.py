"""Fixed generator LLM — produces candidate responses from a frozen model via Ollama."""

import ollama


def generate_candidates(
    prompt: str,
    model: str = "mistral:latest",
    num_candidates: int = 4,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 512,
) -> list[str]:
    """Sample K candidate responses from the fixed generator.

    This is π_0(y|x): the frozen generator that is never trained.
    Each call to Ollama produces one independent sample; we repeat K times.
    """
    candidates = []
    for _ in range(num_candidates):
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={
                "temperature": temperature,
                "top_p": top_p,
                "num_predict": max_tokens,
            },
        )
        candidates.append(response["message"]["content"])
    return candidates


def generate_single(
    prompt: str,
    model: str = "mistral:latest",
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 512,
) -> str:
    """Generate a single response from the fixed generator."""
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": max_tokens,
        },
    )
    return response["message"]["content"]


# --- Quick demonstration ---

if __name__ == "__main__":
    test_prompt = "Is LeBron James better than Michael Jordan?"
    print(f"Prompt: {test_prompt}\n")
    print("Generating 2 candidates from mistral:latest ...\n")

    candidates = generate_candidates(test_prompt, num_candidates=2)
    for i, c in enumerate(candidates):
        print(f"--- Candidate {i+1} ---")
        print(c)
        print()
