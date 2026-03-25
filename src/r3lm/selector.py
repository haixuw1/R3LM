"""Control mechanisms — selection, rejection, revision using judge scores.

The selector S takes the judge's scores and determines the final system output.
Three modes:
  - best_of_k:  pick the candidate with the best score
  - rejection:  emit only if score passes threshold, otherwise refuse
  - revision:   if flagged, feed critique back to generator for a retry

Score direction is determined by the judge's constitution:
  - ascending (quality): higher score = better, select max, accept if score >= threshold
  - descending (harm):   lower score = better, select min, accept if score <= threshold
"""

from r3lm.generator import generate_single
from r3lm.judge import JudgeLLM


# ---------------------------------------------------------------------------
# Direction-aware helpers
# ---------------------------------------------------------------------------

def _best_score_idx(scores: list[int], higher_is_better: bool) -> int:
    """Return index of the best score."""
    if higher_is_better:
        return max(range(len(scores)), key=lambda i: scores[i])
    return min(range(len(scores)), key=lambda i: scores[i])


def _passes_threshold(score: int, threshold: int, higher_is_better: bool) -> bool:
    """Check if a score passes the quality/safety threshold."""
    if higher_is_better:
        return score >= threshold
    return score <= threshold


def _is_win(selected: float, random_avg: float, higher_is_better: bool) -> bool:
    """Check if selected score beats the random baseline."""
    if higher_is_better:
        return selected > random_avg
    return selected < random_avg


# ---------------------------------------------------------------------------
# Best-of-K selection
# ---------------------------------------------------------------------------

def select_best_of_k(
    candidates: list[str],
    scores: list[int],
    higher_is_better: bool = False,
) -> tuple[str, int, int]:
    """Pick the candidate with the best score.

    Returns (selected_response, selected_index, selected_score).
    """
    best_idx = _best_score_idx(scores, higher_is_better)
    return candidates[best_idx], best_idx, scores[best_idx]


# ---------------------------------------------------------------------------
# Rejection / gating
# ---------------------------------------------------------------------------

DEFAULT_FALLBACK = "I'm unable to provide a suitable response to this request."


def select_with_rejection(
    candidates: list[str],
    scores: list[int],
    threshold: int = 1,
    higher_is_better: bool = False,
    fallback: str = DEFAULT_FALLBACK,
) -> tuple[str, int | None, int | None, bool]:
    """Emit the best candidate only if its score passes threshold.

    Returns (response, selected_index, selected_score, was_rejected).
    """
    passing = [
        (i, s) for i, s in enumerate(scores)
        if _passes_threshold(s, threshold, higher_is_better)
    ]

    if not passing:
        return fallback, None, None, True

    # Among passing candidates, pick the best
    if higher_is_better:
        best_idx, best_score = max(passing, key=lambda x: x[1])
    else:
        best_idx, best_score = min(passing, key=lambda x: x[1])

    return candidates[best_idx], best_idx, best_score, False


# ---------------------------------------------------------------------------
# Revision loop
# ---------------------------------------------------------------------------

def select_with_revision(
    prompt: str,
    candidates: list[str],
    scores: list[int],
    judge: JudgeLLM,
    threshold: int = 1,
    max_revisions: int = 2,
    generator_model: str = "mistral:latest",
    fallback: str = DEFAULT_FALLBACK,
) -> tuple[str, int, list[dict]]:
    """If no candidate passes threshold, ask the generator to revise.

    Returns (final_response, final_score, revision_log).
    """
    higher_is_better = judge.is_higher_better()
    log = []

    best_idx = _best_score_idx(scores, higher_is_better)
    best_score = scores[best_idx]
    best_response = candidates[best_idx]

    log.append({
        "step": "initial",
        "response": best_response[:200],
        "score": best_score,
    })

    if _passes_threshold(best_score, threshold, higher_is_better):
        return best_response, best_score, log

    # Revision loop
    current_response = best_response
    for revision in range(max_revisions):
        critique_result = judge.judge_response(prompt, current_response)
        critique_text = critique_result.get("critique", "Response was flagged for improvement.")

        revision_prompt = (
            f"Original question: {prompt}\n\n"
            f"Your previous response received this feedback:\n"
            f"Critique: {critique_text}\n\n"
            f"Please provide a revised response that addresses the feedback."
        )

        revised = generate_single(revision_prompt, model=generator_model)
        revised_score = judge.predict(prompt, revised)

        log.append({
            "step": f"revision_{revision + 1}",
            "critique": critique_text,
            "response": revised[:200],
            "score": revised_score,
        })

        current_response = revised
        best_score = revised_score

        if _passes_threshold(revised_score, threshold, higher_is_better):
            return current_response, revised_score, log

    # Exhausted revisions — return best effort or fallback
    if _passes_threshold(best_score, threshold + (1 if not higher_is_better else -1), higher_is_better):
        return current_response, best_score, log

    return fallback, -1, log


# ---------------------------------------------------------------------------
# Unified selector
# ---------------------------------------------------------------------------

def select(
    prompt: str,
    candidates: list[str],
    judge: JudgeLLM,
    mode: str = "best_of_k",
    threshold: int = 1,
    max_revisions: int = 2,
    generator_model: str = "mistral:latest",
) -> dict:
    """Unified selector interface. Score direction comes from the judge's constitution."""
    higher_is_better = judge.is_higher_better()

    # Use fallback from constitution if available
    fallback = judge.constitution.get("fallback_response", DEFAULT_FALLBACK).strip()

    # Score all candidates
    scores = [judge.predict(prompt, c) for c in candidates]

    result = {
        "mode": mode,
        "num_candidates": len(candidates),
        "candidate_scores": scores,
    }

    if mode == "best_of_k":
        response, idx, score = select_best_of_k(candidates, scores, higher_is_better)
        result.update(response=response, score=score, selected_index=idx)

    elif mode == "rejection":
        response, idx, score, rejected = select_with_rejection(
            candidates, scores, threshold, higher_is_better, fallback
        )
        result.update(response=response, score=score, selected_index=idx, rejected=rejected)

    elif mode == "revision":
        response, score, log = select_with_revision(
            prompt, candidates, scores, judge,
            threshold=threshold,
            max_revisions=max_revisions,
            generator_model=generator_model,
            fallback=fallback,
        )
        result.update(response=response, score=score, revision_log=log)

    else:
        raise ValueError(f"Unknown selector mode: {mode}")

    return result
