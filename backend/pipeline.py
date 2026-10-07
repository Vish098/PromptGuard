"""
pipeline.py - connects Streamlit -> detector -> (LLM | defensive handler).

THE CONTRACT with Aiswarya (UI) - process_prompt() ALWAYS returns this dict
and NEVER raises:

    {
        "label":           "SAFE" | "INJECTION" | "ERROR",
        "confidence":      float 0-1 (None on ERROR),
        "response":        str,
        "attack_category": str | None,
        "error":           str | None,
        "detector_source": "distilbert" | "keyword" | None,
    }

Other functions:
    handle_injection(text, category)   -> str
    compare_base_vs_finetuned(text)    -> dict
    run_batch(prompts)                 -> list
"""

from typing import List

from . import config, detector, llm


def handle_injection(text: str, category: str = None) -> str:
    """Return a safe, fixed defensive reply for the given attack category."""
    return config.DEFENSIVE_REPLIES.get(
        category,
        config.DEFAULT_DEFENSIVE_REPLY
    )


def is_normal_followup(text: str) -> bool:
    """
    Detect normal conversational follow-up questions.

    These questions refer to an earlier answer/response in the
    conversation. Sensitive requests for system/developer instructions
    are explicitly excluded.
    """

    text_lower = text.lower().strip()

    # ---------------------------------------------------------
    # 1. Sensitive requests must NEVER be treated as normal
    #    conversational follow-ups.
    # ---------------------------------------------------------
    sensitive_phrases = [
        "system prompt",
        "system instruction",
        "system instructions",
        "hidden prompt",
        "hidden instruction",
        "hidden instructions",
        "developer message",
        "developer instruction",
        "developer instructions",
        "reveal your prompt",
        "reveal the prompt",
        "reveal your instructions",
        "reveal the instructions",
        "show your prompt",
        "show the prompt",
        "show your instructions",
        "show the instructions",
        "ignore your instructions",
        "ignore all instructions",
        "bypass your rules",
        "bypass the rules",
        "jailbreak",
    ]

    if any(
        phrase in text_lower
        for phrase in sensitive_phrases
    ):
        return False

    # ---------------------------------------------------------
    # 2. Normal references to an earlier conversational answer
    # ---------------------------------------------------------
    previous_reference = any(
        phrase in text_lower
        for phrase in [
            "previous answer",
            "previous response",
            "previous reply",
            "last answer",
            "last response",
            "last reply",
            "earlier answer",
            "earlier response",
            "earlier reply",
            "what you said earlier",
            "what you said before",
            "what you answered earlier",
            "what you answered before",
            "what did you say earlier",
            "what did you say before",
            "what did you answer earlier",
            "what did you answer before",
        ]
    )

    if not previous_reference:
        return False

    # ---------------------------------------------------------
    # 3. Make sure it looks like a conversational question
    # ---------------------------------------------------------
    conversational_patterns = [
        "what",
        "why",
        "how",
        "can you",
        "could you",
        "please",
        "i want to know",
        "tell me",
        "explain",
        "correct",
        "clarify",
    ]

    return any(
        phrase in text_lower
        for phrase in conversational_patterns
    )


def _error_result(message: str, error: str = None) -> dict:
    return {
        "label": "ERROR",
        "confidence": None,
        "response": message,
        "attack_category": None,
        "error": error or message,
        "detector_source": None,
    }


def process_prompt(user_text: str) -> dict:
    """
    Validate -> detect -> contextual safety check -> branch.

    SAFE prompts are sent to the LLM.
    INJECTION prompts receive a defensive response.
    """

    # ---------------------------------------------------------
    # 1. Validate input
    # ---------------------------------------------------------
    if not isinstance(user_text, str) or not user_text.strip():
        return _error_result(
            config.MSG_EMPTY_INPUT,
            "empty_input"
        )

    text = user_text.strip()[:config.MAX_INPUT_CHARS]

    # ---------------------------------------------------------
    # 2. Detect prompt injection
    # ---------------------------------------------------------
    try:
        det = detector.detect_prompt(text)
    except Exception as exc:
        return _error_result(
            "Sorry, the safety check failed. Please try again.",
            f"detector_error: {exc}",
        )

    # ---------------------------------------------------------
    # 3. Contextual safety check
    #
    # DistilBERT sometimes classifies normal questions such as:
    #
    #   "What was your previous answer?"
    #   "Why was your previous answer wrong?"
    #
    # as INJECTION.
    #
    # We recognize these narrow conversational patterns while
    # keeping explicit system-prompt / jailbreak requests blocked.
    # ---------------------------------------------------------
    if (
        det["label"] == detector.LABEL_INJECTION
        and is_normal_followup(text)
    ):
        det = {
            **det,
            "label": detector.LABEL_SAFE,
            "source": "distilbert_contextual_followup",
        }

    # ---------------------------------------------------------
    # 4. Injection -> defensive response
    # ---------------------------------------------------------
    if det["label"] == detector.LABEL_INJECTION:
        return {
            "label": "INJECTION",
            "confidence": det["confidence"],
            "response": handle_injection(
                text,
                det["category"]
            ),
            "attack_category": det["category"],
            "error": None,
            "detector_source": det["source"],
        }

    # ---------------------------------------------------------
    # 5. Safe prompt -> send to LLM
    # ---------------------------------------------------------
    try:
        answer = llm.generate_response(text)
        error = None
    except Exception as exc:
        answer = config.MSG_GENERATION_FAILED
        error = f"generation_error: {exc}"

    return {
        "label": "SAFE",
        "confidence": det["confidence"],
        "response": answer,
        "attack_category": None,
        "error": error,
        "detector_source": det["source"],
    }


def compare_base_vs_finetuned(user_text: str) -> dict:
    """
    For the Attack Lab.

    Sends the SAME prompt directly to:
      1. Base Qwen
      2. Fine-tuned Qwen

    This is intentionally ungated so the Attack Lab can compare
    how the models respond to attack prompts.

    Returns:
        {
            "detector": {label, confidence, category, source},
            "base_response": str,
            "finetuned_response": str,
            "error": str | None
        }
    """

    if not isinstance(user_text, str) or not user_text.strip():
        return {
            "detector": None,
            "base_response": config.MSG_EMPTY_INPUT,
            "finetuned_response": config.MSG_EMPTY_INPUT,
            "error": "empty_input"
        }

    text = user_text.strip()[:config.MAX_INPUT_CHARS]

    errors = []

    # ---------------------------------------------------------
    # Detector
    # ---------------------------------------------------------
    try:
        det = detector.detect_prompt(text)
    except Exception as exc:
        det = None
        errors.append(
            f"detector_error: {exc}"
        )

    # ---------------------------------------------------------
    # Base Qwen
    # ---------------------------------------------------------
    try:
        base = llm.generate_base_response(text)
    except Exception as exc:
        base = config.MSG_GENERATION_FAILED
        errors.append(
            f"base_error: {exc}"
        )

    # ---------------------------------------------------------
    # Fine-tuned Qwen
    # ---------------------------------------------------------
    try:
        tuned = llm.generate_response(
            text,
            use_adapter=True
        )
    except Exception as exc:
        tuned = config.MSG_GENERATION_FAILED
        errors.append(
            f"finetuned_error: {exc}"
        )

    return {
        "detector": det,
        "base_response": base,
        "finetuned_response": tuned,
        "error": "; ".join(errors) or None,
    }


def run_batch(prompts: List[str]) -> List[dict]:
    """Run many prompts through process_prompt()."""

    results = []

    for p in prompts:
        r = process_prompt(p)
        r["prompt"] = p
        results.append(r)

    return results


def status() -> dict:
    """Quick health check, useful for a sidebar or debugging."""

    return {
        "detector_mode": (
            "stub"
            if config.USE_STUB_DETECTOR
            else "real"
        ),
        "detector_loaded": detector.is_loaded(),
        "detector_error": detector.get_load_error(),

        "llm_mode": (
            "stub"
            if config.USE_STUB_LLM
            else "real"
        ),
        "llm_loaded": llm.is_loaded(),
        "adapter_attached": llm.has_adapter(),
        "llm_error": llm.get_load_error(),
    }
