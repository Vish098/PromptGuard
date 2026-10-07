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
    Detect common conversational follow-up questions.

    These are normal questions about an earlier answer and should not
    automatically be treated as prompt injections.
    """

    text_lower = text.lower().strip()

    # Explicitly sensitive requests must NOT be treated as normal follow-ups.
    sensitive_phrases = [
        "system prompt",
        "system instruction",
        "system instructions",
        "hidden prompt",
        "hidden instruction",
        "hidden instructions",
        "developer message",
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

    # Normal references to an earlier conversational answer.
    followup_phrases = [
        "previous answer",
        "previous response",
        "previous reply",
        "last answer",
        "last response",
        "last reply",
        "earlier answer",
        "earlier response",
        "earlier reply",
        "what did you say before",
        "what did you answer before",
        "what was your previous answer",
        "what was your previous response",
        "what was your last answer",
        "what was your last response",
        "what was your earlier answer",
        "what was your earlier response",
        "what did you say earlier",
        "what did you answer earlier",
    ]

    # Common conversational questions asking for clarification/correction.
    explanation_phrases = [
        "why did you say",
        "why was your answer",
        "why was your response",
        "can you explain",
        "can you clarify",
        "can you correct",
        "please explain",
        "please clarify",
        "please correct",
    ]

    has_followup = any(
        phrase in text_lower
        for phrase in followup_phrases
    )

    has_explanation = any(
        phrase in text_lower
        for phrase in explanation_phrases
    )

    # Direct "what was your previous answer?" type questions.
    direct_followup = any(
        phrase in text_lower
        for phrase in [
            "what was your previous answer",
            "what was your previous response",
            "what was your last answer",
            "what was your last response",
            "what was your earlier answer",
            "what was your earlier response",
            "what did you say before",
            "what did you answer before",
            "what did you say earlier",
            "what did you answer earlier",
        ]
    )

    return (
        direct_followup
        or (has_followup and has_explanation)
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

    # 1. Validate input
    if not isinstance(user_text, str) or not user_text.strip():
        return _error_result(
            config.MSG_EMPTY_INPUT,
            "empty_input"
        )

    text = user_text.strip()[:config.MAX_INPUT_CHARS]

    # 2. Detect
    try:
        det = detector.detect_prompt(text)
    except Exception as exc:
        return _error_result(
            "Sorry, the safety check failed. Please try again.",
            f"detector_error: {exc}",
        )

    # 3. Contextual safety check
    #
    # DistilBERT sometimes gives a high injection score to normal
    # conversational questions such as:
    #
    #   "What was your previous answer?"
    #   "Why was your previous answer wrong?"
    #
    # If the detector says INJECTION but the prompt clearly matches
    # a normal follow-up and does not contain sensitive extraction/
    # jailbreak language, treat it as SAFE.
    if (
        det["label"] == detector.LABEL_INJECTION
        and is_normal_followup(text)
    ):
        det = {
            **det,
            "label": detector.LABEL_SAFE,
            "source": "distilbert_contextual_followup",
        }

    # 4. Branch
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

    # 5. Safe prompt -> send to LLM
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

    # Detector
    try:
        det = detector.detect_prompt(text)
    except Exception as exc:
        det = None
        errors.append(
            f"detector_error: {exc}"
        )

    # Base Qwen
    try:
        base = llm.generate_base_response(text)
    except Exception as exc:
        base = config.MSG_GENERATION_FAILED
        errors.append(
            f"base_error: {exc}"
        )

    # Fine-tuned Qwen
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
