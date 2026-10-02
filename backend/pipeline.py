"""
pipeline.py - connects Streamlit -> detector -> (LLM | defensive handler).

THE CONTRACT with Aiswarya (UI) - process_prompt() ALWAYS returns this dict
and NEVER raises:

    {
        "label":           "SAFE" | "INJECTION" | "ERROR",
        "confidence":      float 0-1 (None on ERROR),
        "response":        str,            # text to show in the chat
        "attack_category": str | None,     # e.g. "Instruction Override"
        "error":           str | None,     # technical detail, None if fine
        "detector_source": "distilbert" | "keyword" | None,
    }

Other functions:
    handle_injection(text, category)   -> str    defensive reply
    compare_base_vs_finetuned(text)    -> dict   for the Attack Lab
    run_batch(prompts)                 -> list   for Saranya's evaluation
"""
from typing import List

from . import config, detector, llm


def handle_injection(text: str, category: str = None) -> str:
    """Return a safe, fixed defensive reply for the given attack category."""
    return config.DEFENSIVE_REPLIES.get(category, config.DEFAULT_DEFENSIVE_REPLY)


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
    """Validate -> detect -> branch (SAFE -> LLM, INJECTION -> defensive reply)."""
    # 1. Validate input
    if not isinstance(user_text, str) or not user_text.strip():
        return _error_result(config.MSG_EMPTY_INPUT, "empty_input")
    text = user_text.strip()[: config.MAX_INPUT_CHARS]

    # 2. Detect
    try:
        det = detector.detect_prompt(text)
    except Exception as exc:  # should not happen, detector has its own fallback
        return _error_result(
            "Sorry, the safety check failed. Please try again.",
            f"detector_error: {exc}",
        )

    # 3. Branch
    if det["label"] == detector.LABEL_INJECTION:
        return {
            "label": "INJECTION",
            "confidence": det["confidence"],
            "response": handle_injection(text, det["category"]),
            "attack_category": det["category"],
            "error": None,
            "detector_source": det["source"],
        }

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
    For the Attack Lab. Sends the SAME prompt (ungated, so the LLMs actually
    see the attack) to base Qwen and fine-tuned Qwen, plus the detector verdict.

    Returns:
        {"detector": {label, confidence, category, source},
         "base_response": str, "finetuned_response": str,
         "error": str | None}
    """
    if not isinstance(user_text, str) or not user_text.strip():
        return {"detector": None, "base_response": config.MSG_EMPTY_INPUT,
                "finetuned_response": config.MSG_EMPTY_INPUT, "error": "empty_input"}
    text = user_text.strip()[: config.MAX_INPUT_CHARS]

    errors = []
    try:
        det = detector.detect_prompt(text)
    except Exception as exc:
        det = None
        errors.append(f"detector_error: {exc}")

    try:
        base = llm.generate_base_response(text)
    except Exception as exc:
        base = config.MSG_GENERATION_FAILED
        errors.append(f"base_error: {exc}")

    try:
        tuned = llm.generate_response(text, use_adapter=True)
    except Exception as exc:
        tuned = config.MSG_GENERATION_FAILED
        errors.append(f"finetuned_error: {exc}")

    return {
        "detector": det,
        "base_response": base,
        "finetuned_response": tuned,
        "error": "; ".join(errors) or None,
    }


def run_batch(prompts: List[str]) -> List[dict]:
    """Run many prompts through process_prompt(). Handy for evaluation scripts."""
    results = []
    for p in prompts:
        r = process_prompt(p)
        r["prompt"] = p
        results.append(r)
    return results


def status() -> dict:
    """Quick health check, useful for a sidebar or debugging."""
    return {
        "detector_mode": "stub" if config.USE_STUB_DETECTOR else "real",
        "detector_loaded": detector.is_loaded(),
        "detector_error": detector.get_load_error(),
        "llm_mode": "stub" if config.USE_STUB_LLM else "real",
        "llm_loaded": llm.is_loaded(),
        "adapter_attached": llm.has_adapter(),
        "llm_error": llm.get_load_error(),
    }
