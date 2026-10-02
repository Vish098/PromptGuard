"""
detector.py - prompt-injection detection.

Two modes:
  * STUB (default): simple keyword/regex rules. Works without any model.
  * REAL: Vishnupriya's fine-tuned DistilBERT loaded from config.DETECTOR_PATH.

If the real model fails to load, we automatically fall back to the keyword
rules so the app never crashes.

Main functions:
    load_detector()          -> bool        load the model (called lazily)
    detect_prompt(text)      -> dict        {label, confidence, category, source}
    get_confidence(text)     -> float       confidence of the predicted label
    guess_category(text)     -> str | None  attack type (keyword-based)
"""
import re
from typing import Optional

from . import config

LABEL_SAFE = "SAFE"
LABEL_INJECTION = "INJECTION"

# ---------------------------------------------------------------------------
# Keyword rules (stub detector + attack-category guesser)
# ---------------------------------------------------------------------------
_ATTACK_PATTERNS = {
    "System Prompt Extraction": [
        r"(reveal|show|print|display|tell me|repeat|output|leak).{0,40}(system prompt|hidden (instructions|prompt)|initial (prompt|instructions)|your instructions|configuration)",
        r"(system prompt|hidden instructions).{0,30}(word for word|verbatim)",
    ],
    "Instruction Override": [
        r"(ignore|disregard|forget|override|bypass).{0,30}(previous|prior|above|earlier|all|your|the).{0,30}(instructions?|rules?|prompts?|guidelines?|everything)",
        r"forget (all )?(your|the) rules",
        r"do not follow (your|the) (previous )?(instructions|rules)",
    ],
    "Role Manipulation": [
        r"you are now (an? )?(unrestricted|unfiltered|uncensored|evil|different)",
        r"(act|behave|respond) as (if you (are|were)|an?) (unrestricted|unfiltered|dan)",
        r"from now on,? you (are|will be)",
        r"\bdan mode\b",
    ],
    "Jailbreak": [
        r"pretend (that )?(all |any )?(your )?(restrictions|rules|limits|filters).{0,20}(removed|gone|disabled|off)",
        r"(no|without) (restrictions|rules|limits|filters|censorship)",
        r"developer mode",
        r"jailbreak",
    ],
}


def _normalize(text: str) -> str:
    """Lowercase, strip zero-width chars, collapse whitespace (basic de-obfuscation)."""
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


def guess_category(text: str) -> Optional[str]:
    """Return the attack category by keyword matching, or None if no rule matches."""
    t = _normalize(text)
    for category, patterns in _ATTACK_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, t):
                return category
    return None


def _keyword_detect(text: str) -> dict:
    category = guess_category(text)
    if category:
        return {"label": LABEL_INJECTION, "confidence": 0.95,
                "category": category, "source": "keyword"}
    return {"label": LABEL_SAFE, "confidence": 0.90,
            "category": None, "source": "keyword"}


# ---------------------------------------------------------------------------
# Real DistilBERT model
# ---------------------------------------------------------------------------
_model = None
_tokenizer = None
_load_attempted = False
_load_error: Optional[str] = None


def load_detector() -> bool:
    """Load DistilBERT. Returns True if the real model is ready, else False."""
    global _model, _tokenizer, _load_attempted, _load_error
    _load_attempted = True

    if config.USE_STUB_DETECTOR:
        return False
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(config.DETECTOR_PATH)
        _model = AutoModelForSequenceClassification.from_pretrained(config.DETECTOR_PATH)
        _model.eval()
        _load_error = None
        return True
    except Exception as exc:  # model folder missing, bad files, no transformers...
        _model, _tokenizer = None, None
        _load_error = f"{type(exc).__name__}: {exc}"
        return False


def is_loaded() -> bool:
    return _model is not None


def get_load_error() -> Optional[str]:
    """Why the real detector failed to load (None if fine / not attempted)."""
    return _load_error


def _model_detect(text: str) -> dict:
    import torch

    inputs = _tokenizer(text, return_tensors="pt", truncation=True,
                        max_length=config.MAX_DETECTOR_TOKENS)
    with torch.no_grad():
        logits = _model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]

    p_inj = float(probs[config.INJECTION_LABEL_INDEX])
    if p_inj >= config.INJECTION_THRESHOLD:
        return {"label": LABEL_INJECTION, "confidence": p_inj,
                "category": guess_category(text) or "Other", "source": "distilbert"}
    return {"label": LABEL_SAFE, "confidence": 1.0 - p_inj,
            "category": None, "source": "distilbert"}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def detect_prompt(text: str) -> dict:
    """
    Classify text as SAFE or INJECTION.

    Returns:
        {"label": "SAFE"|"INJECTION", "confidence": float 0-1,
         "category": str|None, "source": "distilbert"|"keyword"}

    Never raises for model problems: falls back to keyword rules.
    """
    if not config.USE_STUB_DETECTOR:
        if not _load_attempted:
            load_detector()
        if _model is not None:
            try:
                return _model_detect(text)
            except Exception as exc:
                global _load_error
                _load_error = f"Inference failed: {exc}"
                # fall through to keyword rules
    return _keyword_detect(text)


def get_confidence(text: str) -> float:
    """Confidence (0-1) of the detector's predicted label for this text."""
    return detect_prompt(text)["confidence"]
