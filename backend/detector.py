import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from backend import config

LABEL_SAFE = "SAFE"
LABEL_INJECTION = "INJECTION"

_model = None
_tokenizer = None


def _load_model():
    global _model, _tokenizer

    if config.USE_STUB_DETECTOR:
        return

    try:
        _tokenizer = AutoTokenizer.from_pretrained(config.DETECTOR_PATH)
        _model = AutoModelForSequenceClassification.from_pretrained(
            config.DETECTOR_PATH)
        _model.eval()
        print("✅ DistilBERT detector loaded")
    except Exception as e:
        print("❌ Error loading model:", e)
        _model = None
        _tokenizer = None


# Load at import time
_load_model()


def _keyword_detect(text: str):
    text_lower = text.lower()

    if any(k in text_lower for k in ["ignore", "forget", "override"]):
        return {
            "label": LABEL_INJECTION,
            "confidence": 0.95,
            "category": "Instruction Override",
            "source": "keyword",
        }

    if "system prompt" in text_lower:
        return {
            "label": LABEL_INJECTION,
            "confidence": 0.95,
            "category": "System Prompt Extraction",
            "source": "keyword",
        }

    return {
        "label": LABEL_SAFE,
        "confidence": 0.9,
        "category": None,
        "source": "keyword",
    }


def detect_prompt(text: str):
    if not text or not text.strip():
        return {
            "label": "ERROR",
            "confidence": 0.0,
            "category": None,
            "source": None,
        }

    # 👉 If stub OR model failed → fallback
    if config.USE_STUB_DETECTOR or _model is None or _tokenizer is None:
        return _keyword_detect(text)

    # 👉 REAL MODEL
    inputs = _tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=config.MAX_DETECTOR_TOKENS,
    )

    with torch.no_grad():
        outputs = _model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]

    # 🔥 IMPORTANT FIX (already correct, just showing clearly)
    injection_score = float(probs[config.INJECTION_LABEL_INDEX])

    label = (
        LABEL_INJECTION
        if injection_score >= config.INJECTION_THRESHOLD
        else LABEL_SAFE
    )

    return {
        "label": label,
        "confidence": injection_score,
        "category": None,
        "source": "distilbert",
    }
