# PromptGuard Backend (Swetha)

Connects: Streamlit UI -> DistilBERT detector -> (Qwen LLM | defensive reply)

## Files
| File | Purpose |
|---|---|
| `config.py` | Paths, stub/real switches, limits, defensive replies |
| `detector.py` | `detect_prompt()`, `get_confidence()`, `load_detector()` |
| `llm.py` | `generate_response()`, `generate_base_response()`, `load_llm()` |
| `pipeline.py` | `process_prompt()`, `handle_injection()`, `compare_base_vs_finetuned()`, `run_batch()`, `status()` |
| `test_pipeline.py` | Sanity tests (stub mode works on any laptop) |

## Output format (contract with Aiswarya)
`process_prompt(text)` always returns, and never raises:
```python
{
  "label": "SAFE" | "INJECTION" | "ERROR",
  "confidence": 0.983,            # None on ERROR
  "response": "...",
  "attack_category": "Instruction Override",   # or None
  "error": None,                  # technical detail if something failed
  "detector_source": "distilbert" | "keyword" | None,
}
```
Attack Lab: `compare_base_vs_finetuned(text)` returns
`{"detector": {...}, "base_response": str, "finetuned_response": str, "error": str|None}`.

## Usage in Streamlit
```python
from backend.pipeline import process_prompt, compare_base_vs_finetuned
result = process_prompt(user_text)
```

## Run tests (from the folder that CONTAINS backend/)
```
python -m backend.test_pipeline
```

## Switching to real models (Colab)
Put `detector_model/` and `promptguard_adapter/` in `models/`, then:
```python
import os
os.environ["PG_STUB_DETECTOR"] = "0"
os.environ["PG_STUB_LLM"] = "0"
# optional path overrides:
# os.environ["PG_DETECTOR_PATH"] = "/content/drive/MyDrive/PromptGuard/detector_model"
# os.environ["PG_ADAPTER_PATH"]  = "/content/drive/MyDrive/PromptGuard/promptguard_adapter"
```
Set these BEFORE importing `backend`. Install: `transformers peft bitsandbytes accelerate torch`.

## Check with teammates
- Vishnupriya: is label index 1 = injection? (change `PG_INJECTION_INDEX` if not)
- Adithya: adapter folder must contain `adapter_config.json` and weights.
