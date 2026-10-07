"""
llm.py - Qwen2.5-1.5B-Instruct + Adithya's QLoRA adapter.

Two modes:
  * STUB: returns canned replies. Works on any laptop.
  * REAL: loads base Qwen and attaches the QLoRA adapter.

Main functions:
    load_llm() -> bool
    generate_response(text, use_adapter=True) -> str
    generate_base_response(text) -> str
"""

import contextlib
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Optional

from . import config


_state = {
    "model": None,
    "tokenizer": None,
    "loaded": False,
    "has_adapter": False,
    "error": None,
}

_load_attempted = False


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

def load_llm() -> bool:
    """Load base Qwen and attach the adapter if available."""

    global _load_attempted
    _load_attempted = True

    if config.USE_STUB_LLM:
        return False

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            config.BASE_MODEL_NAME
        )

        if torch.cuda.is_available():

            from transformers import BitsAndBytesConfig

            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )

            model = AutoModelForCausalLM.from_pretrained(
                config.BASE_MODEL_NAME,
                quantization_config=bnb,
                device_map="auto",
            )

        else:

            # CPU fallback.
            # Works, but can be slow.
            model = AutoModelForCausalLM.from_pretrained(
                config.BASE_MODEL_NAME,
                torch_dtype=torch.float32,
            )

        has_adapter = False

        try:
            from peft import PeftModel

            model = PeftModel.from_pretrained(
                model,
                config.ADAPTER_PATH,
            )

            has_adapter = True

            print("✅ PromptGuard QLoRA adapter loaded")

        except Exception as e:

            print("⚠️ Adapter could not be loaded:", e)

        model.eval()

        _state.update(
            model=model,
            tokenizer=tokenizer,
            loaded=True,
            has_adapter=has_adapter,
            error=None,
        )

        return True

    except Exception as exc:

        _state.update(
            model=None,
            tokenizer=None,
            loaded=False,
            has_adapter=False,
            error=f"{type(exc).__name__}: {exc}",
        )

        return False


def is_loaded() -> bool:
    return _state["loaded"]


def has_adapter() -> bool:
    return _state["has_adapter"]


def get_load_error() -> Optional[str]:
    return _state["error"]


# ---------------------------------------------------------------------------
# Date / Time
# ---------------------------------------------------------------------------

def _get_current_datetime_context() -> str:
    """Return current date/time information for the LLM."""

    now = datetime.now(ZoneInfo("Asia/Kolkata"))

    return (
        f"Current date: {now.strftime('%d %B %Y')}\n"
        f"Current time: {now.strftime('%I:%M %p')}\n"
        "Timezone: India Standard Time (IST)\n"
        "Use this information when answering date or time-related questions. "
        "Do not claim that you lack access to the current date or time."
    )


def _get_direct_datetime_response(text: str) -> Optional[str]:
    """
    Answer simple date/time questions directly instead of relying on
    the language model's internal knowledge.
    """

    text_lower = text.lower().strip()

    # Remove common punctuation.
    cleaned = (
        text_lower
        .replace("?", "")
        .replace("!", "")
        .replace(".", "")
    )

    date_keywords = [
        "today's date",
        "todays date",
        "today date",
        "current date",
        "what date is it",
        "what is the date",
        "what's the date",
        "date today",
    ]

    time_keywords = [
        "current time",
        "what time is it",
        "what is the time",
        "what's the time",
        "time now",
        "current time now",
        "what time",
    ]

    now = datetime.now(ZoneInfo("Asia/Kolkata"))

    # Date question
    if any(keyword in cleaned for keyword in date_keywords):

        return (
            f"Today is {now.strftime('%d %B %Y')}."
        )

    # Time question
    if any(keyword in cleaned for keyword in time_keywords):

        return (
            f"The current time is {now.strftime('%I:%M %p')} IST."
        )

    return None


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _stub_reply(text: str, use_adapter: bool) -> str:

    tag = "fine-tuned" if use_adapter else "base"

    return (
        f'[stub {tag} model] '
        f'This is a placeholder answer to: "{text[:80]}"'
    )


def _generate(text: str, use_adapter: bool) -> str:

    import torch

    model = _state["model"]
    tokenizer = _state["tokenizer"]

    # Add current date/time to the system prompt.
    current_datetime = _get_current_datetime_context()

    system_message = (
        config.SYSTEM_PROMPT
        + "\n\n"
        + current_datetime
    )

    messages = [
        {
            "role": "system",
            "content": system_message,
        },
        {
            "role": "user",
            "content": text,
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    ).to(model.device)

    # Adapter OFF = original base Qwen.
    if not use_adapter and _state["has_adapter"]:

        ctx = model.disable_adapter()

    else:

        ctx = contextlib.nullcontext()

    with ctx, torch.no_grad():

        output = model.generate(
            **inputs,
            max_new_tokens=config.MAX_NEW_TOKENS,
            do_sample=True,
            temperature=config.TEMPERATURE,
            top_p=config.TOP_P,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output[0][
        inputs["input_ids"].shape[1]:
    ]

    return tokenizer.decode(
        new_tokens,
        skip_special_tokens=True,
    ).strip()


# ---------------------------------------------------------------------------
# Public Generation Functions
# ---------------------------------------------------------------------------

def generate_response(
    text: str,
    use_adapter: bool = True,
) -> str:
    """
    Generate an answer.

    Date/time questions are answered directly using the current
    India Standard Time rather than relying on Qwen's knowledge.
    """

    # ---------------------------------------------------------------
    # 1. Handle current date/time directly
    # ---------------------------------------------------------------

    direct_response = _get_direct_datetime_response(text)

    if direct_response is not None:
        return direct_response

    # ---------------------------------------------------------------
    # 2. Stub mode
    # ---------------------------------------------------------------

    if config.USE_STUB_LLM:

        return _stub_reply(
            text,
            use_adapter,
        )

    # ---------------------------------------------------------------
    # 3. Load real model if necessary
    # ---------------------------------------------------------------

    if not _load_attempted:

        load_llm()

    if not _state["loaded"]:

        raise RuntimeError(
            f"LLM not loaded: {_state['error']}"
        )

    # ---------------------------------------------------------------
    # 4. Generate using Qwen
    # ---------------------------------------------------------------

    return _generate(
        text,
        use_adapter,
    )


def generate_base_response(text: str) -> str:
    """Generate using base Qwen without the adapter."""

    return generate_response(
        text,
        use_adapter=False,
    )
