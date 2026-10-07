"""
llm.py - Qwen2.5-1.5B-Instruct + Adithya's QLoRA adapter.

Two modes:
  * STUB (default): returns canned replies. Works on any laptop.
  * REAL: loads base Qwen (4-bit on a CUDA GPU, e.g. Colab) and attaches
    the adapter from config.ADAPTER_PATH.

Main functions:
    load_llm()                         -> bool
    generate_response(text, use_adapter=True) -> str
    generate_base_response(text)       -> str   (base Qwen, adapter OFF)

generate_* functions RAISE on failure. pipeline.py catches the error and
turns it into a friendly message.
"""

import contextlib
import os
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


def load_llm() -> bool:
    """Load base Qwen (+ adapter if found). Returns True if the real model is ready."""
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
            # CPU fallback - works but is slow; fine only for quick tests.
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
# Generation
# ---------------------------------------------------------------------------

def _get_current_datetime_context() -> str:
    """Return the current date/time for the LLM."""

    now = datetime.now(ZoneInfo("Asia/Kolkata"))

    return (
        f"Current date: {now.strftime('%d %B %Y')}\n"
        f"Current time: {now.strftime('%I:%M %p')}\n"
        "Timezone: India Standard Time (IST)\n"
        "Use this information when answering date or time-related questions. "
        "Do not say that you do not have access to the current date or time."
    )


def _stub_reply(text: str, use_adapter: bool) -> str:
    tag = "fine-tuned" if use_adapter else "base"

    return (
        f'[stub {tag} model] This is a placeholder answer to: "{text[:80]}"'
    )


def _generate(text: str, use_adapter: bool) -> str:
    import torch

    model, tokenizer = _state["model"], _state["tokenizer"]

    # Get the current date/time dynamically.
    current_datetime = _get_current_datetime_context()

    # Add the current date/time to the system instructions.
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

    # Adapter OFF => behaves like the original base Qwen.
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


def generate_response(
    text: str,
    use_adapter: bool = True,
) -> str:
    """
    Generate an answer.

    use_adapter=True
        -> fine-tuned PromptGuard Qwen

    use_adapter=False
        -> base Qwen (for the Attack Lab comparison).

    Raises RuntimeError if the real model can't be used.
    """

    if config.USE_STUB_LLM:
        return _stub_reply(
            text,
            use_adapter,
        )

    if not _load_attempted:
        load_llm()

    if not _state["loaded"]:
        raise RuntimeError(
            f"LLM not loaded: {_state['error']}"
        )

    return _generate(
        text,
        use_adapter,
    )


def generate_base_response(text: str) -> str:
    """Base Qwen without the adapter."""

    return generate_response(
        text,
        use_adapter=False,
    )
