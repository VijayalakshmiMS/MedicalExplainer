"""One function, chat(), for every language model provider."""
import logging
import re
import threading
from functools import lru_cache

from openai import OpenAI, OpenAIError

from . import config
from .models import load

log = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    """No language model is configured, or the configured one failed."""


def _tidy(text: str) -> str:
    """gpt-oss models like to write citations as \u30101\u3011 and use special hyphens and spaces."""
    text = re.sub(r"\u3010(\d+)[^\u3011]*\u3011", r"[\1]", text)
    text = re.sub(r"[\u2010\u2011]", "-", text)
    return re.sub(r"[\u00a0\u2009\u202f]", " ", text).strip()


def _limit_message(error: OpenAIError) -> str:
    """Groq's free plan, for example, has limits per minute and per day; say how long to wait."""
    try:
        minutes = -(-int(float(error.response.headers.get("retry-after", "60"))) // 60)
    except (AttributeError, ValueError):
        minutes = 1
    wait = "a minute" if minutes <= 1 else f"about {minutes} minutes"
    return f"HTTP 429, its usage limit was reached. Try again in {wait}"


def chat(system: str, user: str, max_tokens: int = 700) -> str:
    settings = config.llm_settings()
    if settings.provider == "none":
        raise LLMUnavailable("No language model is set up.")
    if settings.provider == "local":
        return _local_chat(settings.model, system, user, max_tokens)
    options = {}
    if "gpt-oss" in settings.model:
        # A reasoning model: its thinking counts towards max_tokens, so keep it short and add room.
        options["reasoning_effort"] = "low"
        max_tokens += 800
    try:
        client = OpenAI(base_url=settings.base_url, api_key=settings.api_key or "missing",
                        timeout=60, max_retries=1)
        response = client.chat.completions.create(
            model=settings.model, temperature=0.1, max_tokens=max_tokens, **options,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        text = _tidy(response.choices[0].message.content or "")
    except OpenAIError as error:
        status = getattr(error, "status_code", None)
        log.warning("LLM call failed: %s (HTTP %s)", type(error).__name__, status)
        reason = {401: "HTTP 401, the API key is missing or wrong. Check the key in .env, save, "
                       "then restart the server",
                  429: _limit_message(error),
                  }.get(status, f"HTTP {status}" if status else "no connection")
        raise LLMUnavailable(
            f"The language model ({settings.provider}) could not be used: {reason}.") from error
    if not text:
        raise LLMUnavailable("The language model returned an empty answer.")
    return text


# --- Small model that runs on this computer, no key needed ---------------------------
_local_lock = threading.Lock()


@lru_cache(maxsize=1)
def _local_model(name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # float32: many laptop CPUs only emulate the 16-bit formats, which is far slower.
    return (load(AutoTokenizer.from_pretrained, name),
            load(AutoModelForCausalLM.from_pretrained, name, dtype=torch.float32).eval())


def _local_chat(name: str, system: str, user: str, max_tokens: int) -> str:
    import torch
    with _local_lock, torch.inference_mode():
        tokenizer, model = _local_model(name)
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt")
        output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                temperature=None, top_p=None, top_k=None)
        return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True).strip()
