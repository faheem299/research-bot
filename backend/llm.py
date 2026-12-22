"""Text generation through the local Ollama server (config.OLLAMA_URL, this computer only).

The model runs in Ollama's own process: an out-of-memory there can't take the app
down, and the app never loads LLM weights. Ollama never downloads anything here;
models are pulled by you with `ollama pull <name>`.
"""
import json
import re

import requests

from . import config

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_model = config.OLLAMA_MODEL


class ModelMissing(RuntimeError):
    """Ollama is running but doesn't have the requested model."""


def set_model(name):
    """Use another Ollama model (the name from `ollama list`)."""
    global _model
    if name and name.strip():
        _model = name.strip()


def strip_thinking(text):
    """Remove <think> blocks: closed ones, an unclosed one at the start, and one still being written."""
    text = _THINK.sub("", text).split("<think>")[0]
    return text.split("</think>")[-1].strip()


def list_models():
    """Names of the chat models Ollama has on this computer."""
    try:
        r = requests.get(config.OLLAMA_URL + "/api/tags", timeout=5)
        r.raise_for_status()
    except requests.RequestException:
        raise RuntimeError("Ollama isn't running, so its other models can't be listed.") from None
    return [m["name"] for m in r.json()["models"]
            if "completion" in m.get("capabilities", ["completion"])]     # leaves out embedding models


def _post(path, body, stream=False, read_timeout=300):
    try:
        r = requests.post(config.OLLAMA_URL + path, json=body, stream=stream,
                          timeout=(5, read_timeout))
    except requests.ConnectionError:
        raise RuntimeError("Ollama isn't running.\nStart Ollama from the Start menu, then ask again.") from None
    if r.status_code == 404:
        r.close()
        raise ModelMissing(f"Ollama doesn't have the model \"{body['model']}\".\n"
                           f"Check the name in Settings (see `ollama list`), or download it yourself:\n"
                           f"ollama pull {body['model']}")
    if not r.ok:
        msg = r.text[:300]
        r.close()
        raise RuntimeError(f"Ollama error {r.status_code}: {msg}")
    return r


def generate(messages, max_new_tokens=config.MAX_NEW_TOKENS, on_text=None, model=None):
    """Chat-style generation. messages = [{"role": ..., "content": ...}, ...].

    on_text, if given, is called with the answer so far each time it grows.
    model is another Ollama model to use instead of the answer model.
    """
    body = {
        "model": model or _model, "messages": messages, "stream": True,
        "keep_alive": config.OLLAMA_KEEP_ALIVE,
        "options": {"temperature": config.TEMPERATURE, "top_p": 0.9, "repeat_penalty": 1.05,
                    "num_predict": max_new_tokens, "num_ctx": config.NUM_CTX},
    }
    text = shown = ""
    with _post("/api/chat", body, stream=True) as r:
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if chunk.get("error"):
                raise RuntimeError(f"Ollama: {chunk['error']}")
            text += chunk.get("message", {}).get("content", "")
            before, shown = shown, strip_thinking(text)
            if on_text and shown and shown != before:
                on_text(shown)
            if chunk.get("done"):
                break
    return strip_thinking(text)


def preload():
    """Ask Ollama to put the model on the GPU now, so the first answer doesn't wait for it."""
    _post("/api/generate", {"model": _model, "keep_alive": config.OLLAMA_KEEP_ALIVE},
          read_timeout=120).close()
