"""Small local LLM access through Ollama. Callers catch LLMUnavailable and fall back to templates."""
import json
import re
import subprocess
import shutil
import os
import urllib.request
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config  # noqa: E402

BASE_URL = "http://127.0.0.1:11434"
TIMEOUT_S = 45
KEEP_ALIVE = "30m"
THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.S)


class LLMUnavailable(RuntimeError):
    pass


def default_model():
    return getattr(config, "LLM_MODEL", "qwen2.5:3b")


def is_thinking_model(model: str) -> bool:
    return model.startswith("qwen3")


def server_up() -> bool:
    try:
        urllib.request.urlopen(BASE_URL + "/api/tags", timeout=3).read()
        return True
    except Exception:
        return False


def installed_models():
    try:
        with urllib.request.urlopen(BASE_URL + "/api/tags", timeout=5) as r:
            return [m["name"] for m in json.load(r)["models"]]
    except Exception:
        return []


def ollama_exe():
    return shutil.which("ollama") or os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe")


def get_llm(model: str | None = None, temperature: float = 0, num_ctx: int | None = None):
    """ChatOllama that keeps the model loaded. Thinking is disabled for qwen3."""
    model = model or default_model()
    if model not in installed_models():
        raise LLMUnavailable(f"model {model} is not available from Ollama")
    from langchain_ollama import ChatOllama
    kwargs = dict(model=model, temperature=temperature, num_ctx=num_ctx or getattr(config, "LLM_NUM_CTX", 4096),
                  keep_alive=KEEP_ALIVE, base_url=BASE_URL, client_kwargs={"timeout": TIMEOUT_S}, seed=0)
    if is_thinking_model(model):
        kwargs["reasoning"] = False
    return ChatOllama(**kwargs)


def system_suffix(model: str) -> str:
    return " /no_think" if is_thinking_model(model) else ""


def strip_think(text: str):
    """(clean text, whether a <think> block was present)"""
    text = text or ""
    leaked = "<think>" in text and bool(THINK_RE.search(text).group(0).replace("<think>", "").replace("</think>", "").strip())
    return THINK_RE.sub("", text).strip(), leaked


def invoke(messages, model: str | None = None, tools=None):
    """One call. Raises LLMUnavailable on any failure."""
    try:
        llm = get_llm(model)
        if tools:
            llm = llm.bind_tools(tools)
        return llm.invoke(messages)
    except LLMUnavailable:
        raise
    except Exception as e:  # timeout, connection refused, bad response
        raise LLMUnavailable(str(e)) from e


def health(model: str | None = None) -> dict:
    """{up, model, vram_used, gpu_offload_pct}: warm the model up, then read `ollama ps`."""
    model = model or default_model()
    out = {"up": server_up(), "model": model, "vram_used": None, "gpu_offload_pct": None}
    if not out["up"]:
        return out
    try:
        invoke("Reply with OK.", model)
        ps = subprocess.run([ollama_exe(), "ps"], capture_output=True, text=True, timeout=15).stdout
        for line in ps.splitlines()[1:]:
            if line.split()[0] == model:
                m = re.search(r"(\d+)%/(\d+)%\s+CPU/GPU", line)
                out["gpu_offload_pct"] = int(m.group(2)) if m else (100 if "100% GPU" in line else 0 if "100% CPU" in line else None)
        smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout.strip()
        out["vram_used"] = int(smi) if smi.isdigit() else None
    except (LLMUnavailable, subprocess.SubprocessError, OSError, IndexError):
        out["up"] = False
    return out
