"""Poll Ollama every 30 s until all candidate models are present or the time limit passes.

    python src/agent/wait_models.py [--minutes 45]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.agent import llm  # noqa: E402

MODELS = ["qwen2.5:3b", "qwen3:4b", "qwen2.5:1.5b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--first-only", action="store_true", help="return as soon as the primary model is ready")
    a = ap.parse_args()
    deadline = time.time() + a.minutes * 60
    while True:
        have = llm.installed_models()
        ready = [m for m in MODELS if m in have]
        if len(ready) == len(MODELS) or (a.first_only and MODELS[0] in ready) or time.time() >= deadline:
            break
        time.sleep(30)
    print("ready:", ready or "none", "| missing:", [m for m in MODELS if m not in ready] or "none")


if __name__ == "__main__":
    main()
