"""Shared harness for the paper labs.

Two things live here, so each notebook is the paper and nothing else:

1. `llm()` - one call to a local model served by Ollama (http://127.0.0.1:11434).
   Temperature 0 and a fixed seed, so a rerun gives the same table. It returns the
   number of prompt tokens Ollama actually read, so a notebook can assert that a long
   prompt was not silently truncated.

2. `Cache` - an append-only JSONL file of finished calls. A sweep that dies at call
   300 of 400 resumes at call 301 when the cell is run again.

Nothing here reaches the network except Ollama on localhost.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

OLLAMA = "http://127.0.0.1:11434"
FAST = "qwen2.5:7b"            # GGUF, answers in seconds, 32k native context
STRONG = "qwen3.8:27b-q4_K_M"  # GGUF, slower, used where the size of the model is the question

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)


def _post(path: str, payload: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(
        OLLAMA + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def models() -> list[str]:
    with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=10) as r:
        return [m["name"] for m in json.loads(r.read())["models"]]


def llm(prompt: str, model: str = FAST, system: str | None = None,
        num_ctx: int = 8192, max_tokens: int = 512, stop: list[str] | None = None) -> dict:
    """One deterministic chat call. Returns text, prompt_tokens, output_tokens, seconds."""
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": prompt}]
    opts = {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": max_tokens}
    if stop:
        opts["stop"] = stop
    t = time.time()
    r = _post("/api/chat", {"model": model, "messages": msgs, "stream": False, "options": opts})
    return {
        "text": r["message"]["content"],
        "prompt_tokens": r.get("prompt_eval_count"),
        "output_tokens": r.get("eval_count"),
        "seconds": round(time.time() - t, 2),
    }


class Cache:
    """Append-only JSONL keyed by a string. `get` returns None for a call not yet made."""

    def __init__(self, name: str):
        self.path = DATA / f"{name}.jsonl"
        self.rows: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.rows[row["key"]] = row
        print(f"cache {self.path.name}: {len(self.rows)} finished calls restored")

    def get(self, key: str) -> dict | None:
        return self.rows.get(key)

    def put(self, key: str, row: dict) -> dict:
        row = {"key": key, **row}
        self.rows[key] = row
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"
