#!/usr/bin/env python
"""Minimal OpenAI-compatible judge server wrapping an in-process vLLM `LLM`.

Why this exists: on the Apple-Silicon Metal venv (`~/.venv-vllm-metal`), vLLM's
full `vllm serve` OpenAI server crashes on every request because its prometheus
instrumentation middleware is incompatible with the installed Starlette
(`AttributeError: '_IncludedRouter' object has no attribute 'path'`). Fixing that
would mean changing the carefully-pinned Metal stack. This shim skips vLLM's
server entirely and reuses the proven in-process `LLM.chat(...)` path (the exact
call the judges use), exposing just `/v1/models` and `/v1/chat/completions` so
Inspect's `vllm/` (or `openai-api/`) provider can drive it.

Run from the Metal venv:
    ~/.venv-vllm-metal/bin/python serve_qwen_judge.py \
        --model mlx-community/Qwen3-4B-Instruct-2507-4bit --max-model-len 4096 --port 8000

Then point Inspect at it (e.g. in `.env`):
    VLLM_BASE_URL=http://localhost:8000/v1
    VLLM_API_KEY=dummy
and run, e.g.:
    inspect eval inspect_tasks/sentiment.py \
        --model vllm/mlx-community/Qwen3-4B-Instruct-2507-4bit \
        -T data=../../tmp/mini_sentiment_input.json

Calls are serialized with a lock (a single in-process `LLM` is not safe to call
concurrently); fine for these small judge batches.
"""
from __future__ import annotations

import argparse
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI, Request
from vllm import LLM, SamplingParams


def build_app(model: str, max_model_len: int, gpu_mem: float) -> FastAPI:
    print(f"Loading judge model: {model} (max_model_len={max_model_len})")
    llm = LLM(
        model=model,
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=gpu_mem,
        max_model_len=max_model_len,
    )
    lock = threading.Lock()
    app = FastAPI()

    @app.get("/v1/models")
    def list_models() -> dict:
        return {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "vllm-metal"}]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> dict:
        body = await request.json()
        messages = body.get("messages", [])
        sampling = SamplingParams(
            temperature=body.get("temperature", 0.0) or 0.0,
            top_p=body.get("top_p", 1.0) or 1.0,
            max_tokens=body.get("max_tokens") or 512,
        )
        # Inspect/OpenAI clients put extra_body keys at the top level of the body;
        # the judges pass {"chat_template_kwargs": {"enable_thinking": False}}.
        chat_kwargs = body.get("chat_template_kwargs")
        kw = {"chat_template_kwargs": chat_kwargs} if chat_kwargs else {}

        with lock:
            outputs = llm.chat([messages], sampling, **kw)
        out = outputs[0]
        text = out.outputs[0].text
        prompt_toks = len(out.prompt_token_ids)
        completion_toks = len(out.outputs[0].token_ids)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": completion_toks,
                "total_tokens": prompt_toks + completion_toks,
            },
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    app = build_app(args.model, args.max_model_len, args.gpu_memory_utilization)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
