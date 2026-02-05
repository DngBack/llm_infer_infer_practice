import time
import threading
import statistics
import httpx

from transformers import AutoTokenizer

# NVML for VRAM peak
from pynvml import (
    nvmlInit, nvmlShutdown, nvmlDeviceGetHandleByIndex,
    nvmlDeviceGetMemoryInfo
)

API_URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "Qwen/Qwen3-0.6B"  # must match server model id
GPU_INDEX = 0

PROMPT_TOKENS = 200
GEN_TOKENS = 200
RUNS = 10

def make_exact_token_prompt(tokenizer, n_tokens: int) -> str:
    # Make a prompt with exactly n_tokens by constructing token ids then decoding.
    # Use a repeated pattern that tokenizes stably for the chosen tokenizer.
    base = " hello"
    text = base * 5000
    ids = tokenizer.encode(text, add_special_tokens=False)
    ids = ids[:n_tokens]
    return tokenizer.decode(ids)

class VramSampler:
    def __init__(self, gpu_index=0, interval_s=0.01):
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.peak_used_bytes = 0
        self._th = None

    def start(self):
        nvmlInit()
        self.handle = nvmlDeviceGetHandleByIndex(self.gpu_index)
        self._stop.clear()
        self.peak_used_bytes = 0
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        while not self._stop.is_set():
            info = nvmlDeviceGetMemoryInfo(self.handle)
            self.peak_used_bytes = max(self.peak_used_bytes, int(info.used))
            time.sleep(self.interval_s)

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(timeout=1.0)
        nvmlShutdown()

def one_run(prompt: str, tokenizer) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": GEN_TOKENS,
        "temperature": 0.0,
        "stream": True,
    }

    sampler = VramSampler(GPU_INDEX, interval_s=0.01)
    sampler.start()

    t0 = time.perf_counter()
    ttft = None
    out_text_chunks = []

    with httpx.Client(timeout=None) as client:
        with client.stream("POST", API_URL, json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                if line.startswith("data: "):
                    data = line[len("data: "):]
                    if data.strip() == "[DONE]":
                        break
                    import json
                    obj = json.loads(data)

                    # ChatCompletions stream: choices[0].delta.content
                    delta = obj["choices"][0].get("delta", {}).get("content", "")
                    if delta:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        out_text_chunks.append(delta)

    t1 = time.perf_counter()
    sampler.stop()

    full_out = "".join(out_text_chunks)
    out_tok = len(tokenizer.encode(full_out, add_special_tokens=False))

    total_time = t1 - t0
    tok_s = None
    if ttft is not None and out_tok > 0:
        decode_time = total_time - ttft
        if decode_time > 0:
            tok_s = out_tok / decode_time

    return {
        "ttft_s": ttft,
        "out_tokens": out_tok,
        "total_s": total_time,
        "decode_tok_s": tok_s,
        "peak_vram_mb": sampler.peak_used_bytes / (1024**2),
    }

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
    prompt = make_exact_token_prompt(tokenizer, PROMPT_TOKENS)

    results = []
    # Warmup (giảm nhiễu JIT/caching)
    for _ in range(3):
        _ = one_run(prompt, tokenizer)

    for i in range(RUNS):
        r = one_run(prompt, tokenizer)
        results.append(r)
        print(f"[{i+1}/{RUNS}] TTFT={r['ttft_s']:.4f}s | "
              f"decode={r['decode_tok_s']:.2f} tok/s | "
              f"peakVRAM={r['peak_vram_mb']:.1f} MB | out_tok={r['out_tokens']}")

    ttfts = [x["ttft_s"] for x in results if x["ttft_s"] is not None]
    tps = [x["decode_tok_s"] for x in results if x["decode_tok_s"] is not None]
    vram = [x["peak_vram_mb"] for x in results]

    def p95(xs):
        xs = sorted(xs)
        k = int(0.95 * (len(xs)-1))
        return xs[k]

    print("\n=== Summary ===")
    print(f"TTFT: mean={statistics.mean(ttfts):.4f}s | p95={p95(ttfts):.4f}s")
    print(f"Decode tok/s: mean={statistics.mean(tps):.2f} | p95={p95(tps):.2f}")
    print(f"Peak VRAM (MB): max={max(vram):.1f} | mean={statistics.mean(vram):.1f}")

if __name__ == "__main__":
    main()
