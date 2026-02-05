# LLM Inference Optimization for Nvidia 

## Step 1: Check benchmark 

```
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-0.6B \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.92 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 8 \
  --dtype float16 \
  --enforce-eager
```

check benchmark with bench_ttft_decode.py
