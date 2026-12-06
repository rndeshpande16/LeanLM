# [Project Name]

A decoder-only Transformer implemented from scratch in PyTorch, with a focus on
understanding and measuring inference efficiency. Built by a team of three
students at VJTI Mumbai as a learning project.

**Status:** in progress (started Dec 2026)

## What we're building
- Core architecture without high-level wrappers: RMSNorm, Rotary Position
  Embeddings (RoPE), Grouped-Query Attention (GQA)
- A small model trained on a TinyStories subset, with held-out validation perplexity
- KV-caching for autoregressive generation, with tests that cached and uncached
  outputs match
- FP16 and INT8 weight-only quantization, evaluated on both speed and perplexity
- Optional: one fused Triton kernel, benchmarked against PyTorch

## What we plan to measure
- Tokens/sec and peak VRAM vs. sequence length, with and without KV-cache
- KV-cache size vs. number of KV heads (MHA vs. GQA)
- Perplexity before and after quantization
- All benchmarks on a single documented GPU type, with warmup and CUDA
  synchronization

## Goals
This is a learning project. The model will be small, and the point is a
correct, well-tested implementation with honest benchmarks, not state-of-the-art quality.

## Team
See `LOG.md` for who built what.
