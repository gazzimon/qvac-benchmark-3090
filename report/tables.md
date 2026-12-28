## Embeddings

### Model — fixed: QVAC Fabric 6193b2e, F16

|  | Recall@10 | Spanish | Difference [95% CI] | Verdict | Cosine vs ref. | 1 query p50 / p95 (ms) | Docs/s | VRAM (GB) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B (ref.) | 0.654 | 0.471 |  |  | — | 7.9 / 9.7 | 161 | 6.1 |
| Qwen3-Embedding-4B | 0.724 | 0.786 | +0.070 [+0.030, +0.111] | better | — | 20.9 / 24.0 | 45 | 10.4 |
| Qwen3-Embedding-8B | 0.711 | 0.914 | +0.057 [+0.008, +0.105] | better | — | 32.2 / 37.7 | 28 | 17.2 |

### Model — fixed: QVAC Fabric 6193b2e, F16 (4B as reference)

|  | Recall@10 | Spanish | Difference [95% CI] | Verdict | Cosine vs ref. | 1 query p50 / p95 (ms) | Docs/s | VRAM (GB) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-Embedding-4B (ref.) | 0.724 | 0.786 |  |  | — | 20.9 / 24.0 | 45 | 10.4 |
| Qwen3-Embedding-8B | 0.711 | 0.914 | -0.014 [-0.057, +0.030] | inconclusive | — | 32.2 / 37.7 | 28 | 17.2 |

### Engine — fixed: Qwen3-Embedding-0.6B, 16-bit

|  | Recall@10 | Spanish | Difference [95% CI] | Verdict | Cosine vs ref. | 1 query p50 / p95 (ms) | Docs/s | VRAM (GB) |
|---|---|---|---|---|---|---|---|---|
| vLLM 0.31.0 (ref.) | 0.659 | 0.500 |  |  | — | 29.0 / 31.3 | 136 | 5.7 |
| SGLang 999a6fa | 0.654 | 0.471 | -0.005 [-0.016, +0.005] | equivalent | 0.9998 | 20.4 / 36.4 | 182 | 7.9 |
| QVAC Fabric 6193b2e | 0.654 | 0.471 | -0.005 [-0.016, +0.005] | equivalent | 0.9999 | 7.9 / 9.7 | 161 | 6.1 |

### Engine — fixed: Qwen3-Embedding-4B, 16-bit, 8k context

|  | Recall@10 | Spanish | Difference [95% CI] | Verdict | Cosine vs ref. | 1 query p50 / p95 (ms) | Docs/s | VRAM (GB) |
|---|---|---|---|---|---|---|---|---|
| vLLM 0.31.0 (ref.) | 0.727 | 0.800 |  |  | — | 38.9 / 41.5 | 42 | 10.9 |
| SGLang 999a6fa | 0.727 | 0.786 | +0.000 [-0.008, +0.008] | equivalent | 0.9998 | 25.9 / 47.3 | 45 | 12.3 |
| QVAC Fabric 6193b2e | 0.724 | 0.786 | -0.003 [-0.008, +0.000] | equivalent | 0.9999 | 20.7 / 23.8 | 45 | 9.3 |

### Quantization — fixed: Qwen3-Embedding-0.6B, QVAC Fabric

|  | Recall@10 | Spanish | Difference [95% CI] | Verdict | Cosine vs ref. | 1 query p50 / p95 (ms) | Docs/s | VRAM (GB) |
|---|---|---|---|---|---|---|---|---|
| F16 (ref.) | 0.654 | 0.471 |  |  | — | 7.9 / 9.7 | 161 | 6.1 |
| Q8_0 | 0.641 | 0.429 | -0.014 [-0.027, +0.000] | inconclusive | 0.9993 | 8.8 / 10.4 | 153 | 5.6 |

### Quantization — fixed: Qwen3-Embedding-4B, QVAC Fabric, 8k context

|  | Recall@10 | Spanish | Difference [95% CI] | Verdict | Cosine vs ref. | 1 query p50 / p95 (ms) | Docs/s | VRAM (GB) |
|---|---|---|---|---|---|---|---|---|
| F16 (ref.) | 0.724 | 0.786 |  |  | — | 20.7 / 23.8 | 45 | 9.3 |
| Q8_0 | 0.724 | 0.786 | +0.000 [-0.008, +0.008] | equivalent | 0.9995 | 18.0 / 21.8 | 46 | 5.8 |

## End-to-end search (hybrid top-16 + reranker)

### NDCG@10

| Reranker | Embedding | All | Spanish | English | Δ all | Δ Spanish | Δ English |
|---|---|---|---|---|---|---|---|
| 4B F16 | 0.6B F16 (ref.) | 0.545 | 0.361 | 0.588 |  |  |  |
| 4B F16 | 4B F16 | 0.596 | 0.596 | 0.596 | +0.051 [+0.028, +0.075] better | +0.236 [+0.134, +0.339] better | +0.008 [-0.004, +0.021] inconclusive |
| 4B F16 | 8B F16 | 0.608 | 0.662 | 0.595 | +0.063 [+0.037, +0.089] better | +0.302 [+0.200, +0.404] better | +0.007 [-0.009, +0.024] inconclusive |
| 4B Q8_0 | 0.6B F16 (ref.) | 0.545 | 0.361 | 0.588 |  |  |  |
| 4B Q8_0 | 4B F16 | 0.598 | 0.598 | 0.598 | +0.053 [+0.029, +0.077] better | +0.237 [+0.136, +0.342] better | +0.010 [-0.002, +0.023] inconclusive |
| 4B Q8_0 | 4B Q8_0 | 0.599 | 0.589 | 0.601 | +0.054 [+0.030, +0.078] better | +0.228 [+0.128, +0.332] better | +0.013 [+0.001, +0.027] better |

## Rerankers

### Model — fixed: QVAC Fabric 6193b2e, F16

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) | 2 clients p95 (s) | 8 clients p95 (s) | Searches/s (8) | Searches/Wh (8) | VRAM, both services (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-Reranker-0.6B (ref.) | 0.623 | 0.760 |  |  |  | — | 139 / 158 | 0.28 | 1.09 | 7.53 | 96 | 6.7 |
| bge-reranker-v2-m3 | 0.631 | 0.644 | +0.009 [-0.022, +0.040] | inconclusive | -0.116 [-0.194, -0.037] | 0.6165 | 87 / 103 | 0.18 | 0.73 | 11.46 | 157 | 4.3 |
| Qwen3-Reranker-4B | 0.705 | 0.864 | +0.082 [+0.052, +0.113] | better | +0.104 [+0.035, +0.174] | 0.6732 | 532 / 598 | 1.15 | 4.40 | 1.88 | 24 | 13.8 |
| Qwen3-Reranker-8B | 0.739 | 0.840 | +0.116 [+0.088, +0.145] | better | +0.079 [+0.003, +0.155] | 0.7072 | 849 / 963 | 1.84 | 7.00 | 1.18 | 15 | 20.5 |

### Model — fixed: QVAC Fabric 6193b2e, F16 (4B as reference)

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) | 2 clients p95 (s) | 8 clients p95 (s) | Searches/s (8) | Searches/Wh (8) | VRAM, both services (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-Reranker-4B (ref.) | 0.705 | 0.864 |  |  |  | — | 532 / 598 | 1.15 | 4.40 | 1.88 | 24 | 13.8 |
| Qwen3-Reranker-8B | 0.739 | 0.840 | +0.034 [+0.010, +0.058] | better | -0.025 [-0.075, +0.023] | 0.8105 | 849 / 963 | 1.84 | 7.00 | 1.18 | 15 | 20.5 |

### Engine — fixed: Qwen3-Reranker-0.6B, 16-bit

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) | 2 clients p95 (s) | 8 clients p95 (s) | Searches/s (8) | Searches/Wh (8) | VRAM, both services (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM 0.31.0 (ref.) | 0.625 | 0.757 |  |  |  | — | 110 / 115 | 0.16 | 0.52 | 15.24 | 194 | 5.7 |
| SGLang 999a6fa | 0.625 | 0.772 | +0.000 [-0.008, +0.008] | equivalent | +0.015 [-0.007, +0.039] | 0.9996 | 116 / 126 | 0.17 | 0.77 | 10.27 | 138 | 7.9 |
| QVAC Fabric 6193b2e | 0.623 | 0.760 | -0.002 [-0.008, +0.004] | equivalent | +0.003 [-0.017, +0.024] | 0.9996 | 139 / 158 | 0.28 | 1.09 | 7.53 | 96 | 6.7 |

### Engine — fixed: Qwen3-Reranker-4B, 16-bit

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) | 2 clients p95 (s) | 8 clients p95 (s) | Searches/s (8) | Searches/Wh (8) | VRAM, both services (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM 0.31.0 (ref.) | 0.702 | 0.865 |  |  |  | — | 369 / 428 | 0.71 | 2.81 | 2.97 | 37 | 14.0 |
| SGLang 999a6fa | 0.703 | 0.869 | +0.001 [-0.006, +0.009] | equivalent | +0.003 [-0.006, +0.016] | 0.9995 | 426 / 522 | 0.89 | 3.45 | 2.41 | 30 | 14.8 |
| QVAC Fabric 6193b2e | 0.705 | 0.864 | +0.003 [-0.002, +0.009] | equivalent | -0.001 [-0.016, +0.015] | 0.9997 | 532 / 598 | 1.15 | 4.40 | 1.88 | 24 | 13.8 |

### Quantization — fixed: Qwen3-Reranker-4B, QVAC Fabric

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) | 2 clients p95 (s) | 8 clients p95 (s) | Searches/s (8) | Searches/Wh (8) | VRAM, both services (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F16 (ref.) | 0.705 | 0.864 |  |  |  | — | 532 / 598 | 1.15 | 4.40 | 1.88 | 24 | 13.8 |
| Q8_0 | 0.708 | 0.881 | +0.003 [-0.005, +0.011] | equivalent | +0.017 [+0.001, +0.037] | 0.9991 | 517 / 584 | 1.12 | 4.30 | 1.93 | 24 | 10.3 |
| Q4_K_M | 0.705 | 0.854 | -0.000 [-0.017, +0.016] | equivalent | -0.010 [-0.039, +0.019] | 0.9699 | 560 / 632 | 1.21 | 4.64 | 1.79 | 23 | 8.6 |

### Quantization — fixed: Qwen3-Reranker-8B, QVAC Fabric

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) | 2 clients p95 (s) | 8 clients p95 (s) | Searches/s (8) | Searches/Wh (8) | VRAM, both services (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F16 (ref.) | 0.739 | 0.840 |  |  |  | — | 849 / 963 | 1.84 | 7.00 | 1.18 | 15 | 20.5 |
| Q8_0 | 0.736 | 0.838 | -0.003 [-0.008, +0.002] | equivalent | -0.002 [-0.007, +0.004] | 0.9993 | 871 / 973 | 1.88 | 7.27 | 1.14 | 14 | 13.9 |
| Q4_K_M | 0.727 | 0.847 | -0.012 [-0.024, +0.001] | inconclusive | +0.007 [-0.021, +0.036] | 0.9425 | 954 / 1053 | 2.05 | 7.88 | 1.05 | 13 | 10.8 |

### Instruction — fixed: Qwen3-Reranker-0.6B Q8_0, QVAC Fabric

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) | 2 clients p95 (s) | 8 clients p95 (s) | Searches/s (8) | Searches/Wh (8) | VRAM, both services (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GGUF default (English) (ref.) | 0.598 | 0.694 |  |  |  | — | 136 / 151 | — | — | — | — | — |
| task instruction (Spanish) | 0.625 | 0.753 | +0.027 [+0.001, +0.053] | better | +0.058 [-0.009, +0.123] | 0.7721 | 141 / 154 | — | — | — | — | — |

### Instruction — fixed: Qwen3-Reranker-4B F16, QVAC Fabric

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) | 2 clients p95 (s) | 8 clients p95 (s) | Searches/s (8) | Searches/Wh (8) | VRAM, both services (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GGUF default (English) (ref.) | 0.588 | 0.843 |  |  |  | — | 501 / 567 | — | — | — | — | — |
| task instruction (Spanish) | 0.705 | 0.864 | +0.117 [+0.087, +0.147] | better | +0.021 [-0.040, +0.083] | 0.6906 | 532 / 598 | — | — | — | — | — |

## Live speech to text

### Model, clean — fixed: vLLM 0.31.0, BF16

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-ASR 1.7B (1 s chunks) (ref.) | 4.3 |  |  | 1.70 | 0.31 / 0.42 | 1.7 | 0/60 | 7.6 | 139 |
| Voxtral Mini 4B Realtime | 3.4 | -0.8 [-2.2, +0.4] | inconclusive | 2.36 | 0.91 / 0.92 | 0.0 | 0/60 | 16.1 | 150 |

### Model, road noise — fixed: vLLM 0.31.0, BF16

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-ASR 1.7B (1 s chunks) (ref.) | 3.9 |  |  | 1.69 | 0.31 / 0.41 | 1.6 | 0/60 | 7.6 | 139 |
| Voxtral Mini 4B Realtime | 5.5 | +1.6 [-0.4, +4.7] | inconclusive | 2.36 | 0.91 / 0.93 | 0.0 | 0/60 | 16.1 | 149 |

### Model, two sessions — fixed: vLLM 0.31.0, BF16

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-ASR 1.7B (1 s chunks) (ref.) | 4.3 |  |  | 1.71 | 0.30 / 0.44 | 1.7 | 0/60 | 7.6 | 160 |
| Voxtral Mini 4B Realtime | 3.4 | -0.8 [-2.2, +0.4] | inconclusive | 3.00 | 5.53 / 7.51 | 0.0 | 0/60 | 16.1 | 165 |

### Engine, clean — fixed: Voxtral Mini 4B Realtime, 16-bit, temperature 0

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| vLLM 0.31.0 (ref.) | 3.4 |  |  | 2.36 | 0.91 / 0.92 | 0.0 | 0/60 | 16.1 | 150 |
| QVAC Fabric b9257 | 3.7 | +0.3 [+0.0, +0.7] | equivalent | 2.52 | 0.20 / 0.24 | 0.0 | 0/60 | 12.8 | 150 |

### Engine, road noise — fixed: Voxtral Mini 4B Realtime, 16-bit, temperature 0

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| vLLM 0.31.0 (ref.) | 5.5 |  |  | 2.36 | 0.91 / 0.93 | 0.0 | 0/60 | 16.1 | 149 |
| QVAC Fabric b9257 | 5.6 | +0.1 [-0.1, +0.4] | equivalent | 2.52 | 0.20 / 0.22 | 0.0 | 0/60 | 12.8 | 150 |

### Quantization, clean — fixed: Voxtral Mini 4B Realtime, QVAC Fabric b9257, temperature 0

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| F16 (ref.) | 3.7 |  |  | 2.52 | 0.20 / 0.24 | 0.0 | 0/60 | 12.8 | 150 |
| Q8_0 | 3.7 | +0.0 [+0.0, +0.0] | equivalent | 2.52 | 0.14 / 0.18 | 0.0 | 0/60 | 9.8 | 143 |

### Quantization, road noise — fixed: Voxtral Mini 4B Realtime, QVAC Fabric b9257, temperature 0

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| F16 (ref.) | 5.6 |  |  | 2.52 | 0.20 / 0.22 | 0.0 | 0/60 | 12.8 | 150 |
| Q8_0 | 5.5 | -0.1 [-0.4, +0.0] | equivalent | 2.52 | 0.14 / 0.15 | 0.0 | 0/60 | 9.8 | 143 |

### Temperature, clean — fixed: Voxtral Mini 4B Realtime Q8_0, QVAC Fabric b9257

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| 0 (ref.) | 3.7 |  |  | 2.52 | 0.14 / 0.18 | 0.0 | 0/60 | 9.8 | 143 |
| 0.8 (server default) | 3.9 | +0.2 [-0.4, +0.8] | equivalent | 2.52 | 0.15 / 0.18 | 0.0 | 0/60 | 9.8 | 143 |

### Temperature, road noise — fixed: Voxtral Mini 4B Realtime Q8_0, QVAC Fabric b9257

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| 0 (ref.) | 5.5 |  |  | 2.52 | 0.14 / 0.15 | 0.0 | 0/60 | 9.8 | 143 |
| 0.8 (server default) | 5.5 | +0.0 [-0.7, +0.8] | equivalent | 2.52 | 0.14 / 0.16 | 0.0 | 0/60 | 9.8 | 143 |

### Temperature, two sessions — fixed: Voxtral Mini 4B Realtime Q8_0, QVAC Fabric b9257

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| 0 (ref.) | 3.7 |  |  | 2.53 | 0.15 / 0.19 | 0.0 | 0/60 | 10.1 | 164 |
| 0.8 (server default) | 4.3 | +0.6 [+0.0, +1.4] | inconclusive | 2.53 | 0.16 / 0.20 | 0.0 | 0/60 | 10.1 | 164 |

### System, clean — fixed: each model in the engine we could run it in

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-ASR 1.7B, vLLM (ref.) | 4.3 |  |  | 1.70 | 0.31 / 0.42 | 1.7 | 0/60 | 7.6 | 139 |
| Whisper large-v3-turbo F16, @qvac/asr-ggml | 3.4 | -0.8 [-2.2, +0.3] | inconclusive | 1.83 | 0.29 / 0.50 | 6.4 | 0/60 | 4.0 | 186 |
| Voxtral 4B, vLLM | 3.4 | -0.8 [-2.2, +0.4] | inconclusive | 2.36 | 0.91 / 0.92 | 0.0 | 0/60 | 16.1 | 150 |
| Voxtral 4B Q8_0, QVAC Fabric b9257 | 3.7 | -0.6 [-2.1, +0.9] | inconclusive | 2.52 | 0.14 / 0.18 | 0.0 | 0/60 | 9.8 | 143 |
| Voxtral 4B Q8_0, QVAC Fabric 6193b2e, -np 2 (production) | 3.6 | -0.6 [-2.0, +0.7] | inconclusive | 2.52 | 0.14 / 0.16 | 0.0 | 0/60 | 8.2 | 142 |

### System, road noise — fixed: each model in the engine we could run it in

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-ASR 1.7B, vLLM (ref.) | 3.9 |  |  | 1.69 | 0.31 / 0.41 | 1.6 | 0/60 | 7.6 | 139 |
| Whisper large-v3-turbo F16, @qvac/asr-ggml | 3.6 | -0.3 [-1.4, +0.7] | inconclusive | 1.83 | 0.29 / 0.50 | 8.2 | 0/60 | 4.0 | 185 |
| Voxtral 4B, vLLM | 5.5 | +1.6 [-0.4, +4.7] | inconclusive | 2.36 | 0.91 / 0.93 | 0.0 | 0/60 | 16.1 | 149 |
| Voxtral 4B Q8_0, QVAC Fabric b9257 | 5.5 | +1.6 [-0.4, +4.7] | inconclusive | 2.52 | 0.14 / 0.15 | 0.0 | 0/60 | 9.8 | 143 |
| Voxtral 4B Q8_0, QVAC Fabric 6193b2e, -np 2 (production) | 4.1 | +0.3 [-0.7, +1.3] | inconclusive | 2.52 | 0.14 / 0.15 | 0.0 | 0/60 | 8.2 | 143 |

### System, two sessions — fixed: each model in the engine we could run it in

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-ASR 1.7B, vLLM (ref.) | 4.3 |  |  | 1.71 | 0.30 / 0.44 | 1.7 | 0/60 | 7.6 | 160 |
| Voxtral 4B, vLLM | 3.4 | -0.8 [-2.2, +0.4] | inconclusive | 3.00 | 5.53 / 7.51 | 0.0 | 0/60 | 16.1 | 165 |
| Voxtral 4B Q8_0, QVAC Fabric b9257 | 3.7 | -0.6 [-2.1, +0.9] | inconclusive | 2.53 | 0.15 / 0.19 | 0.0 | 0/60 | 10.1 | 164 |
| Voxtral 4B Q8_0, QVAC Fabric 6193b2e, -np 2 (production) | 4.9 | +0.6 [-1.5, +3.7] | inconclusive | 2.52 | 0.15 / 0.18 | 0.0 | 0/60 | 8.4 | 164 |

### Build, clean — fixed: Voxtral Mini 4B Realtime Q8_0, QVAC Fabric, server defaults

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| b9257, -np 4 (ref.) | 3.9 |  |  | 2.52 | 0.15 / 0.18 | 0.0 | 0/60 | 9.8 | 143 |
| 6193b2e, -np 2 (production) | 3.6 | -0.3 [-1.1, +0.5] | inconclusive | 2.52 | 0.14 / 0.16 | 0.0 | 0/60 | 8.2 | 142 |

### Build, road noise — fixed: Voxtral Mini 4B Realtime Q8_0, QVAC Fabric, server defaults

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| b9257, -np 4 (ref.) | 5.5 |  |  | 2.52 | 0.14 / 0.16 | 0.0 | 0/60 | 9.8 | 143 |
| 6193b2e, -np 2 (production) | 4.1 | -1.4 [-4.3, +0.4] | inconclusive | 2.52 | 0.14 / 0.15 | 0.0 | 0/60 | 8.2 | 143 |

### Build, two sessions — fixed: Voxtral Mini 4B Realtime Q8_0, QVAC Fabric, server defaults

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| b9257, -np 4 (ref.) | 4.3 |  |  | 2.53 | 0.16 / 0.20 | 0.0 | 0/60 | 10.1 | 164 |
| 6193b2e, -np 2 (production) | 4.9 | +0.6 [-1.1, +3.3] | inconclusive | 2.52 | 0.15 / 0.18 | 0.0 | 0/60 | 8.4 | 164 |

### CPU limit, two sessions — fixed: Voxtral Mini 4B Realtime, vLLM 0.31.0

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| 4 cores (ref.) | 3.4 |  |  | 3.04 | 5.59 / 7.65 | 0.0 | 0/60 | 16.1 | 166 |
| 6 cores | 3.4 | +0.0 [+0.0, +0.0] | equivalent | 3.05 | 5.72 / 7.66 | 0.0 | 0/60 | 16.1 | 165 |

