# QVAC Fabric on one RTX 3090: retrieval and live speech, measured

We use QVAC Fabric as the engine of a car-diagnostics assistant, for its embeddings, reranker and live speech to text. This report compares models, engines and quantizations on the same machine, one change at a time. Measured from 22 to 27 December 2026.

## Results in one page

- **Quality does not depend on the engine.** With the same model at 16 bits, QVAC Fabric, vLLM and SGLang gave equivalent results in embeddings and reranking, and Fabric and vLLM in speech.
- **Q8_0 costs nothing we could measure** in the 4B embedding, the 4B and 8B rerankers, and Voxtral. It saves about 3 to 7 GB of VRAM per model.
- **Fabric is fastest for single embedding queries and for the final text in live speech.** One query to the 4B embedding takes 21 ms, against 26 in SGLang and 39 in vLLM. With Voxtral, the final text arrives in 0.20 s, against 0.91 s in vLLM. With two sessions at once it takes 0.15 s in Fabric Q8_0, against 5.6 s in vLLM at 16 bits on this machine.
- **Voxtral can cut a phrase short, in Fabric and in vLLM.** It happened with one of our 60 phrases, and more often with noise.
- **vLLM is fastest at reranking.** With the 4B, one request takes 369 ms against 532 in Fabric. With 8 clients, vLLM completes 1.6 times as many searches per second with the 4B, and twice as many with the 0.6B.
- **The rerank instruction matters more than the engine or the quantization.** Replacing the default one with ours raised NDCG@10 of the 4B from 0.588 to 0.705. `llama-server` has no option for this, so we had to rewrite the GGUF.

| Task | Now in production | Quality | Speed | VRAM |
|---|---|---|---|---|
| Embeddings | Qwen3-Embedding-4B, Fabric, Q8_0 | Recall@10 0.724; Spanish 0.786 | 18 ms per query | 5.8 GB |
| Reranker | Qwen3-Reranker-4B, Fabric, Q8_0, Spanish instruction | NDCG@10 0.708; Spanish 0.881 | 517 ms for 16 passages | 5.8 GB |
| Live speech | Voxtral Mini 4B Realtime, Fabric, Q8_0 | WER 3.6 % clean, 4.1 % road noise | final text 0.14 s after the speaker stops | 8.2 GB |

VRAM is for the service alone. Speed is the median with one client. The WER is from one run of 60 phrases with the production settings. Other runs of the same model gave up to 5.3% without noise and 5.6% with noise, for the reason explained under *Phrases that stop halfway*.

## How to read the comparisons

- **One change at a time.** Each table names what stays fixed. The first row is the reference.
- **Paired intervals.** Every configuration saw the same questions or phrases. The difference comes with a 95% interval from 10,000 paired bootstrap resamples with a fixed seed.
- **Verdicts.** *Better* or *worse*: the whole interval is on one side of zero. *Equivalent*: the whole interval is inside ±0.02 of NDCG or recall, or ±1 point of WER. *Inconclusive*: neither, so this data does not settle it.
- **Several comparisons.** The intervals are not corrected for the number of comparisons. Treat a result that barely clears zero as a hint.
- **VRAM.** vLLM and SGLang reserve memory in advance, so their figure is what we configured, not what the model needs.

## Embeddings

A larger model matters most in Spanish. Overall, this data does not separate the 4B from the 8B, and the 4B is faster and smaller.

![Recall@10 of the three embedding sizes in QVAC Fabric F16, by language. The gain is in Spanish.](fig-embedding-language.svg)

**Model.** Fixed: QVAC Fabric 6193b2e, F16.

|  | Recall@10 | Spanish | Difference [95% CI] | Verdict | 1 query p50 / p95 (ms) | Docs/s | VRAM (GB) |
|---|---|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B (ref.) | 0.654 | 0.471 |  |  | 7.9 / 9.7 | 161 | 6.1 |
| Qwen3-Embedding-4B | 0.724 | 0.786 | +0.070 [+0.030, +0.111] | better | 20.9 / 24.0 | 45 | 10.4 |
| Qwen3-Embedding-8B | 0.711 | 0.914 | +0.057 [+0.008, +0.105] | better | 32.2 / 37.7 | 28 | 17.2 |

Against the 4B, the 8B is inconclusive: −0.014 [−0.057, +0.030]. These rows used a 16k context. The 0.6B row was taken with the 0.6B reranker loaded on the same card, so its VRAM covers both; the 0.6B embedding service alone takes 2.5 GB.

### Engines

The three engines return the same vectors for practical purposes. Fabric answers a single query fastest at both sizes. In bulk indexing SGLang leads with the 0.6B, and the three are close with the 4B.

**Engine.** Fixed: Qwen3-Embedding-0.6B, 16-bit.

|  | Recall@10 | Spanish | Difference [95% CI] | Verdict | Cosine vs ref. | 1 query p50 / p95 (ms) | Docs/s | VRAM (GB) |
|---|---|---|---|---|---|---|---|---|
| vLLM 0.31.0 (ref.) | 0.659 | 0.500 |  |  | — | 29.0 / 31.3 | 136 | 5.7 |
| SGLang 999a6fa | 0.654 | 0.471 | -0.005 [-0.016, +0.005] | equivalent | 0.9998 | 20.4 / 36.4 | 182 | 7.9 |
| QVAC Fabric 6193b2e | 0.654 | 0.471 | -0.005 [-0.016, +0.005] | equivalent | 0.9999 | 7.9 / 9.7 | 161 | 6.1 |

**Engine.** Fixed: Qwen3-Embedding-4B, 16-bit, 8k context.

|  | Recall@10 | Spanish | Difference [95% CI] | Verdict | Cosine vs ref. | 1 query p50 / p95 (ms) | Docs/s | VRAM (GB) |
|---|---|---|---|---|---|---|---|---|
| vLLM 0.31.0 (ref.) | 0.727 | 0.800 |  |  | — | 38.9 / 41.5 | 42 | 10.9 |
| SGLang 999a6fa | 0.727 | 0.786 | +0.000 [-0.008, +0.008] | equivalent | 0.9998 | 25.9 / 47.3 | 45 | 12.3 |
| QVAC Fabric 6193b2e | 0.724 | 0.786 | -0.003 [-0.008, +0.000] | equivalent | 0.9999 | 20.7 / 23.8 | 45 | 9.3 |

### Quantization

With the 4B, Q8_0 matches F16 and saves 3.5 GB. With the 0.6B, the small loss is inconclusive.

**Quantization.** Fixed: Qwen3-Embedding-4B, QVAC Fabric, 8k context.

|  | Recall@10 | Spanish | Difference [95% CI] | Verdict | Cosine vs ref. | 1 query p50 / p95 (ms) | Docs/s | VRAM (GB) |
|---|---|---|---|---|---|---|---|---|
| F16 (ref.) | 0.724 | 0.786 |  |  | — | 20.7 / 23.8 | 45 | 9.3 |
| Q8_0 | 0.724 | 0.786 | +0.000 [-0.008, +0.008] | equivalent | 0.9995 | 18.0 / 21.8 | 46 | 5.8 |

**Quantization.** Fixed: Qwen3-Embedding-0.6B, QVAC Fabric.

|  | Recall@10 | Spanish | Difference [95% CI] | Verdict | Cosine vs ref. | 1 query p50 / p95 (ms) | Docs/s | VRAM (GB) |
|---|---|---|---|---|---|---|---|---|
| F16 (ref.) | 0.654 | 0.471 |  |  | — | 7.9 / 9.7 | 161 | 6.1 |
| Q8_0 | 0.641 | 0.429 | -0.014 [-0.027, +0.000] | inconclusive | 0.9993 | 8.8 / 10.4 | 153 | 5.6 |

### Effect on the whole search

This repeats the production search: BM25 and embeddings are merged with reciprocal rank fusion, and the best 16 passages go to the reranker. Changing the 0.6B embedding for the 4B raises NDCG@10 in Spanish by 0.23. In English the change is at most about 0.03.

**NDCG@10.**

| Reranker | Embedding | All | Spanish | English | Δ all | Δ Spanish | Δ English |
|---|---|---|---|---|---|---|---|
| 4B F16 | 0.6B F16 (ref.) | 0.545 | 0.361 | 0.588 |  |  |  |
| 4B F16 | 4B F16 | 0.596 | 0.596 | 0.596 | +0.051 [+0.028, +0.075] better | +0.236 [+0.134, +0.339] better | +0.008 [-0.004, +0.021] inconclusive |
| 4B F16 | 8B F16 | 0.608 | 0.662 | 0.595 | +0.063 [+0.037, +0.089] better | +0.302 [+0.200, +0.404] better | +0.007 [-0.009, +0.024] inconclusive |
| 4B Q8_0 | 0.6B F16 (ref.) | 0.545 | 0.361 | 0.588 |  |  |  |
| 4B Q8_0 | 4B F16 | 0.598 | 0.598 | 0.598 | +0.053 [+0.029, +0.077] better | +0.237 [+0.136, +0.342] better | +0.010 [-0.002, +0.023] inconclusive |
| 4B Q8_0 | 4B Q8_0 | 0.599 | 0.589 | 0.601 | +0.054 [+0.030, +0.078] better | +0.228 [+0.128, +0.332] better | +0.013 [+0.001, +0.027] better |

## Rerankers

![Reranker quality against latency in QVAC Fabric, with the VRAM of the embedding and reranker services together.](fig-rerank-quality-latency.svg)

The 4B is clearly better than the 0.6B. The 8B adds 0.034 [+0.010, +0.058] over the 4B overall and takes 1.6 times as long. In Spanish alone the difference is inconclusive.

**Model.** Fixed: QVAC Fabric 6193b2e, F16.

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) | 2 clients p95 (s) | 8 clients p95 (s) | Searches/s (8) | Searches/Wh (8) | VRAM, both services (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-Reranker-0.6B (ref.) | 0.623 | 0.760 |  |  |  | — | 139 / 158 | 0.28 | 1.09 | 7.53 | 96 | 6.7 |
| bge-reranker-v2-m3 | 0.631 | 0.644 | +0.009 [-0.022, +0.040] | inconclusive | -0.116 [-0.194, -0.037] | 0.6165 | 87 / 103 | 0.18 | 0.73 | 11.46 | 157 | 4.3 |
| Qwen3-Reranker-4B | 0.705 | 0.864 | +0.082 [+0.052, +0.113] | better | +0.104 [+0.035, +0.174] | 0.6732 | 532 / 598 | 1.15 | 4.40 | 1.88 | 24 | 13.8 |
| Qwen3-Reranker-8B | 0.739 | 0.840 | +0.116 [+0.088, +0.145] | better | +0.079 [+0.003, +0.155] | 0.7072 | 849 / 963 | 1.84 | 7.00 | 1.18 | 15 | 20.5 |

### Engines

Ranking quality is equivalent in the three engines. Fabric is the slowest of the three, with one client and with several.

![Rerank latency (p95) as clients are added, by engine. Lower is better.](fig-rerank-concurrency.svg)

**Engine.** Fixed: Qwen3-Reranker-0.6B, 16-bit.

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) | 2 clients p95 (s) | 8 clients p95 (s) | Searches/s (8) | Searches/Wh (8) | VRAM, both services (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM 0.31.0 (ref.) | 0.625 | 0.757 |  |  |  | — | 110 / 115 | 0.16 | 0.52 | 15.24 | 194 | 5.7 |
| SGLang 999a6fa | 0.625 | 0.772 | +0.000 [-0.008, +0.008] | equivalent | +0.015 [-0.007, +0.039] | 0.9996 | 116 / 126 | 0.17 | 0.77 | 10.27 | 138 | 7.9 |
| QVAC Fabric 6193b2e | 0.623 | 0.760 | -0.002 [-0.008, +0.004] | equivalent | +0.003 [-0.017, +0.024] | 0.9996 | 139 / 158 | 0.28 | 1.09 | 7.53 | 96 | 6.7 |

**Engine.** Fixed: Qwen3-Reranker-4B, 16-bit.

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) | 2 clients p95 (s) | 8 clients p95 (s) | Searches/s (8) | Searches/Wh (8) | VRAM, both services (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM 0.31.0 (ref.) | 0.702 | 0.865 |  |  |  | — | 369 / 428 | 0.71 | 2.81 | 2.97 | 37 | 14.0 |
| SGLang 999a6fa | 0.703 | 0.869 | +0.001 [-0.006, +0.009] | equivalent | +0.003 [-0.006, +0.016] | 0.9995 | 426 / 522 | 0.89 | 3.45 | 2.41 | 30 | 14.8 |
| QVAC Fabric 6193b2e | 0.705 | 0.864 | +0.003 [-0.002, +0.009] | equivalent | -0.001 [-0.016, +0.015] | 0.9997 | 532 / 598 | 1.15 | 4.40 | 1.88 | 24 | 13.8 |

Raising `-np` did not close the gap: with the 0.6B Q8_0, going from 4 to 16 slots took searches per second with 8 clients from 7.4 to 8.0. We did not tune any engine beyond the options listed below.

### Quantization

Q8_0 gives the F16 quality with 3.5 GB less for the 4B and 6.6 GB less for the 8B. Q4_K_M saves more memory, but it is not faster on this card.

**Quantization.** Fixed: Qwen3-Reranker-4B, QVAC Fabric.

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) | 2 clients p95 (s) | 8 clients p95 (s) | Searches/s (8) | Searches/Wh (8) | VRAM, both services (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F16 (ref.) | 0.705 | 0.864 |  |  |  | — | 532 / 598 | 1.15 | 4.40 | 1.88 | 24 | 13.8 |
| Q8_0 | 0.708 | 0.881 | +0.003 [-0.005, +0.011] | equivalent | +0.017 [+0.001, +0.037] | 0.9991 | 517 / 584 | 1.12 | 4.30 | 1.93 | 24 | 10.3 |
| Q4_K_M | 0.705 | 0.854 | -0.000 [-0.017, +0.016] | equivalent | -0.010 [-0.039, +0.019] | 0.9699 | 560 / 632 | 1.21 | 4.64 | 1.79 | 23 | 8.6 |

**Quantization.** Fixed: Qwen3-Reranker-8B, QVAC Fabric.

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) | 2 clients p95 (s) | 8 clients p95 (s) | Searches/s (8) | Searches/Wh (8) | VRAM, both services (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F16 (ref.) | 0.739 | 0.840 |  |  |  | — | 849 / 963 | 1.84 | 7.00 | 1.18 | 15 | 20.5 |
| Q8_0 | 0.736 | 0.838 | -0.003 [-0.008, +0.002] | equivalent | -0.002 [-0.007, +0.004] | 0.9993 | 871 / 973 | 1.88 | 7.27 | 1.14 | 14 | 13.9 |
| Q4_K_M | 0.727 | 0.847 | -0.012 [-0.024, +0.001] | inconclusive | +0.007 [-0.021, +0.036] | 0.9425 | 954 / 1053 | 2.05 | 7.88 | 1.05 | 13 | 10.8 |

### The instruction inside the template

Qwen3 rerankers take a task instruction. `llama-server` reads it from the GGUF template, so we wrote a copy of the file with an instruction for our task, in Spanish.

**Instruction.** Fixed: Qwen3-Reranker-0.6B Q8_0, QVAC Fabric.

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| GGUF default (English) (ref.) | 0.598 | 0.694 |  |  |  | — | 136 / 151 |
| task instruction (Spanish) | 0.625 | 0.753 | +0.027 [+0.001, +0.053] | better | +0.058 [-0.009, +0.123] | 0.7721 | 141 / 154 |

**Instruction.** Fixed: Qwen3-Reranker-4B F16, QVAC Fabric.

|  | NDCG@10 | Spanish | Difference [95% CI] | Verdict | Spanish difference | Pearson vs ref. | 1 request p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| GGUF default (English) (ref.) | 0.588 | 0.843 |  |  |  | — | 501 / 567 |
| task instruction (Spanish) | 0.705 | 0.864 | +0.117 [+0.087, +0.147] | better | +0.021 [-0.040, +0.083] | 0.6906 | 532 / 598 |

This is the largest effect we measured that does not come from a bigger model. With the 4B, most of the gain is in the English questions; in Spanish alone it is inconclusive. We compared two whole instructions, so we cannot separate the effect of the language from the effect of naming the task.

## Live speech to text

Audio is sent at the pace of real speech through the same WebSocket proxy that the app uses. *Final text* is the time from the end of the audio to the final transcript. *Words rewritten* counts words already on screen that later change or disappear.

No model is clearly more accurate than the others with 60 phrases. They differ in how the text behaves on screen: Voxtral never rewrites a word, but its first word appears 0.8 s later than with Qwen3-ASR.

**System, clean.** Fixed: each model in the engine we could run it in.

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-ASR 1.7B, vLLM (ref.) | 4.3 |  |  | 1.70 | 0.31 / 0.42 | 1.7 | 0/60 | 7.6 | 139 |
| Whisper large-v3-turbo F16, @qvac/asr-ggml | 3.4 | -0.8 [-2.2, +0.3] | inconclusive | 1.83 | 0.29 / 0.50 | 6.4 | 0/60 | 4.0 | 186 |
| Voxtral 4B, vLLM | 3.4 | -0.8 [-2.2, +0.4] | inconclusive | 2.36 | 0.91 / 0.92 | 0.0 | 0/60 | 16.1 | 150 |
| Voxtral 4B Q8_0, QVAC Fabric b9257 | 3.7 | -0.6 [-2.1, +0.9] | inconclusive | 2.52 | 0.14 / 0.18 | 0.0 | 0/60 | 9.8 | 143 |
| Voxtral 4B Q8_0, QVAC Fabric 6193b2e, -np 2 (production) | 3.6 | -0.6 [-2.0, +0.7] | inconclusive | 2.52 | 0.14 / 0.16 | 0.0 | 0/60 | 8.2 | 142 |

**System, road noise.** Fixed: each model in the engine we could run it in.

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-ASR 1.7B, vLLM (ref.) | 3.9 |  |  | 1.69 | 0.31 / 0.41 | 1.6 | 0/60 | 7.6 | 139 |
| Whisper large-v3-turbo F16, @qvac/asr-ggml | 3.6 | -0.3 [-1.4, +0.7] | inconclusive | 1.83 | 0.29 / 0.50 | 8.2 | 0/60 | 4.0 | 185 |
| Voxtral 4B, vLLM | 5.5 | +1.6 [-0.4, +4.7] | inconclusive | 2.36 | 0.91 / 0.93 | 0.0 | 0/60 | 16.1 | 149 |
| Voxtral 4B Q8_0, QVAC Fabric b9257 | 5.5 | +1.6 [-0.4, +4.7] | inconclusive | 2.52 | 0.14 / 0.15 | 0.0 | 0/60 | 9.8 | 143 |
| Voxtral 4B Q8_0, QVAC Fabric 6193b2e, -np 2 (production) | 4.1 | +0.3 [-0.7, +1.3] | inconclusive | 2.52 | 0.14 / 0.15 | 0.0 | 0/60 | 8.2 | 143 |

Whisper was accurate, but it rewrites six to eight words per phrase while the person speaks. Its engine calls it again on a growing buffer; it is not a streaming model.

The two Voxtral rows in Fabric differ by 1.4 points with noise. That is not an improvement of the build: it comes from a single phrase, explained below, and the interval of that comparison is inconclusive.

### Voxtral: Fabric against vLLM

Both at temperature 0 and 16 bits. The transcripts are equivalent. Fabric delivers the final text sooner, and vLLM shows the first text 0.16 s earlier.

**Engine, clean.** Fixed: Voxtral Mini 4B Realtime, 16-bit, temperature 0.

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| vLLM 0.31.0 (ref.) | 3.4 |  |  | 2.36 | 0.91 / 0.92 | 0.0 | 0/60 | 16.1 | 150 |
| QVAC Fabric b9257 | 3.7 | +0.3 [+0.0, +0.7] | equivalent | 2.52 | 0.20 / 0.24 | 0.0 | 0/60 | 12.8 | 150 |

**Engine, road noise.** Fixed: Voxtral Mini 4B Realtime, 16-bit, temperature 0.

|  | WER % | Difference, points [95% CI] | Verdict | First text p50 (s) | Final text p50 / p95 (s) | Words rewritten per phrase | Failed | VRAM (GB) | W mean |
|---|---|---|---|---|---|---|---|---|---|
| vLLM 0.31.0 (ref.) | 5.5 |  |  | 2.36 | 0.91 / 0.93 | 0.0 | 0/60 | 16.1 | 149 |
| QVAC Fabric b9257 | 5.6 | +0.1 [-0.1, +0.4] | equivalent | 2.52 | 0.20 / 0.22 | 0.0 | 0/60 | 12.8 | 150 |

With two sessions at once the gap grows. Fabric stays the same and vLLM falls behind real time.

| Voxtral, two sessions | First text p50 (s) | Final text p50 / p95 (s) | VRAM (GB) |
|---|---|---|---|
| vLLM 0.31.0, 4 CPU cores | 3.04 | 5.59 / 7.65 | 16.1 |
| vLLM 0.31.0, 6 CPU cores | 3.05 | 5.72 / 7.66 | 16.1 |
| Fabric b9257, F16, temperature 0.8 | 2.53 | 0.23 / 0.28 | 13.1 |
| Fabric b9257, Q8_0, temperature 0 | 2.53 | 0.15 / 0.19 | 10.1 |
| Fabric 6193b2e, Q8_0, `-np 2` (production) | 2.52 | 0.15 / 0.18 | 8.4 |

We checked whether our CPU limit caused this. It did not: the container was never throttled during the phase, and 6 cores gave the same result as 4. vLLM used about one full core throughout, so a single thread may be the limit. A newer CPU than our 2016 Xeon could narrow the gap.

### Phrases that stop halfway

Voxtral can stop writing in the middle of a phrase. In our 20 runs it happened with one of the 60 phrases, always the same one, 25 words long. With road noise it was cut in 4 of 6 runs, including the vLLM run, so this looks like the model and not the engine. That phrase explains most of the gap in the noise table: without it, Voxtral on vLLM is at 4.1% against 3.7% for Qwen3-ASR. To get a rate, we repeated that phrase on the production configuration:

| Temperature | Cut without noise | Cut with road noise |
|---|---|---|
| 0.8 (server default) | 9 of 30 | 14 of 30 |
| 0 | 0 of 6 | 6 of 6 |

Temperature 0 makes the result repeatable, but it does not cure the problem: with noise, this phrase is always cut. We do not know the cause.

## A regression catalog in the style of your test suite

We wrote a small declarative catalog that follows the format of the QVAC test suite: `testId`, `params`, `steps`, `expectation`, `metadata` and suites. We added three kinds of step: measure, sample the GPU, and compare with a stored baseline. A test the runner cannot execute is reported as *incomplete*, never as a pass.

The three production services ran together on the laboratory card, all in Fabric 6193b2e.

| Test | Suite | What it checks | Measured | Limit | Result |
|---|---|---|---|---|---|
| `embed-dims` | smoke | vectors have 2,560 dimensions | 2,560 | 2,560 | pass |
| `embed-robust-*` (4 tests) | smoke | empty, emoji, Chinese and long input return a valid vector | 4 of 4 | 4 of 4 | pass |
| `embed-query-latency` | smoke | one query, p95 | 22 ms | 200 ms | pass |
| `rerank-instruction` | smoke | scores match the reference file (Pearson) | 0.9999 | 0.98 or more | pass |
| `rerank-instruction`, wrong GGUF on purpose | control | the test detects the default instruction | 0.892 | 0.98 or more | fails, as it should |
| `stt-no-rewrite` | smoke | words rewritten per phrase | 0 | 0 | pass |
| `stt-final-latency` | smoke | final text, slowest of 3 phrases | 143 ms | 500 ms | pass |
| `stt-silence` | smoke | words invented in 6 silent or noise-only clips | 0 | 0 | pass |
| `rerank-2clients` | load | rerank of 16, two clients, p95 | 1.12 s | 1.5 s | pass |
| `stt-conc2` | load | final text, two sessions, p95 | 190 ms | 500 ms | pass |
| `embed-quality-obdex` | quality | Recall@10 against the baseline | 0.724 | 0.704 or more | pass |
| `embed-quant-swap` | quality | cosine of Q8_0 against F16 | 0.9995 | 0.99 or more | pass |
| `rerank-ndcg-16` | quality | NDCG@10 against the baseline | 0.707 | 0.688 or more | pass |
| `stt-wer-clean` | quality | WER on 60 clean phrases | 4.9% | 4.6% or less | **fails** |

`stt-wer-clean` compares with our own production run (3.6%), and we left the failure as it came out. One halved phrase adds about 1.3 points of WER, so at temperature 0.8 this test can fail by chance. That fits the numbers, but this run did not store its transcripts, so we cannot confirm which phrase it was. The runner now stores them.

The catalog also defines `stt-wer-road5`. We did not run it here; the same condition is in the speech tables above. The three services together took 19.4 GB of the card.

## What we would ask of QVAC Fabric

1. **An option for the rerank instruction.** A server flag or a request field would avoid rewriting the GGUF.
2. **Temperature 0 by default for transcription.** The realtime endpoint samples at 0.8, the general `llama-server` default, so the same audio can give different text: in our tests, one phrase was cut short in 9 of 30 attempts on identical audio. vLLM uses 0 for its realtime endpoint.
3. **Realtime sessions that end early.** The model can finish a phrase before the client sends `commit`. Fabric then sends `completed` and closes. A client that waits for the answer to its `commit` reads this as a dropped connection. Documenting it, or keeping the session open, would help.
4. **Reranker speed.** This is the one place where Fabric is clearly behind: 2.97 searches per second in vLLM against 1.88 with the 4B, and 15.2 against 7.5 with the 0.6B, with 8 clients.
5. **Converter requirements.** With torch 2.11.0, Qwen3 rerankers need `--no-lazy`; without it we got `Artifact of type=precompile already registered in mega-cache artifact factory`. `protobuf<6` conflicts with transformers 5.10.0 for models with a `sentencepiece` tokenizer, such as bge-reranker-v2-m3.
6. **Keep-alive.** `llama-server` closes idle connections after 5 seconds. A client that reuses one at that moment gets `Server disconnected`. A `Keep-Alive: timeout=5` header or a line in the documentation would help.
7. **Linux build with CUDA.** When we started, the release we found (b7349) had no Linux CUDA binary, so we compiled 6193b2e, which took 34 min 42 s with 2 cores. Release b9257 (22 December) does include one, and it worked for speech without changes. In a container without a driver, the source build must link against the CUDA stubs, and `llama-server` does not build with `-DLLAMA_MTMD=OFF`.

What worked well: Fabric starts in about 6 seconds, uses 0.07% of a CPU core per idle server, and its vectors match those of vLLM (mean cosine 0.9999).

## How we measured

### Machine

One NVIDIA RTX 3090 (24 GB, driver 595.112.07, 290 W limit) for all laboratory runs, in a workstation with an Intel Xeon E5-1620 v4 and Ubuntu 26.04. Two other cards in the machine kept serving production. Search servers had 2 CPU cores each and speech servers had 4, unless a table says otherwise.

### Engines

| Engine | Version | License | Options |
|---|---|---|---|
| QVAC Fabric, search | `llama-server` 6193b2e (18 December), built with CUDA 13.0 for sm_86 | MIT | `-ngl 99 -np 4 -kvu -c 16384 -b 4096 -ub 2048 -t 2` (`-c 8192` where stated) |
| QVAC Fabric, speech | official release b9257, and 6193b2e for the production row | MIT | `-np 4 -c 32768 -t 4`; production `-np 2 -c 16384 -t 4` |
| vLLM | 0.31.0 | Apache-2.0 | `--enforce-eager --max-num-seqs=16` for search; `--max-num-seqs=4` for speech |
| SGLang | 1.0.1, 999a6fa | Apache-2.0 | `--max-running-requests 16 --sleep-on-idle` |
| @qvac/asr-ggml | 0.20.0 | Apache-2.0 | Whisper called every 0.5 s |

### Models

| Model | Source and revision | License |
|---|---|---|
| Qwen3-Embedding-0.6B | `Qwen/Qwen3-Embedding-0.6B-GGUF` 370f27d | Apache-2.0 |
| Qwen3-Embedding-4B | `Qwen/Qwen3-Embedding-4B-GGUF` f460253; for vLLM and SGLang, `Qwen/Qwen3-Embedding-4B` 5cf2132 | Apache-2.0 |
| Qwen3-Embedding-8B | `Qwen/Qwen3-Embedding-8B-GGUF` 69d0e58 | Apache-2.0 |
| Qwen3-Reranker-0.6B, 4B, 8B | `Qwen/Qwen3-Reranker-*` e61197e, 22e6836, 77d193c, converted with Fabric; 0.6B Q8_0 from `ggml-org` a02f48b | Apache-2.0 |
| bge-reranker-v2-m3 | `BAAI/bge-reranker-v2-m3` 953dc6f, converted | Apache-2.0 |
| Voxtral Mini 4B Realtime 2602 | Mistral AI weights, converted with Fabric 6193b2e | Apache-2.0 |
| Qwen3-ASR 1.7B | Qwen weights, vLLM | Apache-2.0 |
| Whisper large-v3-turbo | `ggerganov/whisper.cpp` 5359861 | MIT |

SHA-256 of the files now in production:

| File | SHA-256 |
|---|---|
| Qwen3-Embedding-4B Q8_0 | `b60ae5ce2dd6a0b77f82cadf21def1f310a3e10cde380ad0081b07a9d416949d` |
| Qwen3-Reranker-4B Q8_0, Spanish instruction | `b3b113b71e3f652125b0c3d892b32e8c3f6a31c1b32bf937cf34d81f79db129d` |
| Voxtral Realtime Q8_0 | `41bbdbf1f16beca4f27cec9f4a70c110c4b9f3e5dbdb7133f5f3b7049e151708` |
| Voxtral Realtime audio encoder, F16 | `7b5561f395969b579b769361fcb525804ee643a10dc1d586a987c4f9b42e0480` |

### Data

No user text, query or voice was used.

- **Search:** OBDex (CC0), 9,340 trouble codes, one short document each. 370 questions with one correct document each: 300 in English, generated from the descriptions without code or title, and 70 in Spanish, written for this test.
- **Rerank candidates:** 16 per question, from BM25 merged with the vLLM embedding. The correct document is always among them, so the reranker tables measure ordering only.
- **Speech:** 60 read phrases in Latin American Spanish from FLEURS (`es_419`, test split, CC BY 4.0), 5 to 24 seconds long. *Road noise* adds synthetic road and engine noise at 5 dB SNR. Six silent or noise-only clips check for invented words; no engine produced any.

### Timing

- Servers were warmed up before timing, and phases ran separately. Search timings are three repetitions pooled; speech latency comes from the 60 phrases.
- In 3 of 180 sessions of the production run, the model closed the phrase before the end of the audio. Their text counts for WER, and they have no latency.
- Clients in the concurrency test repeat one embedding query plus one rerank of 16 passages.
- Power and VRAM were sampled every 0.25 s and matched to each phase. Searches per Wh count the power of the card only.
- WER ignores case, punctuation and accents.

## Limits

- 70 Spanish questions are few. Differences below about 0.05 are usually inside the noise.
- One correct document per question undercounts useful results. The candidates came from vLLM embeddings; every reranker got the same ones.
- FLEURS is read speech and the noise is synthetic. We have not measured recordings from inside a car.
- One card model, one workload with short passages, and default-like settings. A tuned vLLM, SGLang or Fabric could give other throughput figures.
- Speech compares models in different engines, because not every model runs in every engine.

### Runs we discarded or repeated

- A safety script stops the laboratory when the CPU reaches 90 °C. It stopped runs on 22, 26 and 27 December, mostly while SGLang or vLLM were starting. Except for Whisper, below, those phases were repeated, and no partial result is used.
- Whisper with two sessions was cut that way (54 of 60 sessions lost) and is left out.
- Two early Voxtral runs on vLLM failed for the same reason, before we limited the CPU of the container, and were repeated.
- One vLLM configuration of Qwen3-ASR showed 17.4 GB of VRAM for a reason we did not find. That figure is left out.

## Reproduce

Search servers in Fabric, as measured:

```
llama-server -m Qwen3-Embedding-4B-Q8_0.gguf --embedding --pooling last \
  -ngl 99 -np 4 -kvu -c 8192 -b 4096 -ub 2048 -t 2
llama-server -m qwen3-reranker-4b-q8_0-instr-es.gguf --reranking \
  -ngl 99 -np 4 -kvu -c 8192 -b 4096 -ub 2048 -t 2
```

Speech server, production settings:

```
llama-server -m voxtral-rt-4b-q8_0.gguf --mmproj mmproj-voxtral-rt-4b-f16.gguf \
  -ngl 99 -np 2 -c 16384 -t 4
```

Conversion and quantization, with the tools of Fabric 6193b2e:

```
python convert_hf_to_gguf.py <model> --outtype f16 --no-lazy
llama-quantize <f16.gguf> <q8_0.gguf> Q8_0
```

Every comparison table with a reference row is generated from the per-question and per-phrase result files. The summary, two-session, repeated-phrase and test tables were copied from those results. The results and the scripts are in this repository, except for the regression catalog.
