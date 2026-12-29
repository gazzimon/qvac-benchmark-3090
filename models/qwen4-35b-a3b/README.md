# Qwen4-35B-A3B on one RTX 3090

Recipes to run the same model in four engines, with the settings we measured.

| Engine | Recipe | Weights | Context pool | Vision | Drafter |
|---|---|---|---|---|---|
| QVAC Fabric b9257 | [compose](qvac-fabric/compose.yml) · [lab notes](qvac-fabric/LAB-NOTES.md) | UD-IQ4_XS, 32.0 GB | 98,304 | yes | none |
| QEngine 1.7.3 (reference) | [compose](qengine/compose.yml) | INT4 + INT8, 45.9 GB | 262,144 | yes | DFlash2 |
| vLLM 0.31.0 | [compose](vllm/compose.yml) · [patches](vllm/patches) | W4A16 + FP8 table, 45.6 GB | 82,830 | off | none |
| SGLang 1.0.1 | [compose](sglang/compose.yml) · [patches](sglang/patches) | same as vLLM | 20,000 | off | none |

Fabric and QEngine run without code changes. vLLM and SGLang need the patches: their kernels for the FP8 n-gram
table do not compile on this generation of cards.

The compose files hold the options we ran, but we started the containers with a script. We checked that Docker accepts
these files; we have not started the servers from them.

## Results

Same card at 380 W, same requests, 28 December 2026.

| | QEngine | QEngine, 4 GB archive | QVAC Fabric | vLLM | SGLang |
|---|---|---|---|---|---|
| Correct without reasoning, of 225 | 217 | 214 | 193 | 201 | 206 |
| Correct with reasoning, of 225 | 219 | 216 | 212 | 211 | 213 |
| One conversation, tokens/s | 233–243 | 247–250 | 112–113 | 101 | 73–75 |
| Four for 10 minutes, tokens/s in total | 208 | 521 | 207 | 262 | 226 |
| First word, new prompt of 9,500 tokens | 0.88 s | 1.04 s | 2.74 s | 1.58 s | 5.72 s |
| First word, 50,000 tokens | 5.0 s | 5.4 s | 14.2 s | 8.5 s | did not run |

The Fabric column uses its default blocks of 512 tokens. The recipe uses 2,048, which reads faster: see the [lab notes](qvac-fabric/LAB-NOTES.md), section 9.
vLLM and SGLang run without vision and always miss the photo question, 3 of the 225. We compare each engine together with its weights, not the engine alone.

## Weights

| Repository | Revision | License |
|---|---|---|
| `unsloth/Qwen4-35B-A3B-GGUF` | `3260a77` | Apache-2.0 |
| `bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine` | `4e16578` | not stated in its model card |
| `chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE` | `f4322b8` | Apache-2.0 |
| `Qwen/Qwen4-35B-A3B` (only the original output layer) | `c93e56b` | Apache-2.0 |

SHA-256 of the Fabric files:

```
9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e  mmproj-BF16.gguf
```

## How we measure

- **Speed:** prompts of about 9,100 tokens, 9,010 of them already in the cache, up to 400 new tokens, with 1 and 4
  conversations. "New prompt" has nothing in the cache. The first pass after a start reads the prompts for the first time and is much slower, so it does
  not count.
- **Quality:** 75 car-diagnosis questions with tools, three rounds, scored by fixed rules. The prompts belong to an
  application and are not published.
- **Prompt order:** QEngine sorts the tools and their JSON keys. We send the same order to every engine.

The idea of one folder per engine with an annotated compose file comes from
[club-3090](https://github.com/noonghunna/club-3090). The recipes here are our own.
