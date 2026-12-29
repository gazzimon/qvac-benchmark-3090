# QVAC Fabric and QVAC Grid on one RTX 3090

We measured [QVAC Fabric](https://github.com/tetherto/qvac-fabric) and [QVAC Grid](https://github.com/tetherto/qvac-grid)
against other engines on one NVIDIA RTX 3090, from 22 to 29 December 2026.

| Report | Engines | |
|---|---|---|
| Embeddings, rerankers and live speech | Fabric, vLLM, SGLang | [read](report/report.md) · [PDF](report/report.pdf) |
| Chat with Qwen4-35B-A3B | Fabric, Grid, QEngine, vLLM, SGLang | [read](models/qwen4-35b-a3b/report/report.md) · [PDF](models/qwen4-35b-a3b/report/report.pdf) |

## Embeddings, rerankers and speech

| Question | Answer |
|---|---|
| Does quality depend on the engine? | No. With the same model at 16 bits, the engines gave equivalent results. |
| What does Q8_0 cost against F16? | Nothing we could measure in the 4B embedding, the 4B and 8B rerankers, or Voxtral. |
| Where is Fabric fastest? | One embedding query (4B: 21 ms, against 26 in SGLang and 39 in vLLM) and the final text in live speech (Voxtral: 0.20 s, against 0.91 s in vLLM). |
| Where is Fabric slowest? | Reranking. With the 4B, one request takes 532 ms, against 369 in vLLM. |
| What improved quality the most without a bigger model? | The rerank instruction: NDCG@10 of the 4B went from 0.588 to 0.705. |

## Chat with Qwen4-35B-A3B

| Question | Answer |
|---|---|
| Which engine is ahead? | QEngine: 233 to 250 tokens/s in one conversation, against 112–113 in Fabric and 104 in Grid. |
| Does Grid run on this card? | Yes, after a port and two fixes. With four conversations it wrote 296 tokens/s in total. |
| What makes Fabric faster? | `-ub 2048` reads a 16,384-token prompt 39 % faster. |

One card and one workload do not make a general ranking of engines. The reports have the conditions and limits.

## What is here

| Folder | Contents |
|---|---|
| [`report/`](report/report.md) | the report on embeddings, rerankers and speech |
| [`results/`](results/README.md) | the measurements |
| [`models/`](models/qwen4-35b-a3b/README.md) | report, recipes and results for the chat model Qwen4-35B-A3B |
| `data/` | the search texts and questions, and the list of speech clips |
| [`scripts/`](scripts/README.md) | how to check the numbers and measure again |

To recompute every comparison from the measurements, without a GPU:

```
pip install numpy
python3 scripts/compare.py
```

## Licenses

The code is under [Apache-2.0](LICENSE). The search texts come from [OBDex](https://github.com/foerbsnavi/OBDex) (CC0);
the 70 Spanish questions are ours. The speech texts come from
[FLEURS](https://huggingface.co/datasets/google/fleurs) by Google (Conneau et al., 2022; `es_419`, test split,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Its audio is not included; in the noise condition we added
synthetic noise to it. The two chat templates (`.jinja`) are adapted from Qwen (Apache-2.0). No user data was used.
