# QVAC Fabric on one RTX 3090

Benchmark of [QVAC Fabric](https://github.com/tetherto/qvac-fabric) against vLLM and SGLang on a single NVIDIA RTX 3090:
embeddings, rerankers and live speech to text. It compares models, engines and quantizations, one change at a time,
with the data and the scripts to check every number. Measured from 22 to 27 December 2026.

**Read the report:** [report/report.md](report/report.md) · [PDF](report/report.pdf)

## Main results

| Question | Answer |
|---|---|
| Does quality depend on the engine? | No. With the same model at 16 bits, the engines gave equivalent results. |
| What does Q8_0 cost against F16? | Nothing we could measure in the 4B embedding, the 4B and 8B rerankers, or Voxtral. |
| Where is Fabric fastest? | One embedding query (4B: 21 ms, against 26 in SGLang and 39 in vLLM) and the final text in live speech (Voxtral: 0.20 s, against 0.91 s in vLLM). |
| Where is Fabric slowest? | Reranking. With the 4B, one request takes 532 ms, against 369 in vLLM, and vLLM completes 1.6 times as many searches per second with 8 clients. |
| What changed quality the most without a bigger model? | The rerank instruction: NDCG@10 of the 4B went from 0.588 to 0.705. |

The intervals, conditions and limits are in the report. One card, one workload and 370 questions do not make a general
ranking of engines.

## Layout

| Folder | Contents |
|---|---|
| `report/` | the report, its figures, and `comparisons.json` with every number, interval and sample size |
| `results/` | results per question, per phrase and per request, and the GPU samples of the measured phases |
| `data/` | the search corpus, questions and candidates; the names and texts of the 60 speech clips |
| `analysis/` | from results to report |
| `search/` | servers and measurements for embeddings and rerankers |
| `speech/` | servers, gateway and client for live speech |
| `tools/` | GPU sampler and an optional thermal guard |

## Check the numbers (no GPU, about a minute)

```
pip install numpy matplotlib
python3 analysis/compare.py        # results/ -> report/comparisons.json and tables.md
python3 analysis/build_report.py   # + template -> report.md, HTML and PDF (the PDF needs google-chrome)
git diff --stat report/            # comparisons.json, tables.md and report.md should not change
```

The bootstrap has a fixed seed. Another numpy version can change the last decimals.

## Measure again

You need Linux, Docker with the NVIDIA runtime, a card with 24 GB, and roughly 140 GB of disk for all the search models.

```
pip install -r requirements.txt
export GPU=0 FABRIC_SRC=~/qvac-fabric GGUF_DIR=~/gguf HF_DIR=~/hf FABRIC_BIN=~/qvac-fabric/build-cuda/bin
search/build-fabric.sh "$FABRIC_SRC"                      # 35 minutes with 2 cores
search/get-models.sh
docker build -t bench-sglang -f search/sglang.Dockerfile .
tools/gpu-sampler.sh runs/gpu-samples.csv &
search/run.sh '^embed-fabric'                             # one group; without an argument, everything
DRY=1 search/run.sh                                       # only prints the plan
```

Speech also needs Node 22 or later:

```
export FABRIC_B9257=~/fabric-b9257
speech/get-models.sh
docker build -t bench-vllm-audio - < speech/vllm-audio.Dockerfile
docker build -t bench-whisper speech/whisper
(cd speech && npm install); python3 speech/prepare_clips.py
speech/run.sh '^fabvox-q8-t0$'
```

Then compare your results the same way:

```
python3 analysis/reduce.py runs my-results
python3 analysis/compare.py --root my-results --out my-results
```

Comparisons that lack one of their configurations are skipped and listed as not measured.

## What to know about this repository

- **The scripts are a cleaned-up version of the ones we ran.** We translated them, removed our machine's paths and
  joined several run scripts into `search/run.sh` and `speech/run.sh`. The measuring logic is the same. What we checked
  after the cleanup is in [CHECKS.md](CHECKS.md).
- **Small differences from the published runs.** For the 0.6B models and for bge, we measured quality and
  single-request latency with the embedding and reranker servers loaded together; `search/run.sh` loads one at a time.
  The VRAM of those rows will be lower.
- **The speech client ran on a second computer** on the same local network, through an SSH tunnel. The gateway ran next
  to the client. Latencies include that network.
- **The gateway** (`speech/gateway.mjs`) keeps the engine side of the WebSocket proxy of our application, without its
  accounts and limits.
- **Vectors are reduced.** The original embeddings take 778 MB. Here there is, per question, the rank of the correct
  document and the top 100, plus the cosines between configurations.
- **The rerank and embedding instructions are in Spanish** because that is what we measured. `search/common.py` has the
  English translation.
- **The regression catalog** that the report describes is not included. It is tied to our application.
- **No user data.** No text, question or recording of a user was used.

## License

Code: Apache-2.0. Data: see [DATA_LICENSES.md](DATA_LICENSES.md).
