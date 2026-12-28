# What we checked after cleaning up the scripts

27 December 2026 (UTC-3), on the card of the report. Image and container names were changed to those already on our machine.

| Check | Result |
|---|---|
| `analysis/compare.py` on `results/` | same `comparisons.json` and `tables.md`, byte for byte, as with the original raw data |
| `analysis/reduce.py` on the original raw data, then `compare.py` | same `comparisons.json`, byte for byte |
| `speech/prepare_clips.py` | the 60 clips are identical, sample by sample, to the ones we measured |
| `search/make_dataset.py` | the three files of `data/search` that it writes, byte for byte |
| `search/run.sh`, embeddings: 0.6B Q8_0 in Fabric | recall@10 0.6405, the same; 154 documents/s against 153; query p50 8.9 ms against 8.8 |
| `search/run.sh`, reranker: 0.6B Q8_0 in Fabric | NDCG@10 0.6249, the same; Pearson of the scores 1.0; p50 142 ms against 141 |
| `speech/serve.sh`, `gateway.mjs` and `bench_live.py`: 6 phrases each | see below |

| Speech, 6 phrases without noise | Same text as published | Final text, median (s): now / published |
|---|---|---|
| Voxtral Q8_0, Fabric b9257, temperature 0 | 6 of 6 | 0.165 / 0.166 |
| Voxtral, vLLM | 6 of 6 | 0.898 / 0.907 |
| Qwen3-ASR, vLLM | 6 of 6 | 0.318 / 0.314 |
| Whisper large-v3-turbo F16 | 6 of 6 | 0.303 / 0.291 |

The build of Fabric from source (`speech/serve.sh fabric-src`) also ran: 4 sessions with road noise, two at a time.

## Not run after the cleanup

- `search/build-fabric.sh`, both `get-models.sh` and the Docker images. We used the binaries, models and images we had.
- `search/sglang.Dockerfile`: a new file. We measured SGLang on another base image, named in that file.
- The vLLM and SGLang modes of `search/serve.sh`, `bench_conc.py`, `bench_power.py`, `bench_pipeline.py`,
  `make_pools.py` and `make_gguf_instruction.py`.
- `speech/run.sh` as a whole. We ran its parts by hand, on fewer phrases.
- `tools/thermal-guard.sh`. We used our own version.
