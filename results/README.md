# Results

`scripts/compare.py` reads these files; its lists `EMB`, `RER` and `STT` say what each label is and which labels are
compared. Files that no list names are extra runs (for example `conc-fabric-np16`, cited in the report's text).

| File | One per | Contents |
|---|---|---|
| `comparisons.json` | comparison | every number of the report's tables, with its interval and sample size |
| `search/embed-<label>.json` | embedding server | documents/s, three repetitions; latency of each single query (`raw_ms`) |
| `search/embeddings/<label>.json` | embedding server | per question of `data/search/queries.jsonl`: `rank` of the correct document (0 is first) and the 100 closest documents, as line numbers of `corpus.jsonl` |
| `search/vector-agreement.json` | pair of servers | cosine between their vectors: mean, minimum and count |
| `search/rerank-<label>.json` | reranker | score of the 50 candidates of each question, in the order of `data/search/pools.json`; latency with 16, 20 and 50 passages |
| `search/conc-<label>.json` | embeddings + reranker | every request with 1 to 32 clients |
| `search/pair-scores-<label>.json` | reranker | score of each `question\|code` pair, for the whole-search table |
| `speech/<label>-<condition>.jsonl` | speech configuration | per phrase: reference, final text (`hyp`), latencies, and every text shown (`events`: seconds from the start of the phrase, text) |
| `speech/repeated-phrase.jsonl` | attempt | the phrase that Voxtral cuts short, repeated at temperature 0.8 (default) and 0 |
| `gpu/*.csv.gz` | sample, every 0.25 s | epoch time, VRAM (MiB), W, utilization (%), °C |
| `gpu/*-phases.jsonl` | measured phase | start and end, to match with the samples |

Speech conditions: `clean`; `road5`, synthetic road noise at 5 dB SNR; `conc2`, two sessions at once; `silence`, six
clips without speech; `long`, phrases joined up to 40 and 80 seconds. `early` marks a phrase that the model closed
before the audio ended: its text counts, but it has no latency. `error` marks a failed session.
