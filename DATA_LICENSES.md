# Licenses of the data, models and engines

The code of this repository is under Apache-2.0 (`LICENSE`). The data and the third-party files keep their own terms.

| What | Where here | Source | License |
|---|---|---|---|
| Trouble-code texts and the English questions made from them | `data/search/corpus.jsonl`, `fragments.jsonl`, `queries.jsonl` | [OBDex](https://github.com/foerbsnavi/OBDex) | CC0 1.0 |
| 70 Spanish questions | `data/search/queries.jsonl`, `search/make_dataset.py` | written for this test | Apache-2.0, as the code |
| Reference texts of 60 phrases, and what each engine transcribed | `data/speech/fleurs-60.jsonl`, `results/speech/` | [FLEURS](https://huggingface.co/datasets/google/fleurs), `es_419`, test split, by Google | CC BY 4.0 |
| Chat templates, adapted | `search/sglang-qwen3-reranker.jinja`, `speech/qwen3_asr_continue.jinja` | Qwen3-Reranker and Qwen3-ASR | Apache-2.0 |

FLEURS: Conneau et al., *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech*, 2022. The audio
is not in this repository; `speech/prepare_clips.py` downloads it. We changed the audio in the noise condition by
adding synthetic noise, and added silence around every phrase.

Models and engines are not included. The scripts download them from their authors:

| Model or engine | License |
|---|---|
| QVAC Fabric | MIT |
| vLLM, SGLang, @qvac/asr-ggml | Apache-2.0 |
| Qwen3-Embedding, Qwen3-Reranker, Qwen3-ASR, bge-reranker-v2-m3, Voxtral Mini 4B Realtime | Apache-2.0 |
| Whisper large-v3-turbo (ggml) | MIT |
