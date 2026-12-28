"""One adapter per engine, plus timing, phase marks and results. Used by every bench_*.py."""
import asyncio
import json
import os
import time
from pathlib import Path

import aiohttp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/search"
RESULTS = Path(os.environ.get("BENCH_OUT", ROOT / "runs/search"))
TIMEOUT = aiohttp.ClientTimeout(total=60)

# Task instructions. They are part of what was measured, so they stay in Spanish.
# "Given an automotive or OBD diagnostic query, find the fragment that answers it"
EMBED_INSTR = "Dada una consulta de diagnóstico automotriz u OBD, encontrá el fragmento que la responde"
# "Given an automotive or OBD diagnostic query, judge whether the document has the fact that answers it"
RERANK_INSTR_ES = "Dada una consulta de diagnóstico automotriz u OBD, juzgá si el documento trae el dato que la responde"
# The default in the Qwen3 GGUF template and in SGLang.
RERANK_INSTR_EN = "Given a web search query, retrieve relevant passages that answer the query"
PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
          'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
FRAGMENT_CHARS = 1500


def load_jsonl(name):
    return [json.loads(l) for l in open(DATA / name, encoding="utf-8")]


def embed_query_text(q):
    return f"Instruct: {EMBED_INSTR}\nQuery:{q}"


def normalise(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


class Engine:
    """kind: vllm | sglang | llama (llama-server: QVAC Fabric). instr: es | en (reranking only)."""

    def __init__(self, kind, embed_url=None, rerank_url=None, instr="es"):
        self.kind, self.embed_url, self.rerank_url, self.instr = kind, embed_url, rerank_url, instr

    async def embed(self, session, texts):
        async with session.post(f"{self.embed_url}/v1/embeddings", json={"model": "embed", "input": texts}) as r:
            body = await r.text()
            if r.status != 200:
                raise RuntimeError(f"embed HTTP {r.status}: {body[:300]}")
        data = sorted(json.loads(body)["data"], key=lambda d: d["index"])
        if len(data) != len(texts):
            raise RuntimeError(f"embed: {len(data)} vectors for {len(texts)} texts")
        return normalise([d["embedding"] for d in data])

    async def rerank(self, session, query, docs):
        """One score per document, in the order of `docs`."""
        docs = [d[:FRAGMENT_CHARS] for d in docs]
        instr = RERANK_INSTR_ES if self.instr == "es" else RERANK_INSTR_EN
        if self.kind == "vllm":
            payload = {"model": "rerank",
                       "text_1": f"{PREFIX}<Instruct>: {instr}\n<Query>: {query}\n",
                       "text_2": [f"<Document>: {d}{SUFFIX}" for d in docs]}
            url = f"{self.rerank_url}/score"
        elif self.kind == "sglang":
            payload = {"model": "rerank", "query": query, "documents": docs, "instruct": instr, "return_documents": False}
            url = f"{self.rerank_url}/v1/rerank"
        else:  # llama-server takes the instruction from the GGUF template (make_gguf_instruction.py)
            payload = {"model": "rerank", "query": query, "documents": docs, "top_n": len(docs)}
            url = f"{self.rerank_url}/v1/rerank"
        async with session.post(url, json=payload) as r:
            body = await r.text()
            if r.status != 200:
                raise RuntimeError(f"rerank HTTP {r.status}: {body[:300]}")
        j = json.loads(body)
        items = j if isinstance(j, list) else (j.get("data") or j.get("results") or [])
        out = [None] * len(docs)
        for it in items:
            out[it["index"]] = float(it.get("score", it.get("relevance_score")))
        if any(s is None for s in out):
            raise RuntimeError(f"rerank: {sum(s is None for s in out)} of {len(docs)} scores missing")
        return out


# Optional: the CSV written by tools/thermal-guard.sh. With it, the client waits between measurements
# (never inside one) until the CPU is at COOL_TO °C or less, for 10 minutes at most.
TEMP_CSV = os.environ.get("BENCH_TEMP_CSV")
COOL_TO = 78


def cpu_temp():
    try:
        with open(TEMP_CSV, "rb") as f:
            f.seek(-200, 2)
            return int(f.read().decode().strip().splitlines()[-1].split(",")[1])
    except Exception:
        return None


async def cool():
    t0 = time.time()
    while (t := cpu_temp()) is not None and t > COOL_TO and time.time() - t0 < 600:
        await asyncio.sleep(5)
    if time.time() - t0 > 5:
        print(f"  (cooled down for {time.time() - t0:.0f} s)", flush=True)


def session():
    # keepalive_timeout=3: llama-server closes idle connections after 5 s, and reusing one at that moment
    # raises ServerDisconnectedError. The client closes them first.
    return aiohttp.ClientSession(timeout=TIMEOUT, connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=3))


def pct(xs, p):
    return float(np.percentile(np.asarray(xs, dtype=float), p)) if len(xs) else None


def mark(label, phase, t0, t1, **extra):
    """Phase mark: matches the nvidia-smi samples (VRAM, W) with each measurement."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "phases.jsonl", "a") as f:
        f.write(json.dumps({"engine": label, "phase": phase, "t0": t0, "t1": t1, **extra}) + "\n")


def meta(label, args):
    return {"engine": label, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **args}


def save(name, obj):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1))
