#!/usr/bin/env python3
"""Embeddings: vectors of the corpus and the questions (for cosine and recall), documents/s with passages in
batches of 16, and latency of one query.

    bench_embed.py --label vllm --kind vllm --url http://127.0.0.1:18003 --info '{"quant": "BF16"}'
"""
import argparse
import asyncio
import json
import time

import numpy as np

from common import RESULTS, Engine, cool, embed_query_text, load_jsonl, mark, meta, pct, save, session

BATCH = 16


async def embed_all(eng, s, texts):
    out = []
    for i in range(0, len(texts), BATCH):
        out.append(await eng.embed(s, texts[i:i + BATCH]))
    return np.vstack(out)


async def main(a):
    eng = Engine(a.kind, embed_url=a.url)
    corpus = [d["text"] for d in load_jsonl("corpus.jsonl")]
    queries = [embed_query_text(q["query"]) for q in load_jsonl("queries.jsonl")]
    frags = [d["text"] for d in load_jsonl("fragments.jsonl")]
    res = meta(a.label, {"kind": a.kind, "url": a.url, **json.loads(a.info)})
    async with session() as s:
        for i in range(10):  # warm-up
            await eng.embed(s, frags[i * BATCH:(i + 1) * BATCH])
            await eng.embed(s, [queries[i]])

        await cool()
        t0 = time.time()
        vc = await embed_all(eng, s, corpus)
        vq = await embed_all(eng, s, queries)
        mark(a.label, "embed-corpus", t0, time.time())
        (RESULTS / "vec").mkdir(parents=True, exist_ok=True)
        np.save(RESULTS / "vec" / f"{a.label}-corpus.npy", vc)
        np.save(RESULTS / "vec" / f"{a.label}-queries.npy", vq)
        res["dim"] = int(vc.shape[1])

        rates = []
        for rep in range(3):
            await cool()
            t0 = time.time()
            await embed_all(eng, s, frags)
            t1 = time.time()
            mark(a.label, f"embed-throughput-{rep}", t0, t1)
            rates.append(len(frags) / (t1 - t0))
        res["docs_per_s"] = rates
        res["throughput_docs"] = len(frags)

        lat = []
        for rep in range(3):
            await cool()
            xs = []
            t0 = time.time()
            for q in queries[rep * 50:(rep + 1) * 50]:
                u = time.perf_counter()
                await eng.embed(s, [q])
                xs.append((time.perf_counter() - u) * 1000)
            mark(a.label, f"embed-latency-{rep}", t0, time.time())
            lat.append({"p50_ms": pct(xs, 50), "p95_ms": pct(xs, 95), "raw_ms": xs})
        res["query_latency"] = lat
    save(f"embed-{a.label}.json", res)
    print(f"{a.label}: {np.mean(rates):.0f} docs/s, query p50 {np.mean([l['p50_ms'] for l in lat]):.1f} ms")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--kind", required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--info", default="{}")
    asyncio.run(main(p.parse_args()))
