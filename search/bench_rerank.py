#!/usr/bin/env python3
"""Reranking: scores of the 50 candidates of each question (the 16 used in the report come from there: the
score of a pair does not depend on the other documents), and latency of one request with 16, 20 and 50
passages of about 700 characters.

    bench_rerank.py --label vllm-es --kind vllm --url http://127.0.0.1:18004 --instr es
"""
import argparse
import asyncio
import json
import random
import time

from common import DATA, Engine, cool, load_jsonl, mark, meta, pct, save, session


async def main(a):
    eng = Engine(a.kind, rerank_url=a.url, instr=a.instr)
    corpus = {d["id"]: d["text"] for d in load_jsonl("corpus.jsonl")}
    queries = load_jsonl("queries.jsonl")
    frags = [d["text"] for d in load_jsonl("fragments.jsonl")]
    pools = json.loads((DATA / "pools.json").read_text())
    res = meta(a.label, {"kind": a.kind, "url": a.url, "instr": a.instr, **json.loads(a.info)})
    rnd = random.Random(7)
    async with session() as s:
        for i in range(5):  # warm-up
            await eng.rerank(s, queries[i]["query"], rnd.sample(frags, 16))

        scores, t_busy = {}, 0.0
        for k, q in enumerate(queries):
            if k % 40 == 0:
                if k:
                    mark(a.label, "rerank-quality", t0, time.time())
                await cool()
                t0 = time.time()
            ids = pools[q["qid"]]
            scores[q["qid"]] = await eng.rerank(s, q["query"], [corpus[i] for i in ids])
        mark(a.label, "rerank-quality", t0, time.time())
        res["scores"] = scores

        lat = {}
        for n in (16, 20, 50):
            lat[n] = []
            for rep in range(3):
                await cool()
                xs, t0 = [], time.time()
                for q in queries[rep * 30:(rep + 1) * 30]:
                    docs = rnd.sample(frags, n)
                    u = time.perf_counter()
                    await eng.rerank(s, q["query"], docs)
                    xs.append((time.perf_counter() - u) * 1000)
                mark(a.label, f"rerank-latency-{n}-{rep}", t0, time.time())
                lat[n].append({"p50_ms": pct(xs, 50), "p95_ms": pct(xs, 95), "raw_ms": xs})
        res["latency"] = lat
    save(f"rerank-{a.label}.json", res)
    print(a.label, {n: round(sum(r["p50_ms"] for r in v) / 3, 1) for n, v in lat.items()}, "ms p50")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--kind", required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--instr", default="es")
    p.add_argument("--info", default="{}")
    asyncio.run(main(p.parse_args()))
