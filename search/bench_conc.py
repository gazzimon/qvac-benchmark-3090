#!/usr/bin/env python3
"""Concurrency: each client repeats one search: one embedding query, then one rerank of 16 passages.
Three repetitions per number of clients.

    bench_conc.py --label fabric-4b-np4 --kind llama --embed-url ... --rerank-url ... --levels 1,2,4,8
"""
import argparse
import asyncio
import json
import random
import time

from common import Engine, cool, embed_query_text, load_jsonl, mark, meta, pct, save, session

LEVELS = (1, 4, 8, 16, 32)


async def client(eng, s, rnd, queries, frags, iters, out):
    for _ in range(iters):
        q = rnd.choice(queries)["query"]
        docs = rnd.sample(frags, 16)
        rec = {"embed_ms": None, "rerank_ms": None, "error": None}
        t = time.perf_counter()
        try:
            await eng.embed(s, [embed_query_text(q)])
            u = time.perf_counter()
            rec["embed_ms"] = (u - t) * 1000
            await eng.rerank(s, q, docs)
            rec["rerank_ms"] = (time.perf_counter() - u) * 1000
            rec["total_ms"] = (time.perf_counter() - t) * 1000
        except Exception as e:  # counted, with the exact message
            rec["error"] = f"{type(e).__name__}: {e}"[:400]
        out.append(rec)


async def level(eng, s, n, queries, frags, seed):
    iters = max(4, 64 // n)
    out, rnd = [], random.Random(seed)
    t0 = time.time()
    await asyncio.gather(*[client(eng, s, random.Random(rnd.random()), queries, frags, iters, out) for _ in range(n)])
    wall = time.time() - t0
    ok = [r for r in out if not r["error"]]
    e, rr = [r["embed_ms"] for r in ok], [r["rerank_ms"] for r in ok]
    return t0, t0 + wall, {
        "clients": n, "requests": len(out), "errors": len(out) - len(ok), "wall_s": wall,
        "research_per_s": len(ok) / wall,
        "embed_p50_ms": pct(e, 50), "embed_p95_ms": pct(e, 95),
        "rerank_p50_ms": pct(rr, 50), "rerank_p95_ms": pct(rr, 95),
        "error_messages": sorted({r["error"] for r in out if r["error"]})[:5],
        "raw": out,
    }


async def main(a):
    eng = Engine(a.kind, embed_url=a.embed_url, rerank_url=a.rerank_url, instr="es")
    queries = load_jsonl("queries.jsonl")
    frags = [d["text"] for d in load_jsonl("fragments.jsonl")]
    res = meta(a.label, {"kind": a.kind, **json.loads(a.info)})
    res["levels"] = []
    async with session() as s:
        await level(eng, s, 4, queries, frags, 0)  # warm-up
        for n in (tuple(int(x) for x in a.levels.split(",")) if a.levels else LEVELS):
            for rep in range(3):
                await cool()
                t0, t1, r = await level(eng, s, n, queries, frags, 100 * n + rep)
                r["rep"] = rep
                mark(a.label, f"conc-{n}-{rep}", t0, t1, clients=n)
                res["levels"].append(r)
                print(f"{a.label} {n:2d} clients rep {rep}: emb p95 {r['embed_p95_ms'] or 0:.0f} ms, "
                      f"rerank p95 {r['rerank_p95_ms'] or 0:.0f} ms, {r['research_per_s']:.1f}/s, errors {r['errors']}",
                      flush=True)
    save(f"conc-{a.label}.json", res)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--kind", required=True)
    p.add_argument("--embed-url", required=True)
    p.add_argument("--rerank-url", required=True)
    p.add_argument("--info", default="{}")
    p.add_argument("--levels", default="", help="e.g. 1,2,4,8 (default 1,4,8,16,32)")
    asyncio.run(main(p.parse_args()))
