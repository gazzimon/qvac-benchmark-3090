#!/usr/bin/env python3
"""VRAM and W of the card: 20 s idle with both models loaded, then 60 s with 8 clients (one embedding query +
one rerank of 16 passages each). tools/gpu-sampler.sh takes the samples; this only marks the phases.

    bench_power.py --label vllm --kind vllm
"""
import argparse
import asyncio
import random
import time

from bench_conc import client
from common import Engine, cool, load_jsonl, mark, session


async def main(a):
    eng = Engine(a.kind, embed_url="http://127.0.0.1:18003", rerank_url="http://127.0.0.1:18004", instr="es")
    queries = load_jsonl("queries.jsonl")
    frags = [d["text"] for d in load_jsonl("fragments.jsonl")]
    await cool()
    t0 = time.time()
    await asyncio.sleep(20)
    mark(a.label, "idle", t0, time.time())
    async with session() as s:
        out, rnd, t0 = [], random.Random(1), time.time()

        async def worker(seed):
            r = random.Random(seed)
            while time.time() - t0 < 60:
                await client(eng, s, r, queries, frags, 1, out)

        await asyncio.gather(*[worker(rnd.random()) for _ in range(8)])
        mark(a.label, "conc-8-power", t0, time.time(), clients=8)
    print(f"{a.label}: {len(out)} searches in 60 s with 8 clients, errors {sum(1 for r in out if r['error'])}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--kind", required=True)
    asyncio.run(main(p.parse_args()))
