#!/usr/bin/env python3
"""Whole search: per question, the 16 best of the hybrid search (BM25 + cosine, merged by reciprocal rank)
with the vectors of each embedding model; then the reranker on :18004 orders those 16.

Unlike bench_rerank.py, the correct document is NOT forced in: if the search does not bring it into the
16, the question scores 0. This measures what a larger embedding gains.

The score of each (question, code) pair is stored in pair-scores-<reranker>.json and reused: the score of
a pair does not depend on the other documents.

    bench_pipeline.py --reranker fabric-4b-es --embeds fabric-f16,fabric-emb4b-f16,fabric-emb8b-f16
"""
import argparse
import asyncio
import json
import math
import re
import time
from collections import Counter

import numpy as np

from common import DATA, RESULTS, Engine, cool, load_jsonl, mark, meta, save, session

K, RRF_K, DEPTH = 16, 60, 100


def build_bm25(corpus):
    tok = lambda t: re.findall(r"[a-z0-9áéíóúñü]+", t.lower())
    docs_t = [tok(d["text"]) for d in corpus]
    df = Counter(w for d in docs_t for w in set(d))
    N = len(docs_t)
    avgdl = sum(map(len, docs_t)) / N
    idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
    tfs = [Counter(d) for d in docs_t]
    lens = np.array([len(d) for d in docs_t])

    def bm25(q, k1=1.2, b=0.75):
        sc = np.zeros(N)
        for w in set(tok(q)):
            if w not in idf:
                continue
            tf = np.array([t.get(w, 0) for t in tfs], dtype=float)
            sc += idf[w] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens / avgdl))
        return sc
    return bm25


def ndcg10(rank):
    return 1 / math.log2(rank + 2) if rank is not None and rank < 10 else 0.0


async def main(a):
    corpus = load_jsonl("corpus.jsonl")
    queries = load_jsonl("queries.jsonl")
    ids = [d["id"] for d in corpus]
    text = {d["id"]: d["text"] for d in corpus}
    bm25 = build_bm25(corpus)
    lex = [np.argsort(-bm25(q["query"]))[:DEPTH] for q in queries]

    cache_f = RESULTS / f"pair-scores-{a.reranker}.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    if a.seed_from and not cache:
        # Scores already measured by bench_rerank.py (50 candidates per question, same pairs).
        prev = json.loads((RESULTS / f"rerank-{a.seed_from}.json").read_text())
        pools = json.loads((DATA / "pools.json").read_text())
        for qid, sc in prev["scores"].items():
            for did, v in zip(pools[qid], sc):
                cache[f"{qid}|{did}"] = v
        print(f"starting with {len(cache)} pairs from rerank-{a.seed_from}.json")

    cands = {}
    for e in a.embeds.split(","):
        vc = np.load(RESULTS / "vec" / f"{e}-corpus.npy")
        vq = np.load(RESULTS / "vec" / f"{e}-queries.npy")
        out = {}
        for qi, q in enumerate(queries):
            sem = np.argsort(-(vc @ vq[qi]))[:DEPTH]
            fused = Counter()
            for r in (lex[qi], sem):
                for rank, i in enumerate(r):
                    fused[i] += 1 / (RRF_K + rank + 1)
            out[q["qid"]] = {"hybrid": [ids[i] for i, _ in fused.most_common(K)],
                             "dense": [ids[i] for i in sem[:K]]}
        cands[e] = out

    todo = sorted({(q["qid"], d) for e in cands for q in queries for d in cands[e][q["qid"]]["hybrid"]
                   if f"{q['qid']}|{d}" not in cache})
    print(f"pairs to score: {len(todo)}")
    eng = Engine(a.kind, rerank_url=a.url, instr="es")
    qtext = {q["qid"]: q["query"] for q in queries}
    by_q = {}
    for qid, d in todo:
        by_q.setdefault(qid, []).append(d)
    async with session() as s:
        t0 = time.time()
        for n, (qid, docs) in enumerate(by_q.items()):
            if n % 40 == 0:
                if n:
                    mark(a.reranker, "pipeline-rerank", t0, time.time())
                    cache_f.write_text(json.dumps(cache))
                await cool()
                t0 = time.time()
            sc = await eng.rerank(s, qtext[qid], [text[d] for d in docs])
            for d, v in zip(docs, sc):
                cache[f"{qid}|{d}"] = v
        mark(a.reranker, "pipeline-rerank", t0, time.time())
    cache_f.write_text(json.dumps(cache))

    res = meta(f"pipeline-{a.reranker}", {"reranker": a.reranker, "k": K, "embeds": {}})
    for e, out in cands.items():
        m = {lg: {"recall_dense": [], "recall_hybrid": [], "ndcg_hybrid": [], "ndcg_rerank": []} for lg in ("en", "es")}
        for q in queries:
            c = out[q["qid"]]
            mm = m[q["lang"]]
            mm["recall_dense"].append(q["gold"] in c["dense"])
            hy = c["hybrid"]
            mm["recall_hybrid"].append(q["gold"] in hy)
            mm["ndcg_hybrid"].append(ndcg10(hy.index(q["gold"]) if q["gold"] in hy else None))
            order = sorted(hy, key=lambda d: -cache[f"{q['qid']}|{d}"])
            mm["ndcg_rerank"].append(ndcg10(order.index(q["gold"]) if q["gold"] in order else None))
        r = {}
        for key in ("recall_dense", "recall_hybrid", "ndcg_hybrid", "ndcg_rerank"):
            r[key] = float(np.mean(m["en"][key] + m["es"][key]))
            for lg in ("en", "es"):
                r[f"{key}_{lg}"] = float(np.mean(m[lg][key]))
        res["embeds"][e] = r
        print(f"{e:22s} recall@16 dense {r['recall_dense']:.3f} hybrid {r['recall_hybrid']:.3f} · "
              f"NDCG@10 without reranker {r['ndcg_hybrid']:.3f} with reranker {r['ndcg_rerank']:.3f} (es {r['ndcg_rerank_es']:.3f})")
    save(f"pipeline-{a.reranker}.json", res)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reranker", required=True, help="label of the reranker on :18004")
    p.add_argument("--kind", default="llama")
    p.add_argument("--url", default="http://127.0.0.1:18004")
    p.add_argument("--embeds", required=True, help="labels of vec/<label>-corpus.npy, separated by commas")
    p.add_argument("--seed-from", default="", help="label of a rerank-<label>.json with the same pairs")
    asyncio.run(main(p.parse_args()))
