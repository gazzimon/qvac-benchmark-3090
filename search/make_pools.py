#!/usr/bin/env python3
"""Rerank candidates: per question, the top 50 of the hybrid search (BM25 + cosine with the vLLM vectors,
merged by reciprocal rank). The correct document is forced in when it is missing, so NDCG measures the
reranker alone. Every engine gets the same candidates. The generated file is already in data/search;
this script needs the vectors of bench_embed.py.

    make_pools.py [label of the vectors = vllm] [output = data/search/pools.json]
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from common import DATA, RESULTS, load_jsonl

POOL, RRF_K = 50, 60
ref = sys.argv[1] if len(sys.argv) > 1 else "vllm"
corpus = load_jsonl("corpus.jsonl")
queries = load_jsonl("queries.jsonl")
ids = [d["id"] for d in corpus]
pos = {k: i for i, k in enumerate(ids)}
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


vc = np.load(RESULTS / "vec" / f"{ref}-corpus.npy")
vq = np.load(RESULTS / "vec" / f"{ref}-queries.npy")
pools, gold_in = {}, 0
for qi, q in enumerate(queries):
    r1 = np.argsort(-bm25(q["query"]))[:100]
    r2 = np.argsort(-(vc @ vq[qi]))[:100]
    fused = Counter()
    for r in (r1, r2):
        for rank, i in enumerate(r):
            fused[i] += 1 / (RRF_K + rank + 1)
    top = [ids[i] for i, _ in fused.most_common(POOL)]
    if q["gold"] in top:
        gold_in += 1
    else:
        top[-1] = q["gold"]
    pools[q["qid"]] = top
(Path(sys.argv[2]) if len(sys.argv) > 2 else DATA / "pools.json").write_text(json.dumps(pools))
print(f"candidates: {len(pools)} questions, correct document already in the 50: {gold_in}")
