#!/usr/bin/env python3
"""Turns the output of scripts/search/run.sh and scripts/speech/run.sh (runs/) into the small layout that compare.py reads.

    python3 scripts/reduce.py runs my-results        then: python3 scripts/compare.py --root my-results --out my-results

Embedding vectors (778 MB in our runs) become, per question, the rank of the correct document and the top 100,
plus the cosine between configurations of the same dimension. GPU samples outside the measured phases are dropped.
"""
import gzip, itertools, json, re, shutil, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
rd = lambda p: json.loads(p.read_text())
rl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def dump(p, obj, **kw):
    p.write_text(json.dumps(obj, ensure_ascii=False, **kw) + "\n")


def gpu(samples, phases, out, name):
    keep = np.zeros(len(samples), bool)
    for p in phases:
        keep |= (samples[:, 0] >= p["t0"]) & (samples[:, 0] <= p["t1"])
    with gzip.GzipFile(out / f"{name}.csv.gz", "wb", mtime=0) as f:
        f.write(b"t,vram_mib,w,util,temp_c\n")
        f.write("".join(",".join([repr(float(r[0])), *(f"{x:g}" for x in r[1:])]) + "\n" for r in samples[keep]).encode())
    (out / f"{name}-phases.jsonl").write_text("".join(json.dumps(p) + "\n" for p in phases))


def main():
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.resolve() == REPO:
        sys.exit("choose another folder: this would replace the published results")
    s, o = runs / "search", out / "results/search"
    for d in (o / "embeddings", out / "results/speech", out / "results/gpu"):
        d.mkdir(parents=True, exist_ok=True)
    if not (out / "data").exists():
        shutil.copytree(REPO / "data", out / "data")
    for p in s.glob("*.json"):
        if re.match(r"(embed|rerank|conc|pair-scores)-", p.name):
            shutil.copyfile(p, o / p.name)
    ids = {json.loads(l)["id"]: i for i, l in enumerate(open(REPO / "data/search/corpus.jsonl", encoding="utf-8"))}
    gold = np.array([ids[q["gold"]] for q in rl(REPO / "data/search/queries.jsonl")])
    labels = sorted(p.stem[6:] for p in s.glob("embed-*.json"))
    vec = {l: [np.load(s / "vec" / f"{l}-{k}.npy") for k in ("corpus", "queries")] for l in labels}
    for l, (vc, vq) in vec.items():
        sim = vq @ vc.T
        rank = (sim > sim[np.arange(len(gold)), gold][:, None]).sum(1)
        dump(o / "embeddings" / f"{l}.json", {"dim": vc.shape[1], "rank": rank.tolist(), "top100": [np.argsort(-x)[:100].tolist() for x in sim]})
    agree = {}
    for a, b in itertools.permutations(labels, 2):
        if vec[a][0].shape == vec[b][0].shape:
            c = np.concatenate([(x * y).sum(1) for x, y in zip(vec[a], vec[b])])
            agree[f"{a}|{b}"] = {"mean": float(c.mean()), "min": float(c.min()), "n": len(c)}
    dump(o / "vector-agreement.json", agree, indent=1)
    for p in (runs / "speech").glob("*.jsonl"):
        if p.stem != "phases" and "-repeat-" not in p.stem:
            shutil.copyfile(p, out / "results/speech" / p.name)
    rows = []
    for line in open(runs / "gpu-samples.csv", errors="replace") if (runs / "gpu-samples.csv").exists() else []:
        if re.fullmatch(r"[\d.]+(,[\d.]+){4}\s*", line):
            rows.append([float(x) for x in line.split(",")])
    samples = np.array(sorted(rows)) if rows else np.zeros((0, 5))
    gpu(samples, rl(s / "phases.jsonl"), out / "results/gpu", "search")
    gpu(samples, rl(runs / "speech/phases.jsonl"), out / "results/gpu", "speech")


if __name__ == "__main__":
    main()
