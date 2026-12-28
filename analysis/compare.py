#!/usr/bin/env python3
"""Compares configurations (model + engine + quantization) from the measured data, one axis at a time.

    python3 analysis/compare.py [--root .] [--out report]

Writes comparisons.json (every number, with n and interval) and tables.md.
Intervals are paired 95% bootstraps (same questions or phrases on both sides) with a fixed seed.
Verdict: "better"/"worse" when the interval excludes 0; "equivalent" when it fits inside the margin;
otherwise "inconclusive". It only reads files and never talks to a server.
"""
import argparse, collections, functools, gzip, json, math, re, unicodedata
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B, SEED = 10_000, 20261227
MARGIN = {"ndcg": 0.02, "recall": 0.02, "wer": 1.0}
rd = lambda p: json.loads(Path(p).read_text())
rl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
pct = lambda xs, q: float(np.percentile(np.asarray(xs, float), q)) if len(xs) else None


def load_gpu(root, name):
    """Samples are t, VRAM MiB, W, utilization %, °C. Only the measured phases are kept in the repository."""
    with gzip.open(root / "results/gpu" / f"{name}.csv.gz", "rt") as f:
        rows = [[float(x) for x in l.split(",")] for l in f.readlines()[1:]]
    return np.array(rows).reshape(-1, 5), rl(root / "results/gpu" / f"{name}-phases.jsonl")


def boot(n):
    return np.random.default_rng(SEED).integers(0, n, (B, n))


def ci(samples):
    return [float(x) for x in np.percentile(samples, [2.5, 97.5])]


def mean_ci(x):
    x = np.asarray(x, float)
    return {"value": float(x.mean()), "ci95": ci(x[boot(len(x))].mean(1)), "n": len(x)}


def verdict(lo, hi, margin, higher=True):
    if lo > 0 or hi < 0:
        up = lo > 0
        word = "better" if up == higher else "worse"
        return f"{word} (within margin)" if max(abs(lo), abs(hi)) <= margin else word
    return "equivalent" if -margin <= lo and hi <= margin else "inconclusive"


def paired(a, ref, margin):
    d = np.asarray(a, float) - np.asarray(ref, float)
    c = ci(d[boot(len(d))].mean(1))
    return {"diff": float(d.mean()), "ci95": c, "n": len(d), "verdict": verdict(*c, margin)}


# ── search ──
class Search:
    def __init__(self, root):
        self.r, d = root / "results/search", root / "data/search"
        self.q = rl(d / "queries.jsonl")
        self.corpus = rl(d / "corpus.jsonl")
        self.ids = [x["id"] for x in self.corpus]
        pos = {k: i for i, k in enumerate(self.ids)}
        self.gold = np.array([pos[x["gold"]] for x in self.q])
        self.es = np.array([x["lang"] == "es" for x in self.q])
        self.pools = rd(d / "pools.json")
        self.gpu, self.ph = load_gpu(root, "search")
        self.agreement = rd(self.r / "vector-agreement.json")
        self.gpu = self.gpu[np.argsort(self.gpu[:, 0])]
        self.lex = self._bm25()

    def _bm25(self, k1=1.2, b=0.75):
        tok = lambda t: re.findall(r"[a-z0-9áéíóúñü]+", t.lower())
        docs = [tok(x["text"]) for x in self.corpus]
        ln = np.array([len(x) for x in docs])
        inv = collections.defaultdict(list)
        for i, x in enumerate(docs):
            for w, c in collections.Counter(x).items():
                inv[w].append((i, c))
        out = []
        for x in self.q:
            s = np.zeros(len(docs))
            for w in set(tok(x["query"])):
                if w in inv:
                    i, c = np.array(inv[w]).T
                    s[i] += math.log(1 + (len(docs) - len(i) + .5) / (len(i) + .5)) * c * (k1 + 1) / (c + k1 * (1 - b + b * ln[i] / ln.mean()))
            out.append(np.argsort(-s)[:100])
        return out

    def usage(self, label, phases=None):
        g = [self.gpu[np.searchsorted(self.gpu[:, 0], p["t0"]):np.searchsorted(self.gpu[:, 0], p["t1"])]
             for p in self.ph if p["engine"] == label and (phases is None or re.match(phases, p["phase"]))]
        g = np.vstack(g) if g else np.zeros((0, 5))
        return None if not len(g) else {"vram_gb": float(g[:, 1].max() / 1024), "w_mean": float(g[:, 2].mean()), "temp_max": float(g[:, 4].max()), "samples": len(g)}

    @functools.lru_cache(None)
    def embed(self, l):
        j = rd(self.r / f"embed-{l}.json")
        # rank of the correct code and top 100 per question, computed from the vectors by reduce_vectors.py
        v = rd(self.r / "embeddings" / f"{l}.json")
        rank, sem = np.array(v["rank"]), v["top100"]
        lat = [x for r in j["query_latency"] for x in r["raw_ms"]]
        return {"recall10": (rank < 10).astype(float), "mrr": 1 / (rank + 1), "sem": sem, "dim": j["dim"],
                "docs_s": float(np.median(j["docs_per_s"])), "p50": pct(lat, 50), "p95": pct(lat, 95), "n_lat": len(lat), "gpu": self.usage(l)}

    def cosine(self, a, b):
        return self.agreement[f"{a}|{b}"]

    def e2e(self, sem, cache):
        out = []
        for i, x in enumerate(self.q):
            f = collections.Counter()
            for r in (self.lex[i], sem[i]):
                for k, d in enumerate(r):
                    f[d] += 1 / (61 + k)
            hy = [self.ids[d] for d, _ in f.most_common(16)]
            o = sorted(hy, key=lambda d: -cache[f"{x['qid']}|{d}"])
            k = o.index(x["gold"]) if x["gold"] in o else 99
            out.append(1 / math.log2(k + 2) if k < 10 else 0.0)
        return np.array(out)

    def rerank(self, l):
        j = rd(self.r / f"rerank-{l}.json")
        nd, flat = [], []
        for x in self.q:
            p, sc = self.pools[x["qid"]], j["scores"][x["qid"]]
            idx = list(range(16))
            if x["gold"] not in p[:16]:
                idx[-1] = p.index(x["gold"])
            o = sorted(idx, key=lambda i: (-sc[i], idx.index(i)))
            k = o.index(p.index(x["gold"]))
            nd.append(1 / math.log2(k + 2) if k < 10 else 0.0)
            flat += sc
        lat = [x for r in j["latency"]["16"] for x in r["raw_ms"]]
        return {"ndcg": np.array(nd), "scores": np.array(flat), "p50": pct(lat, 50), "p95": pct(lat, 95), "n_lat": len(lat), "gpu": self.usage(l)}

    def conc(self, l):
        out, j = {}, rd(self.r / f"conc-{l}.json")
        for n in sorted({x["clients"] for x in j["levels"]}):
            lv = [x for x in j["levels"] if x["clients"] == n]
            ok = [r for x in lv for r in x["raw"] if not r["error"]]
            out[n] = {"p50": pct([r["rerank_ms"] for r in ok], 50), "p95": pct([r["rerank_ms"] for r in ok], 95), "emb_p95": pct([r["embed_ms"] for r in ok], 95),
                      "rps": float(np.median([x["research_per_s"] for x in lv])), "errors": sum(x["errors"] for x in lv), "n": len(ok)}
        w = self.usage(l, "conc-8-power$") or self.usage(l, "conc-8-")
        if w and 8 in out:
            out["w8"], out["per_wh"] = w["w_mean"], out[8]["rps"] * 3600 / w["w_mean"]
        out["gpu"] = self.usage(l)
        return out


# ── speech ──
def norm(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    return re.sub(r"[^\w\s]", " ", s).split()


def edits(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[-1]


def erased(r):
    out, prev = 0, []
    for _, t in r.get("events", []):
        cur = norm(t)
        if prev:
            p, k = list(prev), len(prev) - 1
            if k < len(cur) and cur[k].startswith(p[k]):
                p[k] = cur[k]
            out += edits(p, cur[:len(p)])
        prev = cur
    return out


class Voice:
    def __init__(self, root):
        self.runs = collections.defaultdict(list)
        # One file per <configuration>-<condition>. "early" marks a phrase the model closed before the client
        # committed the audio: its text counts for WER, but it has no final-text latency.
        for f in sorted((root / "results/speech").glob("*-*.jsonl")):
            if f.stem != "repeated-phrase":
                self.runs[tuple(f.stem.rsplit("-", 1))] = rl(f)
        self.gpu = {}
        a, phases = load_gpu(root, "speech")
        for p in phases:
            s = a[(a[:, 0] >= p["t0"]) & (a[:, 0] <= p["t1"])]
            if len(s) > 20:
                self.gpu[(p["tag"], p["phase"])] = {"vram_gb": float(s[:, 1].max() / 1024), "w_mean": float(s[:, 2].mean()), "temp_max": float(s[:, 4].max())}

    def get(self, tag, ph):
        rs = sorted(self.runs.get((tag, ph), []), key=lambda r: r["id"])
        ok = [r for r in rs if "error" not in r]
        if not ok:
            return None
        E = {r["id"]: (edits(norm(r["ref"]), norm(r["hyp"])), len(norm(r["ref"]))) for r in ok}
        timed = [r for r in ok if not r.get("early")]
        fin, first = [r["done_after_commit_s"] for r in timed], [r["first_text_s"] for r in timed if r["first_text_s"] is not None]
        return {"E": E, "n": len(rs), "errors": len(rs) - len(ok), "early": len(ok) - len(timed), "erased": {r["id"]: erased(r) for r in timed}, "hyp": {r["id"]: norm(r["hyp"]) for r in ok},
                "final_p50": pct(fin, 50), "final_p95": pct(fin, 95), "first_p50": pct(first, 50) if first else None, "gpu": self.gpu.get((tag, ph))}


def wer_stats(a, ref=None):
    ids = sorted(set(a["E"]) & set(ref["E"])) if ref else sorted(a["E"])
    e, n = np.array([a["E"][i] for i in ids], float).T
    ix = boot(len(ids))
    s = 100 * e[ix].sum(1) / n[ix].sum(1)
    if not ref:
        return {"value": float(100 * e.sum() / n.sum()), "ci95": ci(s), "n": len(ids), "words": int(n.sum())}
    f = np.array([ref["E"][i][0] for i in ids], float)
    c = ci(s - 100 * f[ix].sum(1) / n[ix].sum(1))
    return {"diff": float(100 * (e.sum() - f.sum()) / n.sum()), "ci95": c, "n": len(ids), "verdict": verdict(*c, MARGIN["wer"], higher=False),
            "texts_differ": sum(a["hyp"][i] != ref["hyp"][i] for i in ids)}


# ── the comparisons: one axis changes, the rest stays fixed. The first entry is the reference ──
EMB = [
    ("model", "QVAC Fabric 6193b2e, F16", [("fabric-f16", "Qwen3-Embedding-0.6B"), ("fabric-emb4b-f16", "Qwen3-Embedding-4B"), ("fabric-emb8b-f16", "Qwen3-Embedding-8B")]),
    ("model", "QVAC Fabric 6193b2e, F16 (4B as reference)", [("fabric-emb4b-f16", "Qwen3-Embedding-4B"), ("fabric-emb8b-f16", "Qwen3-Embedding-8B")]),
    ("engine", "Qwen3-Embedding-0.6B, 16-bit", [("vllm", "vLLM 0.31.0"), ("sglang", "SGLang 999a6fa"), ("fabric-f16", "QVAC Fabric 6193b2e")]),
    ("engine", "Qwen3-Embedding-4B, 16-bit, 8k context", [("vllm-emb4b", "vLLM 0.31.0"), ("sglang-emb4b", "SGLang 999a6fa"), ("fabric-emb4b-f16-c8k", "QVAC Fabric 6193b2e")]),
    ("quantization", "Qwen3-Embedding-0.6B, QVAC Fabric", [("fabric-f16", "F16"), ("fabric-q8", "Q8_0")]),
    ("quantization", "Qwen3-Embedding-4B, QVAC Fabric, 8k context", [("fabric-emb4b-f16-c8k", "F16"), ("fabric-emb4b-q8", "Q8_0")]),
]
RER = [
    ("model", "QVAC Fabric 6193b2e, F16", [("fabric-f16-es", "Qwen3-Reranker-0.6B", "fabric-06b-f16-r2"), ("fabric-bge-m3", "bge-reranker-v2-m3", "fabric-bge-r2"), ("fabric-4b-es", "Qwen3-Reranker-4B", "fabric-4b-np4"), ("fabric-8b-es", "Qwen3-Reranker-8B", "fabric-8b-f16-np4")]),
    ("model", "QVAC Fabric 6193b2e, F16 (4B as reference)", [("fabric-4b-es", "Qwen3-Reranker-4B", "fabric-4b-np4"), ("fabric-8b-es", "Qwen3-Reranker-8B", "fabric-8b-f16-np4")]),
    ("engine", "Qwen3-Reranker-0.6B, 16-bit", [("vllm-es", "vLLM 0.31.0", "vllm-06b-r2"), ("sglang-es", "SGLang 999a6fa", "sglang-06b-r2"), ("fabric-f16-es", "QVAC Fabric 6193b2e", "fabric-06b-f16-r2")]),
    ("engine", "Qwen3-Reranker-4B, 16-bit", [("vllm-4b-es", "vLLM 0.31.0", "vllm-4b"), ("sglang-4b-es", "SGLang 999a6fa", "sglang-4b"), ("fabric-4b-es", "QVAC Fabric 6193b2e", "fabric-4b-np4")]),
    ("quantization", "Qwen3-Reranker-4B, QVAC Fabric", [("fabric-4b-es", "F16", "fabric-4b-np4"), ("fabric-4b-q8_0-es", "Q8_0", "fabric-4b-q8_0-np4"), ("fabric-4b-q4_k_m-es", "Q4_K_M", "fabric-4b-q4_k_m-np4")]),
    ("quantization", "Qwen3-Reranker-8B, QVAC Fabric", [("fabric-8b-es", "F16", "fabric-8b-f16-np4"), ("fabric-8b-q8_0-es", "Q8_0", "fabric-8b-q8_0-np4"), ("fabric-8b-q4_k_m-es", "Q4_K_M", "fabric-8b-q4_k_m-np4")]),
    ("instruction", "Qwen3-Reranker-0.6B Q8_0, QVAC Fabric", [("fabric-q8-en", "GGUF default (English)", None), ("fabric-q8-es", "task instruction (Spanish)", None)]),
    ("instruction", "Qwen3-Reranker-4B F16, QVAC Fabric", [("fabric-4b-f16-en", "GGUF default (English)", None), ("fabric-4b-es", "task instruction (Spanish)", None)]),
]
STT = [
    ("model", "vLLM 0.31.0, BF16", [("qwen-1000", "Qwen3-ASR 1.7B (1 s chunks)"), ("voxtral", "Voxtral Mini 4B Realtime")]),
    ("engine", "Voxtral Mini 4B Realtime, 16-bit, temperature 0", [("voxtral", "vLLM 0.31.0"), ("fabvox-f16-t0", "QVAC Fabric b9257")]),
    ("quantization", "Voxtral Mini 4B Realtime, QVAC Fabric b9257, temperature 0", [("fabvox-f16-t0", "F16"), ("fabvox-q8-t0", "Q8_0")]),
    ("temperature", "Voxtral Mini 4B Realtime Q8_0, QVAC Fabric b9257", [("fabvox-q8-t0", "0"), ("fabvox-q8", "0.8 (server default)")]),
    ("system", "each model in the engine we could run it in", [("qwen-1000", "Qwen3-ASR 1.7B, vLLM"), ("whisper-f16-500", "Whisper large-v3-turbo F16, @qvac/asr-ggml"), ("voxtral", "Voxtral 4B, vLLM"), ("fabvox-q8-t0", "Voxtral 4B Q8_0, QVAC Fabric b9257"), ("fabprod", "Voxtral 4B Q8_0, QVAC Fabric 6193b2e, -np 2 (production)")]),
    ("build", "Voxtral Mini 4B Realtime Q8_0, QVAC Fabric, server defaults", [("fabvox-q8", "b9257, -np 4"), ("fabprod", "6193b2e, -np 2 (production)")]),
    ("CPU limit", "Voxtral Mini 4B Realtime, vLLM 0.31.0", [("voxtral-cpu4", "4 cores"), ("voxtral-cpu6", "6 cores")]),
]

E2E = {"fabric-4b-es": "4B F16", "fabric-4b-q8_0-es": "4B Q8_0", "fabric-f16": "0.6B F16", "fabric-emb4b-f16": "4B F16", "fabric-emb8b-f16": "8B F16", "fabric-emb4b-q8": "4B Q8_0"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", default=str(ROOT / "report"))
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S, V = Search(root), Voice(root)
    J, T, missing = {"seed": SEED, "resamples": B, "margins": MARGIN, "embeddings": [], "rerankers": [], "speech": []}, [], []
    f = lambda x, d=3: "—" if x is None else f"{x:.{d}f}"
    c2 = lambda c, d=3: f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"
    g = lambda u, k, d=1: "—" if not u else f"{u[k]:.{d}f}"

    def table(title, head, rows):
        T.extend([f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows), ""])

    caches = {k: rd(S.r / f"pair-scores-{k}.json") for k in ("fabric-4b-es", "fabric-4b-q8_0-es") if (S.r / f"pair-scores-{k}.json").exists()}
    T.append("## Embeddings\n")
    for axis, fixed, items in EMB:
        have = [(l, n) for l, n in items if (S.r / f"embed-{l}.json").exists()]
        missing += [f"embed {l}" for l, _ in items if (l, _) not in have]
        if len(have) < 2:
            continue
        M = {l: S.embed(l) for l, _ in have}
        ref, rows, js = have[0][0], [], []
        for l, n in have:
            m, e = M[l], {"label": l, "name": n}
            for lg, sel in (("all", slice(None)), ("es", S.es), ("en", ~S.es)):
                e[f"recall10_{lg}"], e[f"mrr_{lg}"] = mean_ci(m["recall10"][sel]), mean_ci(m["mrr"][sel])
                if l != ref:
                    e[f"recall10_{lg}_vs_ref"] = paired(m["recall10"][sel], M[ref]["recall10"][sel], MARGIN["recall"])
            e.update({k: m[k] for k in ("dim", "docs_s", "p50", "p95", "n_lat", "gpu")})
            if l != ref and m["dim"] == M[ref]["dim"]:
                e["cosine_vs_ref"] = S.cosine(l, ref)
            for ck, cache in caches.items():
                try:
                    m["e2e"] = S.e2e(m["sem"], cache)
                except KeyError:
                    continue
                e[f"e2e_ndcg10__{ck}"] = {lg: mean_ci(m["e2e"][sel]) for lg, sel in (("all", slice(None)), ("es", S.es), ("en", ~S.es))}
            js.append(e)
            v = e.get("recall10_all_vs_ref")
            rows.append([n + ("" if v else " (ref.)"), f(e["recall10_all"]["value"]), f(e["recall10_es"]["value"]), f"{v['diff']:+.3f} {c2(v['ci95'])}" if v else "", v["verdict"] if v else "",
                         f(e["cosine_vs_ref"]["mean"], 4) if "cosine_vs_ref" in e else "—", f"{m['p50']:.1f} / {m['p95']:.1f}", f"{m['docs_s']:.0f}", g(m["gpu"], "vram_gb")])
        J["embeddings"].append({"axis": axis, "fixed": fixed, "reference": ref, "configs": js})
        table(f"{axis.capitalize()} — fixed: {fixed}", ["", "Recall@10", "Spanish", "Difference [95% CI]", "Verdict", "Cosine vs ref.", "1 query p50 / p95 (ms)", "Docs/s", "VRAM (GB)"], rows)

    T.append("## End-to-end search (hybrid top-16 + reranker)\n")
    rows, J["end_to_end"] = [], []
    for rr, embs in (("fabric-4b-es", ["fabric-f16", "fabric-emb4b-f16", "fabric-emb8b-f16"]), ("fabric-4b-q8_0-es", ["fabric-f16", "fabric-emb4b-f16", "fabric-emb4b-q8"])):
        if rr not in caches or any(not (S.r / f"embed-{l}.json").exists() for l in embs):
            missing.append(f"end to end {rr}")
            continue
        R = {l: S.e2e(S.embed(l)["sem"], caches[rr]) for l in embs}
        for l in embs:
            e = {"reranker": rr, "embedding": l, **{k: mean_ci(R[l][s]) for k, s in (("all", slice(None)), ("es", S.es), ("en", ~S.es))}}
            if l != embs[0]:
                e.update({f"{k}_vs_ref": paired(R[l][s], R[embs[0]][s], MARGIN["ndcg"]) for k, s in (("all", slice(None)), ("es", S.es), ("en", ~S.es))})
            J["end_to_end"].append(e)
            rows.append([E2E[rr], E2E[l] + ("" if l != embs[0] else " (ref.)"), f(e["all"]["value"]), f(e["es"]["value"]), f(e["en"]["value"])] + ([f"{e[k]['diff']:+.3f} {c2(e[k]['ci95'])} {e[k]['verdict']}" for k in ("all_vs_ref", "es_vs_ref", "en_vs_ref")] if l != embs[0] else ["", "", ""]))
    table("NDCG@10", ["Reranker", "Embedding", "All", "Spanish", "English", "Δ all", "Δ Spanish", "Δ English"], rows)

    T.append("## Rerankers\n")
    for axis, fixed, items in RER:
        have = [x for x in items if (S.r / f"rerank-{x[0]}.json").exists()]
        missing += [f"rerank {x[0]}" for x in items if x not in have]
        if len(have) < 2:
            continue
        M = {x[0]: S.rerank(x[0]) for x in have}
        ref, rows, js = have[0][0], [], []
        for l, n, cl in have:
            m = M[l]
            e = {"label": l, "name": n, "conc_label": cl, **{k: m[k] for k in ("p50", "p95", "n_lat", "gpu")}}
            for lg, sel in (("all", slice(None)), ("es", S.es), ("en", ~S.es)):
                e[f"ndcg10_{lg}"] = mean_ci(m["ndcg"][sel])
                if l != ref:
                    e[f"ndcg10_{lg}_vs_ref"] = paired(m["ndcg"][sel], M[ref]["ndcg"][sel], MARGIN["ndcg"])
            if l != ref:
                e["pearson_vs_ref"] = float(np.corrcoef(m["scores"], M[ref]["scores"])[0, 1])
            c = None
            if cl:
                if (S.r / f"conc-{cl}.json").exists():
                    c = e["conc"] = S.conc(cl)
                else:
                    missing.append(f"conc {cl}")
            js.append(e)
            v, k = e.get("ndcg10_all_vs_ref"), (lambda n_, q: f(c[n_][q] / 1000, 2) if c and n_ in c else "—")
            rows.append([n + ("" if v else " (ref.)"), f(e["ndcg10_all"]["value"]), f(e["ndcg10_es"]["value"]), f"{v['diff']:+.3f} {c2(v['ci95'])}" if v else "", v["verdict"] if v else "",
                         f"{e['ndcg10_es_vs_ref']['diff']:+.3f} {c2(e['ndcg10_es_vs_ref']['ci95'])}" if v else "", f(e.get("pearson_vs_ref"), 4), f"{m['p50']:.0f} / {m['p95']:.0f}", k(2, "p95"), k(8, "p95"), f(c[8]["rps"], 2) if c and 8 in c else "—", f(c["per_wh"], 0) if c and "per_wh" in c else "—", g(c and c["gpu"], "vram_gb")])
        J["rerankers"].append({"axis": axis, "fixed": fixed, "reference": ref, "configs": js})
        table(f"{axis.capitalize()} — fixed: {fixed}", ["", "NDCG@10", "Spanish", "Difference [95% CI]", "Verdict", "Spanish difference", "Pearson vs ref.", "1 request p50 / p95 (ms)", "2 clients p95 (s)", "8 clients p95 (s)", "Searches/s (8)", "Searches/Wh (8)", "VRAM, both services (GB)"], rows)

    T.append("## Live speech to text\n")
    for axis, fixed, items in STT:
        for ph in ("clean", "road5", "conc2"):
            have = [(t, n, r) for t, n in items if (r := V.get(t, ph)) and r["errors"] <= 0.05 * r["n"]]
            missing += [f"stt {t} {ph}" for t, _ in items if t not in [h[0] for h in have]]
            if len(have) < 2:
                continue
            ref, rows, js = have[0][2], [], []
            for t, n, r in have:
                e = {"label": t, "name": n, "phase": ph, "wer": wer_stats(r), "erased_mean": float(np.mean(list(r["erased"].values()))), **{k: r[k] for k in ("n", "errors", "early", "final_p50", "final_p95", "first_p50", "gpu")}}
                if r is not ref:
                    e["wer_vs_ref"] = wer_stats(r, ref)
                js.append(e)
                v = e.get("wer_vs_ref")
                rows.append([n + ("" if v else " (ref.)"), f"{e['wer']['value']:.1f}", f"{v['diff']:+.1f} {c2(v['ci95'], 1)}" if v else "", v["verdict"] if v else "", f(e["first_p50"], 2), f"{r['final_p50']:.2f} / {r['final_p95']:.2f}",
                             f"{e['erased_mean']:.1f}", f"{r['errors']}/{r['n']}", g(r["gpu"], "vram_gb"), g(r["gpu"], "w_mean", 0)])
            J["speech"].append({"axis": axis, "fixed": fixed, "phase": ph, "reference": have[0][0], "configs": js})
            table(f"{axis[0].upper() + axis[1:]}, {dict(road5='road noise', conc2='two sessions').get(ph, ph)} — fixed: {fixed}", ["", "WER %", "Difference, points [95% CI]", "Verdict", "First text p50 (s)", "Final text p50 / p95 (s)", "Words rewritten per phrase", "Failed", "VRAM (GB)", "W mean"], rows)
    J["missing"] = sorted(set(missing))
    (out / "comparisons.json").write_text(json.dumps(J, ensure_ascii=False, indent=1) + "\n")
    (out / "tables.md").write_text("\n".join(T) + "\n")
    print("\n".join(T))
    print("not measured:", J["missing"])


if __name__ == "__main__":
    main()
