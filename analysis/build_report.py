#!/usr/bin/env python3
"""Template + comparisons.json + tables.md -> report .md, self-contained .html and .pdf (headless Chrome).

In the template, {{table:Engine — fixed: Qwen3-Reranker-4B}} is replaced by the matching table of
tables.md (compare.py), so no table is ever typed by hand; ![caption](figure.svg) stays as an image.

Usage: python3 analysis/build_report.py [--dir report]
"""
import argparse
import html
import json
import re
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
ENGINE = {"QVAC Fabric": "#257de0", "vLLM": "#f47230", "SGLang": "#00b894"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none", "svg.hashsalt": "qvac", "axes.edgecolor": GRID,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def engine(name):
    return next(e for e in ENGINE if e in name)


def figures(J, out):
    R, S = J["rerankers"], J["speech"]
    # 1. reranker quality against latency, all on Fabric
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    pts = {}
    for a in R:
        if a["axis"] in ("model", "quantization"):
            for c in a["configs"]:
                if "8B" in a["fixed"] or "4B, QVAC" in a["fixed"]:
                    size = a["fixed"].split("-Reranker-")[1][:2]
                    pts[c["label"]] = (f"{size} {c['name']}", c)
                elif a["axis"] == "model" and c["label"] not in pts:
                    pts[c["label"]] = ({"Qwen3-Reranker-0.6B": "0.6B F16", "bge-reranker-v2-m3": "bge-v2-m3 F16"}.get(c["name"], c["name"]), c)
    put = {"4B F16": (0, -15, "center"), "4B Q8_0": (0, 9, "center"), "4B Q4_K_M": (9, -3, "left"), "8B F16": (0, 9, "center"), "8B Q8_0": (9, -3, "left"), "8B Q4_K_M": (0, -15, "center")}
    for name, c in pts.values():
        x, y = c["p50"], c["ndcg10_all"]["value"]
        ax.plot(x, y, "o", ms=8, color=ENGINE["QVAC Fabric"], mec="white", mew=1.5)
        dx, dy, ha = put.get(name, (9, -3, "left"))
        v = (c.get("conc") or {}).get("gpu")
        ax.annotate(name + (f" · {v['vram_gb']:.1f} GB" if v else ""), (x, y), (dx, dy), textcoords="offset points", ha=ha, fontsize=8)
    ax.set(xlim=(0, 1150), ylim=(0.59, 0.76), xlabel="Rerank of 16 passages, one request, median (ms)", ylabel="NDCG@10")
    fig.tight_layout(); fig.savefig(out / "fig-rerank-quality-latency.svg", metadata={"Date": None}); plt.close(fig)
    # 2. latency against clients, per engine
    sets = [(a["fixed"].split(",")[0], a["configs"]) for a in R if a["axis"] == "engine" and all("conc" in c for c in a["configs"])]
    fig, axs = plt.subplots(1, len(sets), figsize=(7.2, 3.2), squeeze=False)
    for ax, (title, cs) in zip(axs[0], sets):
        for c in cs:
            lv = [k for k in ("1", "2", "4", "8") if k in c["conc"]]
            e = engine(c["name"])
            y = [c["conc"][k]["p95"] / 1000 for k in lv]
            ax.plot(range(len(lv)), y, "-o", lw=2, ms=6, color=ENGINE[e], mec="white", mew=1, label=e)
            ax.annotate(f"{y[-1]:.2f}", (len(lv) - 1, y[-1]), (7, -3), textcoords="offset points", fontsize=8)
        ax.set_xticks(range(len(lv)), lv); ax.set_xlim(-0.2, len(lv) - 0.45); ax.set_ylim(0)
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold"); ax.set_xlabel("Clients at the same time"); ax.grid(axis="x", visible=False)
    axs[0][0].set_ylabel("Rerank latency, p95 (s)"); axs[0][0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "fig-rerank-concurrency.svg", metadata={"Date": None}); plt.close(fig)
    # 3. embeddings: quality per language
    m = next(a for a in J["embeddings"] if a["axis"] == "model")["configs"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True)
    for ax, lg, t in ((axs[0], "en", "English, 300 questions"), (axs[1], "es", "Spanish, 70 questions")):
        for i, c in enumerate(m):
            v = c[f"recall10_{lg}"]
            ax.barh(i, v["value"], height=0.5, color=ENGINE["QVAC Fabric"])
            ax.plot(v["ci95"], [i, i], color=INK, lw=1.2)
            ax.annotate(f"{v['value']:.2f}", (v["ci95"][1], i), (6, -3), textcoords="offset points", fontsize=8)
        ax.set_yticks(range(len(m)), [c["name"].replace("Qwen3-Embedding-", "") for c in m]); ax.set_xlim(0, 1.12); ax.set_xticks([0, .25, .5, .75, 1])
        ax.set_title(t, loc="left", fontsize=9, fontweight="bold"); ax.set_xlabel("Recall@10, line = 95% CI"); ax.grid(axis="y", visible=False)
    axs[0].invert_yaxis(); fig.tight_layout(); fig.savefig(out / "fig-embedding-language.svg", metadata={"Date": None}); plt.close(fig)


def inline(s):
    s = html.escape(s, quote=False)
    keep = []
    s = re.sub(r"`([^`]+)`", lambda m: keep.append(f"<code>{m[1]}</code>") or f"\0{len(keep) - 1}\0", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?![\w*])", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return re.sub("\0(\\d+)\0", lambda m: keep[int(m[1])], s)


def to_html(md, base):
    out, L, i = [], md.split("\n"), 0
    slug = lambda t: re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")
    while i < len(L):
        l = L[i]
        if l.startswith("```"):
            j = L.index("```", i + 1); out.append("<pre><code>" + html.escape("\n".join(L[i + 1:j])) + "</code></pre>"); i = j + 1
        elif m := re.match(r"(#{1,4}) (.*)", l):
            n = len(m[1]); out.append(f'<h{n} id="{slug(m[2])}">{inline(m[2])}</h{n}>'); i += 1
        elif m := re.match(r"!\[(.*)\]\((.*)\)$", l):
            svg = re.sub(r"^.*?(?=<svg)", "", (base / m[2]).read_text(), flags=re.S)
            pre = m[2].replace(".svg", "").replace("-", "")
            svg = re.sub(r'\bid="', f'id="{pre}', svg); svg = re.sub(r'(xlink:href|href)="#', rf'\1="#{pre}', svg); svg = svg.replace("url(#", f"url(#{pre}")
            svg = re.sub(r'<svg ([^>]*?)width="[^"]*" ?', r'<svg \1', svg, count=1); svg = re.sub(r'(<svg [^>]*?)height="[^"]*" ?', r'\1', svg, count=1)
            out.append(f'<figure role="img" aria-label="{html.escape(m[1])}">{svg}<figcaption>{inline(m[1])}</figcaption></figure>'); i += 1
        elif l.startswith("|"):
            rows = []
            while i < len(L) and L[i].startswith("|"):
                rows.append([c.strip() for c in re.split(r"(?<!\\)\|", L[i])[1:-1]]); i += 1
            num = lambda c: bool(re.match(r"^[+\-−—]?[\d.,]*[\d%—]", c)) and len(c) < 34 and not re.search(r"[A-Za-z]{3}", c)
            td = lambda r, t: "<tr>" + "".join(f'<{t}{" class=n" if k and all(num(x[k]) or not x[k] for x in rows[2:]) else (" class=name" if not k else "")}>{inline(c)}</{t}>' for k, c in enumerate(r)) + "</tr>"
            wide = " wide" if len(rows[0]) > 7 else ""
            out.append(f'<div class="scroll{wide}"><table><thead>{td(rows[0], "th")}</thead><tbody>{"".join(td(r, "td") for r in rows[2:])}</tbody></table></div>')
        elif re.match(r"(-|\d+\.) ", l):
            tag, items = ("ul" if l[0] == "-" else "ol"), []
            while i < len(L) and (re.match(r"(-|\d+\.) ", L[i]) or L[i].startswith("  ")):
                if L[i].startswith("  "): items[-1] += " " + L[i].strip()
                else: items.append(re.sub(r"^(-|\d+\.) ", "", L[i]))
                i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
        elif l.strip():
            p = []
            while i < len(L) and L[i].strip() and not re.match(r"(```|#|\||!\[|- |\d+\. )", L[i]):
                p.append(L[i]); i += 1
            out.append(f"<p>{inline(' '.join(p))}</p>")
        else:
            i += 1
    return "\n".join(out)


CSS = """
:root{color-scheme:light;--ink:#191919;--mute:#5c5c5c;--line:#dcdcdc;--acc:#1240e0;--zone:#eef2ff}
*{box-sizing:border-box;min-width:0}body{margin:0;background:#fff;color:var(--ink);font:16px/1.55 Inter,'Segoe UI',system-ui,sans-serif;overflow-x:clip}
header{background:var(--acc);color:#fff}header>div,main{max-width:1080px;margin:auto;padding:28px 20px}
h1{font:600 clamp(30px,5vw,44px)/1.08 'Space Grotesk',Inter,sans-serif;margin:0 0 12px;max-width:22ch}header p{margin:0;max-width:68ch}
h2{font:600 26px/1.15 'Space Grotesk',Inter,sans-serif;margin:44px 0 10px;padding-top:16px;border-top:2px solid var(--acc)}h3{font-size:17px;margin:26px 0 6px}
p,ul,ol{max-width:74ch}li{margin:5px 0}a{color:var(--acc)}code{font-size:.88em;background:var(--zone);padding:1px 4px;overflow-wrap:anywhere}
pre{background:var(--zone);padding:14px;overflow-x:auto;font-size:13px}pre code{background:none;padding:0;overflow-wrap:normal}
.scroll{overflow-x:auto;margin:12px 0}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.35}
p:has(+.scroll){margin-bottom:0}th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:start;vertical-align:top}th{font-weight:600;color:var(--mute);font-size:13px;vertical-align:bottom;border-bottom:1.5px solid var(--ink)}
.n{text-align:end;font-variant-numeric:tabular-nums}td.n{white-space:nowrap}.wide table{font-size:13px}.wide .name{min-width:84px}figure{margin:18px 0;max-width:820px}svg{width:100%;height:auto;display:block}figcaption{font-size:14px;color:var(--mute);margin-top:4px}
@media(max-width:700px){figure{overflow-x:auto}figure svg{min-width:560px}.wide table{min-width:900px}}
@media print{@page{size:A4;margin:13mm 12mm}body{font-size:10pt}header{print-color-adjust:exact;-webkit-print-color-adjust:exact}header>div,main{padding:14px 12px;max-width:none}main{padding-inline:0}
h2{font-size:16pt;margin-top:22px}h2,h3{break-after:avoid}tr,figure,.scroll{break-inside:avoid}p:has(+.scroll){break-after:avoid}table{font-size:8pt}.wide table{font-size:6.6pt}.wide th,.wide td{padding:3px 3px;font-size:6.6pt}.scroll{overflow:visible}figure{max-width:150mm}p,ul,ol{max-width:none}pre{white-space:pre-wrap;font-size:8pt}}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path(__file__).resolve().parents[1] / "report")
    d = ap.parse_args().dir
    figures(json.loads((d / "comparisons.json").read_text()), d)
    tables = re.findall(r"^### (.+?)\n\n((?:\|.*\n)+)", (d / "tables.md").read_text(), flags=re.M)

    def table(m):
        # "title @ column": the column tells apart two tables with the same title (embeddings and rerankers).
        name, _, col = m[1].partition(" @ ")
        hit = [v for k, v in tables if k == name and f"| {col} |" in v] if col else [v for k, v in tables if k == name]
        if len(hit) != 1:
            raise SystemExit(f"table {m[1]!r}: {len(hit)} matches")
        rows = [r.strip("|").split("|") for r in hit[0].rstrip().split("\n")]
        keep = [i for i in range(len(rows[0])) if any(r[i].strip() not in ("", "—") for r in rows[2:])]
        axis, _, fixed = name.partition(" — fixed: ")
        title = f"**{axis}.** Fixed: {fixed}." if fixed else f"**{name}.**"
        return title + "\n\n" + "\n".join("|" + "|".join(r[i] for i in keep) + "|" for r in rows)

    md = re.sub(r"\{\{table:(.+?)\}\}", table, (d / "report.template.md").read_text())
    if "@@" in md:
        raise SystemExit("unfilled data (@@): " + "; ".join(l[:90] for l in md.split("\n") if "@@" in l))
    (d / "report.md").write_text(md)
    title, _, rest = md.partition("\n")
    title = title.lstrip("# ")
    lead, _, rest = rest.strip().partition("\n\n")
    page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
            '<meta name="claude:search" content="Benchmark report of QVAC Fabric against vLLM and SGLang on one RTX 3090: embeddings, rerankers and live speech to text. Compares models, engines and quantizations, with confidence intervals, limits and steps to reproduce.">'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@600&display=swap">'
            f"<style>{CSS}</style></head><body><header><div><h1>{html.escape(title)}</h1><p>{inline(lead.replace(chr(10), ' '))}</p></div></header><main>\n{to_html(rest, d)}\n</main></body></html>\n")
    (d / "report.html").write_text(page)
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={d / 'report.pdf'}", (d / "report.html").resolve().as_uri()], check=True, capture_output=True, timeout=90)
    print("ok", d)


if __name__ == "__main__":
    main()
