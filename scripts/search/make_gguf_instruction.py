#!/usr/bin/env python3
"""Copies a Qwen3 reranker GGUF with our task instruction in tokenizer.chat_template.rerank.

llama-server has no option for the rerank instruction; it always uses the one in the file.

    FABRIC_SRC=~/qvac-fabric python3 scripts/search/make_gguf_instruction.py --show  model.gguf
    FABRIC_SRC=~/qvac-fabric python3 scripts/search/make_gguf_instruction.py --write model.gguf   -> model-instr-es.gguf
"""
import json
import os
import sys
from pathlib import Path

SRC = Path(os.environ["FABRIC_SRC"]).expanduser() / "gguf-py"
sys.path[:0] = [str(SRC), str(SRC / "gguf/scripts")]
import gguf  # noqa: E402
from gguf_new_metadata import MetadataDetails, copy_with_new_metadata  # noqa: E402

from common import RERANK_INSTR_EN, RERANK_INSTR_ES  # noqa: E402


def templates(path):
    r = gguf.GGUFReader(path)
    return r, {f.name: f.contents() for f in r.fields.values() if f.name.startswith("tokenizer.chat_template")}


mode, src = sys.argv[1], sys.argv[2]
r, t = templates(src)
if mode == "--show":
    print("\n".join(f"== {k}\n{v}\n" for k, v in t.items()))
    sys.exit()
if mode != "--write":
    sys.exit(__doc__)
rer = t["tokenizer.chat_template.rerank"]
if rer.count(RERANK_INSTR_EN) != 1:
    sys.exit("the default instruction does not appear exactly once in the template")
new = [{"name": "rerank", "template": rer.replace(RERANK_INSTR_EN, RERANK_INSTR_ES)}]
if "tokenizer.chat_template" in t:
    new.append({"name": "default", "template": t["tokenizer.chat_template"]})
dst = src.removesuffix(".gguf") + "-instr-es.gguf"
w = gguf.GGUFWriter(dst, arch=r.fields[gguf.Keys.General.ARCHITECTURE].contents(), endianess=r.endianess)
align = r.get_field(gguf.Keys.General.ALIGNMENT)
if align is not None:
    w.data_alignment = align.contents()
copy_with_new_metadata(r, w, {gguf.Keys.Tokenizer.CHAT_TEMPLATE: MetadataDetails(gguf.GGUFValueType.STRING, new)}, [])
print(json.dumps(templates(dst)[1], ensure_ascii=False, indent=1))
