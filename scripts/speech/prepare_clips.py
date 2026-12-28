#!/usr/bin/env python3
"""Downloads the es_419 test split of FLEURS (582 MB, CC BY 4.0) and writes the 60 clips of the report to clips/
as 16 kHz mono PCM16. data/speech/fleurs-60.jsonl names the files; they were drawn at random (seed 14).

    python3 scripts/speech/prepare_clips.py [--tar already-downloaded/test.tar.gz]
"""
import argparse, io, json, os, tarfile
from pathlib import Path
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--tar")
tar = ap.parse_args().tar
if not tar:
    from huggingface_hub import hf_hub_download
    tar = hf_hub_download("google/fleurs", "data/es_419/audio/test.tar.gz", repo_type="dataset", revision="70bb2e84b976b7e960aa89f1c648e09c59f894dd")
want = {r["file"]: r for r in map(json.loads, open(ROOT / "data/speech/fleurs-60.jsonl", encoding="utf-8"))}
(ROOT / "clips").mkdir(exist_ok=True)
with tarfile.open(tar) as tf:
    for m in tf:
        r = want.pop(os.path.basename(m.name), None)
        if r:
            audio, rate = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32")
            assert rate == 16000 and audio.ndim == 1 and abs(len(audio) / rate - r["dur"]) < 0.01, r["id"]
            sf.write(ROOT / "clips" / f"{r['id']}.wav", audio, rate, subtype="PCM_16")
if want:
    raise SystemExit(f"missing: {sorted(want)}")
print("60 clips in", ROOT / "clips")
