#!/usr/bin/env python3
"""Live speech to text through gateway.mjs, at the pace of real speech.

Waits for "ready", then sends 100 ms of audio every 100 ms: 0.3 s of lead-in, the phrase, and the 1.2 s that a
silence detector would wait, with comfort noise on near-silent chunks. Then it commits. Whole texts replace what is
on screen and deltas are added to it. Latency of the final text counts from the commit.

    python3 scripts/speech/bench_live.py --out runs/speech/<tag>-clean.jsonl
        [--noise road --snr 5] [--conc 2] [--special silence|long] [--only f057 --repeat 30]
"""
import argparse, asyncio, base64, json, time, wave
from pathlib import Path
import numpy as np, websockets

ROOT = Path(__file__).resolve().parents[2]
RATE, CHUNK = 16000, 1600
LEAD_S, TAIL_S = 0.3, 1.2
QUIET_RMS, COMFORT_RMS = 0.002, 0.005


def read_wav(path):
    with wave.open(path) as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768


def road_noise(n, seed):
    rng = np.random.default_rng(seed)
    brown = np.cumsum(rng.standard_normal(n))
    brown -= np.convolve(brown, np.ones(801) / 801, mode="same")
    brown /= np.std(brown) + 1e-9
    t = np.arange(n) / RATE
    f0 = 30 + 5 * rng.random()
    am = 1 + 0.2 * np.sin(2 * np.pi * 0.3 * t + rng.random() * 6)
    engine = sum((1 / k) * np.sin(2 * np.pi * f0 * k * t + rng.random() * 6) for k in range(1, 9)) * am
    engine /= np.std(engine) + 1e-9
    mix = brown + 0.6 * engine + 0.15 * rng.standard_normal(n)
    return mix / (np.std(mix) + 1e-9)


def pink_noise(n, seed):
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / RATE)
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    x = np.fft.irfft(spec, n)
    return x / (np.std(x) + 1e-9)


def stream(audio, noise, snr, seed):
    x = np.concatenate([np.zeros(int(LEAD_S * RATE)), audio, np.zeros(int(TAIL_S * RATE))])
    if noise in ("road", "pink"):
        speech_rms = np.sqrt(np.mean(audio**2)) + 1e-9
        x = x + (road_noise if noise == "road" else pink_noise)(len(x), seed) * speech_rms / 10 ** (snr / 20)
    pcm = np.round(np.clip(x, -1, 1) * 32767).astype(np.int16)
    rng = np.random.default_rng(seed + 1)
    out = []
    for i in range(0, len(pcm), CHUNK):
        c = pcm[i : i + CHUNK]
        if np.sqrt(np.mean((c / 32768.0) ** 2)) < QUIET_RMS:
            c = np.clip(c + np.round((rng.random(len(c)) * 2 - 1) * COMFORT_RMS * 32768 * np.sqrt(3)), -32768, 32767).astype(np.int16)
        out.append(base64.b64encode(c.astype("<i2").tobytes()).decode())
    return out


async def run(args, clip):
    chunks = stream(clip["audio"], args.noise, args.snr, clip["seed"])
    speech_end = LEAD_S + len(clip["audio"]) / RATE
    r = {k: clip[k] for k in ("set", "id", "ref", "dur")}
    r.update(noise=args.noise, snr=args.snr if args.noise != "none" else None)
    shown, whole, first_text, n_text, final, err = "", False, None, 0, None, None
    events = []
    t_connect = time.monotonic()
    try:
        async with websockets.connect(args.url, open_timeout=10) as ws:
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), 10))
                if m["type"] == "ready":
                    break
                if m["type"] == "error":
                    raise RuntimeError(m["error"])
            r["ready_s"] = round(time.monotonic() - t_connect, 3)
            t0 = time.monotonic()
            t_commit = None

            async def sender():
                nonlocal t_commit
                for i, c in enumerate(chunks):
                    await asyncio.sleep(max(0, t0 + i * 0.1 - time.monotonic()))
                    await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": c}))
                await asyncio.sleep(max(0, t0 + len(chunks) * 0.1 - time.monotonic()))
                t_commit = time.monotonic()
                await ws.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))

            task = asyncio.create_task(sender())
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), 120))
                if m["type"] == "transcription.text":
                    whole, shown = True, m["text"]
                elif m["type"] == "transcription.delta" and not whole:
                    shown += m["delta"]
                elif m["type"] == "transcription.done":
                    final = m["text"]
                    t_done = time.monotonic()
                    break
                elif m["type"] == "error":
                    raise RuntimeError(m["error"])
                if m["type"] in ("transcription.text", "transcription.delta"):
                    n_text += 1
                    events.append((round(time.monotonic() - t0 - LEAD_S, 3), shown))
                    if first_text is None and shown.strip():
                        first_text = time.monotonic() - t0 - LEAD_S
            try:
                await task
            except websockets.ConnectionClosed:
                pass
            if t_commit is None or t_done < t_commit:
                # The model closed the phrase before the end of the audio: the text counts, but there is no latency.
                r["early"], t_commit = True, None
            r["first_text_s"] = round(first_text, 3) if first_text is not None else None
            r["done_after_commit_s"] = None if t_commit is None else round(t_done - t_commit, 3)
            r["partial_before_end"] = first_text is not None and first_text + LEAD_S < speech_end
            r["text_events"] = n_text
            r["events"] = events
            r["speech_dur"] = round(len(clip["audio"]) / RATE, 3)
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"[:200]
    if err:
        r["error"] = err
    r["hyp"] = final if final is not None else shown
    return r


def clips_for(args):
    if args.special == "silence":
        rng = np.random.default_rng(3)
        n = 3 * RATE
        cases = {
            "digital silence": np.zeros(n),
            "comfort noise": (rng.random(n) * 2 - 1) * COMFORT_RMS * np.sqrt(3),
            "road -30 dBFS": road_noise(n, 1) * 0.03,
            "road -20 dBFS": road_noise(n, 2) * 0.1,
            "pink -30 dBFS": pink_noise(n, 3) * 0.03,
            "pink -20 dBFS": pink_noise(n, 4) * 0.1,
        }
        return [{"set": "silence", "id": k, "ref": "", "dur": 3.0, "audio": v, "seed": i} for i, (k, v) in enumerate(cases.items())]
    rows = [json.loads(l) for l in open(ROOT / "data/speech/fleurs-60.jsonl", encoding="utf-8")]
    for i, r in enumerate(rows):
        r["set"], r["audio"], r["seed"] = "fleurs", read_wav(str(args.clips / f"{r['id']}.wav")), 1000 + i
    if args.special == "long":  # FLEURS phrases joined with half a second between them
        out = []
        for target in (40, 80):
            audio, refs = [], []
            for r in rows:
                if sum(len(a) for a in audio) / RATE + r["dur"] > target:
                    break
                audio += [r["audio"], np.zeros(RATE // 2)]
                refs.append(r["ref"])
            a = np.concatenate(audio)
            out.append({"set": "long", "id": f"long{target}", "ref": " ".join(refs), "dur": round(len(a) / RATE, 1), "audio": a, "seed": target})
        return out
    return [r for r in rows if not args.only or r["id"] == args.only] * args.repeat


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8799")
    ap.add_argument("--clips", type=Path, default=ROOT / "clips", help="folder written by prepare_clips.py")
    ap.add_argument("--only", help="one clip id")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--noise", default="none", choices=["none", "road", "pink"])
    ap.add_argument("--snr", type=float, default=5)
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--special", choices=["silence", "long"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    clips = clips_for(args)
    sem = asyncio.Semaphore(args.conc)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out = open(args.out, "w", encoding="utf-8")

    async def one(c):
        async with sem:
            r = await run(args, c)
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{r['id']:16} first={r.get('first_text_s')} final+{r.get('done_after_commit_s')} {r.get('error', '')} | {r['hyp'][:70]}", flush=True)

    await asyncio.gather(*(one(c) for c in clips))


if __name__ == "__main__":
    asyncio.run(main())
