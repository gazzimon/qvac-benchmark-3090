// One WebSocket protocol in front of every speech engine, so the client measures them all the same way.
//
//   node gateway.mjs fabric  ws://127.0.0.1:8052/v1/realtime     Voxtral Realtime in QVAC Fabric
//   node gateway.mjs voxtral ws://127.0.0.1:8042/v1/realtime     Voxtral Realtime in vLLM
//   node gateway.mjs qwen    http://127.0.0.1:8032 [chunkMs=1000]   Qwen3-ASR in vLLM (chat API)
//   node gateway.mjs whisper http://127.0.0.1:8022 [chunkMs=500] [language=auto]   whisper/server.js
//
// Listens on ws://127.0.0.1:8799 (PORT):
//   → { type: 'input_audio_buffer.append', audio: <base64 PCM16 16 kHz mono> }
//   → { type: 'input_audio_buffer.commit', final: true }
//   ← { type: 'ready' }                       start sending audio
//   ← { type: 'transcription.text', text }    whole text so far (replaces)
//   ← { type: 'transcription.delta', delta }  text to append
//   ← { type: 'transcription.done', text }    final text
//   ← { type: 'error', error }
import { WebSocket, WebSocketServer } from 'ws';

const BYTES_PER_SECOND = 32_000;
const MAX_AUDIO_BYTES = 95 * BYTES_PER_SECOND;
const MAX_QUEUED = 400;

// ── Realtime engines: the audio is relayed as it arrives ──
function relay(url, onMessage) {
  return (io) => {
    const upstream = new WebSocket(url);
    const send = (obj) => { if (upstream.readyState === WebSocket.OPEN) upstream.send(JSON.stringify(obj)); };
    let stopped = false;
    const state = { text: '' };
    upstream.on('message', (raw) => {
      let m;
      try { m = JSON.parse(String(raw)); } catch { return; }
      if (m.type === 'error') io.fail('upstream_error');
      else onMessage(m, io, send, state);
    });
    upstream.on('error', () => io.fail('stt_unavailable'));
    upstream.on('close', () => { if (!stopped) io.fail('stt_closed'); });
    return {
      audio: (audio) => send({ type: 'input_audio_buffer.append', audio }),
      commit: () => send({ type: 'input_audio_buffer.commit', final: true }),
      stop() { stopped = true; upstream.close(); },
    };
  };
}

// The model can end the phrase before the client commits. Fabric then sends `completed` and closes the session;
// that text is the final text too.
const fabricEngine = (url) => relay(url, (m, io, _send, state) => {
  if (m.type === 'session.created') io.ready();
  else if (m.type === 'conversation.item.input_audio_transcription.delta') {
    state.text += String(m.delta ?? '');
    io.delta(String(m.delta ?? ''));
  } else if (m.type === 'conversation.item.input_audio_transcription.completed') io.done(state.text);
});

const voxtralEngine = (url, model = 'voxtral-realtime') => relay(url, (m, io, send) => {
  if (m.type === 'session.created') {
    send({ type: 'session.update', model });
    send({ type: 'input_audio_buffer.commit' });
    io.ready();
  } else if (m.type === 'transcription.delta') io.delta(String(m.delta ?? ''));
  else if (m.type === 'transcription.done') io.done(String(m.text ?? ''));
});

// ── Engines called again on a growing buffer ──
// `size` calls at once. Live text takes a place only if one is free; the final text waits for its turn.
function createSlots(size) {
  let used = 0;
  const waiting = [];
  return {
    tryTake: () => used < size && ++used > 0,
    take: () => (used < size ? (used++, Promise.resolve()) : new Promise((ok) => waiting.push(ok))),
    give() { const next = waiting.shift(); if (next) next(); else used--; },
  };
}

// live(audio, state, signal) → text so far; final(audio, signal) → final text
function buffered({ baseUrl, chunkMs, minLiveMs = 0, slots, live, final }) {
  return (io) => {
    const stopper = new AbortController();
    const signal = (ms) => AbortSignal.any([stopper.signal, AbortSignal.timeout(ms)]);
    const parts = [];
    const state = {};
    let bytes = 0, decoded = 0, shown = '', running = null, ending = false, stopped = false;
    const chunkBytes = (BYTES_PER_SECOND * chunkMs) / 1000, minBytes = (BYTES_PER_SECOND * minLiveMs) / 1000;
    const audioSoFar = () => {
      if (parts.length > 1) parts.splice(0, parts.length, Buffer.concat(parts));
      return (parts[0] ?? Buffer.alloc(0)).subarray(0, bytes);
    };
    fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(1500) })
      .then((r) => { if (!stopped) r.ok ? io.ready() : io.fail('stt_unavailable'); })
      .catch(() => { if (!stopped) io.fail('stt_unavailable'); });
    function step() {
      if (running || ending || stopped || bytes < minBytes || bytes - decoded < chunkBytes || !slots.tryTake()) return;
      decoded = bytes;
      const audio = audioSoFar();
      running = (async () => {
        try {
          const text = await live(audio, state, () => signal(5000));
          if (!stopped && !ending && text !== shown) io.text((shown = text));
        } catch { /* a live step that fails leaves the text as it was */ } finally {
          slots.give(); running = null; step();
        }
      })();
    }
    return {
      audio(base64) {
        if (stopped || ending) return;
        const b = Buffer.from(base64, 'base64');
        if (bytes + b.length > MAX_AUDIO_BYTES) return;
        parts.push(b); bytes += b.length; step();
      },
      async commit() {
        if (stopped || ending) return;
        ending = true;
        await running;
        if (stopped) return;
        if (bytes === 0) return io.done('');
        await slots.take();
        try {
          const text = await final(audioSoFar(), signal(10_000));
          if (!stopped) io.done(text);
        } catch {
          if (!stopped) shown ? io.done(shown) : io.fail('upstream_error');
        } finally { slots.give(); }
      },
      stop() { stopped = true; stopper.abort(); },
    };
  };
}

async function postJson(url, init) {
  const r = await fetch(url, { method: 'POST', ...init });
  if (!r.ok) throw new Error(`http_${r.status}`);
  return r.json();
}

function whisperEngine(baseUrl, chunkMs = 500, language = 'auto') {
  const transcribe = async (body, signal) => String((await postJson(`${baseUrl}/transcribe`,
    { headers: { 'content-type': 'application/octet-stream', 'x-lang': language }, body, signal })).text ?? '').trim();
  return buffered({ baseUrl, chunkMs, minLiveMs: 600, slots: createSlots(2), live: (a, _s, signal) => transcribe(a, signal()), final: transcribe });
}

// Live text the way Qwen's qwen-asr package does it: the whole phrase is transcribed again for every `chunkMs` of new
// audio, with the previous answer minus its last 5 tokens forced as the start. The final text forces nothing.
// Needs qwen3_asr_continue.jinja as chat template: the model's own template drops the assistant's start.
function qwenEngine(baseUrl, chunkMs = 1000, model = 'qwen3-asr') {
  const post = (path, body, signal) => postJson(baseUrl + path, { headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), signal });
  async function transcribe(pcm, start, maxTokens, signal) {
    const messages = [{ role: 'system', content: '' }, { role: 'user', content: [{ type: 'audio_url', audio_url: { url: wavDataUrl(pcm) } }] }];
    const body = { model, messages, temperature: 0, max_tokens: maxTokens };
    if (start) {
      messages.push({ role: 'assistant', content: start });
      Object.assign(body, { add_generation_prompt: false, continue_final_message: true });
    }
    return start + String((await post('/v1/chat/completions', body, signal)).choices?.[0]?.message?.content ?? '');
  }
  async function rollback(raw, signal) {
    if (!raw) return '';
    const { tokens } = await post('/tokenize', { model, prompt: raw, add_special_tokens: false }, signal);
    for (let k = 5; tokens.length - k > 0; k++) {
      const { prompt } = await post('/detokenize', { model, tokens: tokens.slice(0, tokens.length - k) }, signal);
      if (!String(prompt).includes('\uFFFD')) return String(prompt); // never cut a character in half
    }
    return '';
  }
  return buffered({
    baseUrl, chunkMs, slots: createSlots(4),
    async live(audio, s, signal) {
      const start = (s.decodes ?? 0) < 2 ? '' : await rollback(s.raw, signal());
      s.raw = await transcribe(audio, start, 64, signal());
      s.decodes = (s.decodes ?? 0) + 1;
      return parseAsr(s.raw);
    },
    final: async (audio, signal) => parseAsr(await transcribe(audio, '', 384, signal)),
  });
}

// "language Spanish<asr_text>…" → the text. "language None" (no speech) → no text.
const TAG = '<asr_text>';
export function parseAsr(raw) {
  const s = String(raw ?? ''), at = s.indexOf(TAG);
  if (at < 0) return /^\s*language\b/i.test(s) ? '' : fixRepeats(s.trim());
  if (/language\s+none/i.test(s.slice(0, at))) return '';
  return fixRepeats(s.slice(at + TAG.length).replace(/language\s+\S+?<asr_text>/g, ' ').replace(/\s{2,}/g, ' ').trim());
}

// A model stuck in a loop: a character or short pattern repeated 20 times or more is left once, as qwen-asr does.
export function fixRepeats(text, thresh = 20, maxLen = 20) {
  let out = '';
  for (let i = 0; i < text.length; ) {
    let n = 1;
    while (i + n < text.length && text[i + n] === text[i]) n++;
    out += n > thresh ? text[i] : text.slice(i, i + n);
    i += n;
  }
  return fixPatterns(out, thresh, maxLen);
}

function fixPatterns(s, thresh, maxLen) {
  const n = s.length;
  for (let i = 0; i <= n - thresh * 2; i++) {
    for (let k = 1; k <= maxLen && i + k * thresh <= n; k++) {
      const pattern = s.slice(i, i + k);
      let rep = 1;
      while (rep < thresh && s.slice(i + rep * k, i + rep * k + k) === pattern) rep++;
      if (rep < thresh) continue;
      let end = i + thresh * k;
      while (end + k <= n && s.slice(end, end + k) === pattern) end += k;
      return s.slice(0, i) + pattern + fixPatterns(s.slice(end), thresh, maxLen);
    }
  }
  return s;
}

function wavDataUrl(pcm) {
  const h = Buffer.alloc(44);
  h.write('RIFF', 0); h.writeUInt32LE(36 + pcm.length, 4); h.write('WAVEfmt ', 8);
  h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20); h.writeUInt16LE(1, 22); h.writeUInt32LE(16_000, 24);
  h.writeUInt32LE(BYTES_PER_SECOND, 28); h.writeUInt16LE(2, 32); h.writeUInt16LE(16, 34);
  h.write('data', 36); h.writeUInt32LE(pcm.length, 40);
  return `data:audio/wav;base64,${Buffer.concat([h, pcm]).toString('base64')}`;
}

// ── The client's side ──
export function serve(engine, port) {
  const wss = new WebSocketServer({ host: '127.0.0.1', port, maxPayload: 64 * 1024 });
  wss.on('connection', (client) => {
    let ready = false, closed = false;
    const queue = []; // audio that arrives before the engine is ready waits in order
    const send = (obj) => { if (!closed && client.readyState === WebSocket.OPEN) client.send(JSON.stringify(obj)); };
    const close = (error) => {
      if (closed) return;
      if (error) send({ type: 'error', error });
      closed = true; client.close(); phrase?.stop();
    };
    const deliver = (m) => (m.type === 'input_audio_buffer.append' ? phrase.audio(m.audio) : phrase.commit());
    const phrase = engine({
      ready() { if (closed || ready) return; ready = true; queue.splice(0).forEach(deliver); send({ type: 'ready' }); },
      text: (text) => send({ type: 'transcription.text', text }),
      delta: (delta) => send({ type: 'transcription.delta', delta }),
      done(text) { send({ type: 'transcription.done', text }); close(); },
      fail: close,
    });
    client.on('message', (raw) => {
      let m;
      try { m = JSON.parse(String(raw)); } catch { return close('bad_message'); }
      const ok = (m.type === 'input_audio_buffer.append' && typeof m.audio === 'string') || (m.type === 'input_audio_buffer.commit' && m.final === true);
      if (!ok) close('bad_message');
      else if (ready) deliver(m);
      else if (queue.length < MAX_QUEUED) queue.push(m);
      else close('not_ready');
    });
    client.on('close', () => close());
    client.on('error', () => close());
  });
  return wss;
}

export const engines = { fabric: fabricEngine, voxtral: voxtralEngine, qwen: qwenEngine, whisper: whisperEngine };

if (import.meta.url === `file://${process.argv[1]}`) {
  const [name, url, chunkMs, language] = process.argv.slice(2);
  if (!engines[name] || !url) { console.error('usage: node gateway.mjs fabric|voxtral|qwen|whisper <url> [chunkMs] [language]'); process.exit(2); }
  const port = Number(process.env.PORT ?? 8799);
  const engine = name === 'qwen' || name === 'whisper' ? engines[name](url, chunkMs ? Number(chunkMs) : undefined, language) : engines[name](url);
  serve(engine, port).on('listening', () => console.log(`${name} ${url} on ws://127.0.0.1:${port}`));
}
