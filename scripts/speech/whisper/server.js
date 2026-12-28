// Whisper through @qvac/asr-ggml on Bare: POST /transcribe with raw PCM16 mono 16 kHz -> {"text","ms"}.
// Optional headers: x-lang (auto|es|en|…), x-prompt (initial prompt, base64 UTF-8).
// Environment: WHISPER_MODEL, VAD_MODEL (empty: no VAD), PORT, HOST, POOL (instances).
const http = require('bare-http1')
const Buffer = require('bare-buffer')
const process = require('bare-process')
const ASRGgml = require('@qvac/asr-ggml')

const env = process.env
const PORT = Number(env.PORT || 8022)
const HOST = env.HOST || '127.0.0.1'
const POOL = Number(env.POOL || 1)
const VAD = env.VAD_MODEL || ''
const LANG = env.LANG_DEFAULT || 'auto'

function config (lang, prompt) {
  const wc = { language: lang, audio_format: 's16le', temperature: 0.0, suppress_nst: true, no_timestamps: true }
  if (VAD) wc.vad_model_path = VAD
  if (prompt) wc.initial_prompt = prompt
  if (env.NO_SPEECH) wc.no_speech_thold = Number(env.NO_SPEECH)
  if (env.BEAM) wc.beam_search_beam_size = Number(env.BEAM)
  return { engine: 'whisper', contextParams: { model: env.WHISPER_MODEL, use_gpu: true, flash_attn: true }, whisperConfig: wc }
}

const free = []
const waiting = []
function take () { return free.length ? Promise.resolve(free.pop()) : new Promise((r) => waiting.push(r)) }
function give (m) { const w = waiting.shift(); if (w) w(m); else free.push(m) }

async function transcribe (m, pcm, lang, prompt) {
  const want = lang + '\u0000' + (prompt || '')
  if (m.cur !== want) { await m.asr.reload({ whisperConfig: config(lang, prompt).whisperConfig }); m.cur = want }
  const res = await m.asr.run([pcm])
  const parts = []
  await res.onUpdate((out) => { for (const s of (Array.isArray(out) ? out : [out])) if (s && typeof s.text === 'string') parts.push(s.text) }).await()
  return parts.join('').replace(/\s+/g, ' ').trim()
}

async function main () {
  for (let i = 0; i < POOL; i++) {
    const asr = new ASRGgml({ files: { model: env.WHISPER_MODEL }, config: config(LANG, '') })
    await asr.load()
    free.push({ asr, cur: LANG + '\u0000' })
    console.log('instance', i, JSON.stringify(asr.getBackendInfo ? asr.getBackendInfo() : null))
  }
  http.createServer((req, res) => {
    const reply = (code, obj) => { res.statusCode = code; res.setHeader('content-type', 'application/json'); res.end(JSON.stringify(obj)) }
    if (req.method === 'GET' && req.url === '/health') return reply(200, { ok: true })
    if (req.method !== 'POST' || !req.url.startsWith('/transcribe')) return reply(404, { error: 'not_found' })
    const chunks = []
    req.on('data', (c) => chunks.push(c))
    req.on('end', async () => {
      const pcm = new Uint8Array(Buffer.concat(chunks))
      const lang = req.headers['x-lang'] || LANG
      const prompt = req.headers['x-prompt'] ? Buffer.from(req.headers['x-prompt'], 'base64').toString('utf8') : ''
      const m = await take()
      const t0 = Date.now()
      try { reply(200, { text: await transcribe(m, pcm, lang, prompt), ms: Date.now() - t0 }) } catch (e) { reply(500, { error: String(e && e.message || e) }) } finally { give(m) }
    })
  }).listen(PORT, HOST, () => console.log('whisper-server on', HOST + ':' + PORT, 'pool', POOL, 'vad', VAD ? 'yes' : 'no'))
}
main().catch((e) => { console.error(e); process.exit(1) })
