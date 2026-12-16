// PCM 16 kHz → Silero VAD → Whisper per segmen atau Zipformer streaming.

const LIB = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
const MODELS = {
  base: ["onnx-community/whisper-base", "27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c"],
  small: ["onnx-community/whisper-small", "36050c46d777d46dc4b5f43f6d90574fc38f8732"],
};
const RATE = 16000;
const FRAME = 512;                 // 32 ms, ukuran yang diminta Silero VAD
const CONTEXT = 64;                // Silero v5 butuh 64 sampel sebelumnya
const PREROLL = RATE * 0.3;
const HANGOVER = RATE * 0.55;      // hening selama ini = kalimat dianggap selesai
const POSTROLL = RATE * 0.2;
const MAX_SEGMENT = RATE * 12;
const MIN_VOICE = 6;               // frame ucapan minimum, supaya batuk/klik tidak ikut
const DRAFT_STEP = RATE * 0.6;
// Kalimat yang sering "dikarang" Whisper saat audionya hampir hening.
const INVENTED = /^\W*(terima kasih (telah|sudah) menonton.*|jangan lupa (like|subscribe).*|thanks? (you )?for watching.*|subtitles? by.*|.*amara\.org.*|\[.*\]|\(.*\))\W*$/i;

let lib, vadModel, engine, live = null;
const post = (type, data = {}) => self.postMessage({ type, ...data });

async function ask(path, body) {
  const response = await fetch(path, { method: "POST", body });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

async function load({ size, where, language }) {
  const streaming = size === "zipformer";
  const browser = !streaming && ["gpu", "cpu"].includes(where);
  const server = browser ? {} : await fetch("engine").then((r) => r.json()).catch(() => ({}));
  if (streaming && !server.zipformer) throw new Error("zipformer-unavailable");
  if (!streaming && where === "python" && !server.available) throw new Error("python-unavailable");
  const local = streaming || server.available;
  if (!local && engine?.size === size && engine.where === where && engine.dispose) return;

  lib ??= await import(LIB);
  const { env, AutoModel } = lib;
  env.allowLocalModels = false;
  env.backends.onnx.wasm.numThreads = self.crossOriginIsolated ? Math.min(6, Math.max(1, navigator.hardwareConcurrency >> 1)) : 1;
  vadModel ??= await AutoModel.from_pretrained("onnx-community/silero-vad", { config: { model_type: "custom" }, dtype: "fp32", device: "wasm" });
  await engine?.dispose?.();
  engine = null;
  engine = local ? await loadLocal(size, where, language) : await loadInBrowser(size, where);
  Object.assign(engine, { size, where, streaming });
}

async function loadLocal(size, where, language) {
  post("loading", { size });
  const device = where === "python" ? "cpu" : "auto";
  const info = await ask(`engine/load?size=${size}&language=${language}&device=${device}`);
  const label = info.device === "cuda" ? "GPU NVIDIA (Python)" : "CPU (Python)";
  const path = `engine/transcribe?size=${size}&device=${info.device}`;
  return {
    ...info, label,
    run: async (audio, lang, final) =>
      (await ask(`${path}&language=${lang}&final=${final ? 1 : 0}`, audio)).text,
  };
}

async function loadInBrowser(size, where) {
  const { env, pipeline } = lib;
  const adapter = where === "cpu" ? null : await navigator.gpu?.requestAdapter().catch(() => null);
  const choices = [{ device: "wasm", dtype: "q8" }];
  if (adapter && !adapter.info?.isFallbackAdapter) {
    if (env.backends.onnx.webgpu) env.backends.onnx.webgpu.adapter = adapter;
    // Jangan pakai fp16: di GPU Intel hasilnya teks acak.
    choices.unshift({ device: "webgpu", dtype: { encoder_model: "fp32", decoder_model_merged: "q4" } });
  }
  const [name, revision] = MODELS[size];
  for (const choice of choices) {
    const files = new Map();
    try {
      const model = await pipeline("automatic-speech-recognition", name, {
        ...choice, revision,
        progress_callback: (p) => {
          if (p.status !== "progress" || !p.file?.endsWith(".onnx")) return;
          files.set(p.file, [p.loaded, p.total]);
          const sum = (i) => [...files.values()].reduce((a, f) => a + f[i], 0);
          post("progress", { loaded: sum(0), total: sum(1) });
        },
      });
      post("warming");
      await model(new Float32Array(RATE), { language: "en", task: "transcribe", max_new_tokens: 4 });
      return {
        label: choice.device === "webgpu" ? `GPU ${adapter.info?.vendor || ""} (browser)` : "CPU (browser)",
        dispose: () => model.dispose().catch((error) => console.warn("Model disposal failed", error)),
        run: async (audio, language) => (await model(audio, {
          language, task: "transcribe", return_timestamps: false,
          max_new_tokens: Math.ceil(audio.length / RATE * 10) + 12,
        })).text,
      };
    } catch (error) {
      if (choice === choices.at(-1)) throw error;
      console.warn("WebGPU gagal, pindah ke CPU.", error);
      post("fallback");
    }
  }
}

/* ---------- VAD ---------- */
async function voiceProbability(s, frame) {
  const input = new Float32Array(CONTEXT + FRAME);
  input.set(s.context);
  input.set(frame, CONTEXT);
  s.context = frame.slice(-CONTEXT);
  const { Tensor } = lib;
  const out = await vadModel({
    input: new Tensor("float32", input, [1, input.length]),
    sr: new Tensor("int64", [BigInt(RATE)], []),
    state: s.vadState,
  });
  s.vadState = out.stateN;
  return out.output.data[0];
}

function newSegment(start) {
  return { start, probs: [], lastVoice: start, drafted: start };
}
const voicedFrames = (seg) => seg.probs.filter((f) => f.p > 0.5).length;

function closeSegment(s, end) {
  const seg = s.seg;
  s.seg = null;
  // Pertahankan objek yang sama bila draf Zipformer masih memperbarui posisi sampel.
  seg.end = end;
  if (voicedFrames(seg) >= MIN_VOICE) s.ready.push(seg);
  else post("clear");
}

function advance(s, p, at) {
  if (!s.seg) {
    if (p <= 0.5) return;
    s.seg = newSegment(Math.max(s.committed, at - PREROLL));
  }
  const seg = s.seg;
  const next = at + FRAME;
  seg.probs.push({ at, p });
  if (p > 0.35) seg.lastVoice = next;
  if (next - seg.lastVoice >= HANGOVER) {
    s.committed = seg.lastVoice + POSTROLL;
    closeSegment(s, s.committed);
  } else if (next - seg.start >= MAX_SEGMENT) {
    // Kedua model memotong maju, tanpa mengirim ulang bingkai yang sudah diproses.
    s.committed = next;
    closeSegment(s, next);
  }
}

async function streamText(s, seg, end, final) {
  const from = seg.drafted;
  const query = new URLSearchParams({
    session: s.session, language: s.language, offset: from - seg.start, final: final ? 1 : 0,
  });
  const audio = s.audio.slice(from - s.base, end - s.base);
  const result = await ask("engine/stream?" + query, audio);
  return result.text;
}

function cancelStream(s) {
  if (!s?.session) return;
  ask("engine/cancel?session=" + s.session).catch((error) => console.warn("Stream cleanup failed", error));
}

async function recognize(s, seg, end, final) {
  const text = engine.streaming ? await streamText(s, seg, end, final)
    : await engine.run(s.audio.slice(seg.start - s.base, end - s.base), s.language, final);
  if (!engine.streaming && INVENTED.test(text.trim())) return [];
  const words = text.trim().split(/\s+/).filter((w) => /[\p{L}\p{N}]/u.test(w));
  // Whisper kadang macet mengulang satu kata; sisakan dua.
  const clean = engine.streaming ? words : words.filter((w, i) => !(i > 1 && w === words[i - 1] && w === words[i - 2]));
  return timed(clean, seg, end);
}
// Kata disebar di bagian yang benar-benar ada ucapannya, sebanding dengan panjang kata.
function timed(words, seg, end) {
  const voiced = seg.probs.filter((f) => f.p > 0.35 && f.at < end).map((f) => f.at + FRAME);
  const total = words.reduce((sum, w) => sum + w.length + 1, 0);
  let seen = 0;
  return words.map((text) => {
    seen += text.length + 1;
    const at = voiced[Math.max(0, Math.ceil(seen / total * voiced.length) - 1)] ?? end;
    return { text, t: at / RATE };
  });
}

async function transcribeSegment(s, seg, end, final) {
  const started = performance.now();
  const words = await recognize(s, seg, end, final);
  if (live !== s) return cancelStream(s);
  const ms = performance.now() - started;
  post("work", { ms });
  if (!final) {
    s.draftCost = ms / 1000 * RATE;
    seg.drafted = end;
    const draft = words.map((w) => w.text).join(" ");
    if (!draft || draft === seg.text) return;
    seg.text = draft;
  }
  const voiced = seg.probs.filter((frame) => frame.p > 0.35 && frame.at < end);
  post(final ? "commit" : "partial", {
    words, ms, start: seg.start / RATE, to: end / RATE,
    voiceStart: voiced[0].at / RATE,
    voiceEnd: Math.min(end, voiced.at(-1).at + FRAME) / RATE,
  });
}

function needsDraft(s) {
  const seg = s.seg;
  if (!seg) return false;
  if (engine.streaming) {
    const end = Math.min(s.vadAt, seg.lastVoice + POSTROLL);
    return voicedFrames(seg) >= MIN_VOICE && end - seg.drafted >= RATE * 0.08;
  }
  if (voicedFrames(seg) < 10) return false;
  // Jangan ulangi inferensi untuk jeda saat menunggu akhir ujaran.
  if (s.vadAt - seg.lastVoice >= 0.16 * RATE) return false;
  // Menjelang batas paksa, jangan menunda final dengan draf yang belum sempat selesai.
  if (s.vadAt - seg.start + s.draftCost >= MAX_SEGMENT) return false;
  return seg.lastVoice - seg.drafted >= Math.max(DRAFT_STEP, s.draftCost);
}

async function detectSpeech(s) {
  while (s.vadAt + FRAME <= s.end && live === s) {
    const i = s.vadAt - s.base;
    const p = await voiceProbability(s, s.audio.slice(i, i + FRAME));
    if (live !== s) return;
    advance(s, p, s.vadAt);
    s.vadAt += FRAME;
  }
}

// VAD tetap berjalan selama permintaan ASR. Hanya satu draf diproses pada satu waktu.
async function pump(s) {
  if (s.detecting) return;
  s.detecting = true;
  try {
    await detectSpeech(s);
    if (live !== s) return;
    if (s.stopping && s.seg) closeSegment(s, s.end);
    const speaking = Boolean(s.seg);
    if (s.speaking !== speaking) {
      s.speaking = speaking;
      post("speech", { speaking });
    }
  } finally {
    s.detecting = false;
  }
  if (s.busy) return;
  s.busy = true;
  try {
    await decode(s);
  } finally {
    s.busy = false;
  }
}

async function decode(s) {
  while (live === s && !s.detecting) {
    if (s.ready.length) {
      const seg = s.ready.shift();
      await transcribeSegment(s, seg, seg.end, true);
    } else if (needsDraft(s)) {
      const end = Math.min(s.vadAt, s.seg.lastVoice + POSTROLL);
      await transcribeSegment(s, s.seg, end, false);
    } else {
      if (s.stopping) {
        live = null;
        post("done");
      }
      return;
    }
  }
}

function append(s, chunk) {
  const keepFrom = Math.min(s.vadAt - PREROLL, s.seg?.start ?? Infinity, ...s.ready.map((r) => r.start));
  const used = s.end - s.base;
  if (used + chunk.length > s.audio.length) {
    const drop = Math.max(0, Math.floor(keepFrom) - s.base);
    const kept = s.audio.subarray(drop, used);
    const next = kept.length + chunk.length > s.audio.length / 2 ? new Float32Array(s.audio.length * 2) : new Float32Array(s.audio.length);
    next.set(kept);
    s.audio = next;
    s.base += drop;
  }
  s.audio.set(chunk, s.end - s.base);
  s.end += chunk.length;
}

self.onmessage = async ({ data }) => {
  const session = live;
  try {
    if (data.type === "load") {
      await load(data);
      const { label, size, draft = size, threads, checkpoint } = engine;
      post("ready", { label, size, draft, threads, checkpoint });
    } else if (data.type === "start") {
      live = {
        session: engine.streaming ? crypto.randomUUID() : null,
        language: data.language, audio: new Float32Array(RATE * 60), base: 0, end: 0, vadAt: 0, committed: 0,
        seg: null, ready: [], draftCost: 0, stopping: false, busy: false, detecting: false, speaking: false,
        context: new Float32Array(CONTEXT), vadState: new lib.Tensor("float32", new Float32Array(256), [2, 1, 128]),
      };
    } else if (data.type === "audio" && live) {
      append(live, new Float32Array(data.audio));
      await pump(live);
    } else if (data.type === "stop" && live) {
      live.stopping = true;
      await pump(live);
    } else if (data.type === "cancel") {
      cancelStream(live);
      live = null;
    }
  } catch (error) {
    if (live !== session) return;
    cancelStream(session);
    live = null;
    post("error", { detail: String(error?.message || error) });
  }
};
