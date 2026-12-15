// Pengenal suara real-time yang jalan di browser (tanpa API speech recognition eksternal).
// Audio 16 kHz -> Silero VAD (mana yang ucapan) -> Whisper (ucapan jadi teks) -> kata + perkiraan waktunya.
// Whisper jalan di server lokal (faster-whisper) kalau terpasang, atau di browser ini kalau tidak.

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

// where: "auto" (server lokal, lalu browser) | "gpu" | "cpu" (keduanya di browser)
async function load({ size: wanted, where }) {
  if (engine && engine.wanted === wanted && engine.where === where) return;
  const local = where === "auto" && await fetch("engine").then((r) => r.json()).then((r) => r.available, () => false);
  // Di browser, Small terlalu lambat untuk kebanyakan laptop.
  const size = wanted === "auto" ? (local ? "small" : "base") : wanted;
  lib ??= await import(LIB);
  const { env, AutoModel } = lib;
  env.allowLocalModels = false;
  env.backends.onnx.wasm.numThreads = self.crossOriginIsolated ? Math.min(6, Math.max(1, navigator.hardwareConcurrency >> 1)) : 1;
  vadModel ??= await AutoModel.from_pretrained("onnx-community/silero-vad", { config: { model_type: "custom" }, dtype: "fp32", device: "wasm" });

  await engine?.dispose?.();
  engine = null;
  if (local) {
    post("loading");
    const info = await ask("engine/load?size=" + size);
    engine = {
      draft: info.draft,
      label: info.device === "cuda" ? "GPU NVIDIA (Python)" : "CPU (Python)",
      run: async (audio, language, final) =>
        (await ask(`engine/transcribe?language=${language}&final=${final ? 1 : 0}`, audio)).text,
    };
  } else {
    engine = await loadInBrowser(size, where);
  }
  Object.assign(engine, { size, wanted, where });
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
        dispose: () => model.dispose().catch(() => {}),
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
  if (voicedFrames(seg) >= MIN_VOICE) s.ready.push({ ...seg, end });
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
    s.committed = Math.min(next, seg.lastVoice + RATE * 0.2);
    closeSegment(s, s.committed);
  } else if (next - seg.start >= MAX_SEGMENT) {
    // Bicara terus tanpa jeda: potong di titik paling sepi dalam 2,5 detik terakhir.
    const tail = seg.probs.filter((f) => f.at > next - RATE * 2.5);
    const cut = tail.reduce((a, b) => (b.p < a.p ? b : a)).at + FRAME / 2;
    const rest = seg.probs.filter((f) => f.at >= cut);
    seg.probs = seg.probs.filter((f) => f.at < cut);
    s.committed = cut;
    closeSegment(s, cut);
    s.seg = { ...newSegment(cut), probs: rest, lastVoice: next };
  }
}

/* ---------- Whisper ---------- */
async function recognize(s, seg, end, final) {
  const text = await engine.run(s.audio.slice(seg.start - s.base, end - s.base), s.language, final);
  if (INVENTED.test(text.trim())) return [];
  const words = text.trim().split(/\s+/).filter((w) => /[\p{L}\p{N}]/u.test(w));
  // Whisper kadang macet mengulang satu kata; sisakan dua.
  return timed(words.filter((w, i) => !(i > 1 && w === words[i - 1] && w === words[i - 2])), seg, end);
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

async function pump(s) {
  if (s.busy) return;
  s.busy = true;
  try {
    while (live === s) {
      while (s.vadAt + FRAME <= s.end && live === s) {
        const i = s.vadAt - s.base;
        const p = await voiceProbability(s, s.audio.slice(i, i + FRAME));
        advance(s, p, s.vadAt);
        s.vadAt += FRAME;
      }
      if (live !== s) return;
      if (s.stopping && s.seg && !s.ready.length) closeSegment(s, s.vadAt);
      const started = performance.now();
      if (s.ready.length) {
        const seg = s.ready.shift();
        const words = await recognize(s, seg, seg.end, true);
        if (live === s) post("commit", { words, start: seg.start / RATE, to: seg.end / RATE, ms: performance.now() - started });
      } else if (s.seg && voicedFrames(s.seg) >= 10 && s.vadAt - s.seg.drafted >= Math.max(DRAFT_STEP, s.draftCost)) {
        const seg = s.seg, to = s.vadAt;
        const words = await recognize(s, seg, to, false);
        s.draftCost = (performance.now() - started) / 1000 * RATE;
        seg.drafted = to;
        if (live === s) post("partial", { words, to: to / RATE, ms: performance.now() - started });
      } else if (s.stopping) {
        live = null;
        post("done");
        return;
      } else return;
    }
  } catch (error) {
    if (live === s) {
      live = null;
      post("error", { detail: String(error?.message || error) });
    }
  } finally {
    s.busy = false;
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
  try {
    if (data.type === "load") {
      await load(data);
      post("ready", { label: engine.label, size: engine.size, draft: engine.draft || engine.size });
    } else if (data.type === "start") {
      live = {
        language: data.language, audio: new Float32Array(RATE * 60), base: 0, end: 0, vadAt: 0, committed: 0,
        seg: null, ready: [], draftCost: 0, stopping: false, busy: false,
        context: new Float32Array(CONTEXT), vadState: new lib.Tensor("float32", new Float32Array(256), [2, 1, 128]),
      };
    } else if (data.type === "audio" && live) {
      append(live, new Float32Array(data.audio));
      await pump(live);
    } else if (data.type === "stop" && live) {
      live.stopping = true;
      await pump(live);
    } else if (data.type === "cancel") {
      live = null;
    }
  } catch (error) {
    post("error", { detail: String(error?.message || error) });
  }
};
