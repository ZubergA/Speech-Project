const RATE = 16_000;
const MAX_WINDOW = RATE * 5;
const FIRST_PREVIEW = Math.round(RATE * 0.85);
const PREVIEW_STEP = Math.round(RATE * 0.65);
const MIN_PHRASE = Math.round(RATE * 1.45);
const PAUSE = Math.round(RATE * 0.45);
const FRAME = RATE / 20;
const SPEECH_FLOOR = 0.000004;
const QUIET_FLOOR = 0.00004;
const MODEL = "Xenova/whisper-tiny";
const MODEL_REVISION = "5332fcc35e32a33b86612b9a57a89be7906102b1";
const loading = new Map();
let webgpuFailed = false;
let live;

function emit(id, type, payload = {}) {
  self.postMessage({ id, type, ...payload });
}

function loadModel(id, device, adapter) {
  if (!loading.has(device)) {
    const task = (async () => {
      const { env, pipeline } = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1");
      env.allowLocalModels = false;
      env.backends.onnx.wasm.numThreads = self.crossOriginIsolated
        ? Math.min(4, self.navigator.hardwareConcurrency || 1)
        : 1;
      if (adapter) env.backends.onnx.webgpu.adapter = adapter;
      const dtype = device === "webgpu" ? "fp16" : "q8";
      const model = await pipeline("automatic-speech-recognition", MODEL, {
        device,
        dtype,
        revision: MODEL_REVISION,
        progress_callback: (progress) => {
          if (progress.status === "progress" && progress.file?.endsWith(".onnx")) {
            emit(id, "progress", { device });
          }
        },
      });
      return { model, device, dtype, adapter: adapter?.info?.vendor || "" };
    })().catch((error) => {
      loading.delete(device);
      throw error;
    });
    loading.set(device, task);
  }
  return loading.get(device);
}

async function getModel(id, preference) {
  if (preference === "gpu") {
    if (!webgpuFailed && navigator.gpu) {
      try {
        const existing = loading.get("webgpu");
        if (existing) return await existing;
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        if (adapter && !adapter.info?.isFallbackAdapter && adapter.features.has("shader-f16")) {
          return await loadModel(id, "webgpu", adapter);
        }
      } catch {
        webgpuFailed = true;
      }
    }
    emit(id, "fallback");
  }
  return loadModel(id, "wasm");
}

function reportEngine(id, engine) {
  emit(id, "engine", { device: engine.device, dtype: engine.dtype, adapter: engine.adapter });
}

async function transcribe(state, samples, options) {
  try {
    return await recognize(state.engine.model, samples, state.language, options);
  } catch (error) {
    if (state.engine.device !== "webgpu") throw error;
    webgpuFailed = true;
    const failed = state.engine;
    if (loading.has("webgpu")) {
      loading.delete("webgpu");
      await failed.model.dispose().catch(() => {});
    }
    emit(state.id, "fallback");
    state.engine = await loadModel(state.id, "wasm");
    reportEngine(state.id, state.engine);
    return recognize(state.engine.model, samples, state.language, options);
  }
}

function energy(samples) {
  let sum = 0;
  for (const value of samples) sum += value * value;
  return sum / samples.length;
}

async function recognize(model, samples, language, { offset = 0, draft = false, file = false } = {}) {
  if (samples.length < RATE / 5 || energy(samples) < SPEECH_FLOOR) return [];
  const duration = samples.length / RATE;
  const result = await model(samples, {
    ...(language && { language }),
    task: "transcribe",
    return_timestamps: !draft,
    num_beams: draft ? 1 : 5,
    ...(draft && { max_new_tokens: Math.max(12, Math.ceil(duration * 10)) }),
    ...(file && { chunk_length_s: 25, stride_length_s: 4 }),
  });
  const chunks = result.chunks?.length ? result.chunks : [{ text: result.text, timestamp: [0, duration] }];
  const seconds = (value) => Math.round((offset + Math.max(0, Math.min(duration, value))) * 100) / 100;
  return chunks.map(({ text, timestamp }) => {
    const start = timestamp?.[0] ?? 0;
    const end = Math.max(start, timestamp?.[1] ?? duration);
    return {
      text: text.replace(/\[BLANK[_ ]AUDIO\]/gi, "").trim(),
      start: seconds(start),
      end: seconds(end),
    };
  }).filter((segment) => segment.text);
}

function liveWindowEnd(buffer, length) {
  if (length < MIN_PHRASE + PAUSE) return 0;
  // Look behind the newest packet so a pause that arrived during inference still counts.
  const frameCount = Math.floor(Math.min(length, MAX_WINDOW) / FRAME);
  const pauseFrames = PAUSE / FRAME;
  const sums = new Float64Array(frameCount + 1);
  const floors = new Float64Array(frameCount + 1);
  floors[0] = Infinity;
  for (let frame = 0; frame < frameCount; frame++) {
    const level = energy(buffer.subarray(frame * FRAME, (frame + 1) * FRAME));
    sums[frame + 1] = sums[frame] + level;
    floors[frame + 1] = Math.min(floors[frame], level);
  }
  for (let start = Math.ceil(MIN_PHRASE / FRAME); start + pauseFrames <= frameCount; start++) {
    const quiet = (sums[start + pauseFrames] - sums[start]) / pauseFrames;
    const speech = sums[start] / start;
    const threshold = Math.max(QUIET_FLOOR, Math.min(0.0015, floors[start] * 2.2, speech * 0.22));
    if (quiet <= threshold) return (start + 3) * FRAME;
  }
  if (length < MAX_WINDOW) return 0;
  let lowest = QUIET_FLOOR;
  let end = MAX_WINDOW;
  for (let frame = frameCount - 16; frame < frameCount; frame++) {
    const level = sums[frame + 1] - sums[frame];
    if (level <= lowest) {
      lowest = level;
      end = frame * FRAME + FRAME / 2;
    }
  }
  return end;
}

function trimLeadingSilence(state) {
  const preroll = FRAME * 5;
  let trim = 0;
  while (trim + FRAME <= state.length && energy(state.buffer.subarray(trim, trim + FRAME)) < SPEECH_FLOOR) {
    trim += FRAME;
  }
  trim = Math.max(0, trim - preroll);
  if (!trim) return;
  state.buffer.copyWithin(0, trim, state.length);
  state.length -= trim;
  state.offset += trim;
}

async function drain(state) {
  if (state.processing) return;
  state.processing = true;
  try {
    while (live === state) {
      if (state.nextPreview === FIRST_PREVIEW && state.length > FIRST_PREVIEW) trimLeadingSilence(state);
      if (state.stopping && !state.length) {
        live = null;
        emit(state.id, "done");
        return;
      }
      const boundary = liveWindowEnd(state.buffer, state.length);
      const commit = Boolean(boundary) || state.stopping;
      if (!commit && state.length < state.nextPreview) return;

      const length = boundary || state.length;
      const audio = state.buffer.slice(0, length);
      const offset = state.offset;
      if (commit) {
        state.buffer.copyWithin(0, length, state.length);
        state.length -= length;
        state.offset += length;
        state.nextPreview = FIRST_PREVIEW;
      } else {
        state.nextPreview = length + PREVIEW_STEP;
      }
      const start = performance.now();
      const segments = await transcribe(state, audio, { offset: offset / RATE, draft: !commit });
      if (!commit) {
        const inferenceSamples = Math.ceil((performance.now() - start) * RATE / 1000);
        state.nextPreview = length + Math.max(PREVIEW_STEP, inferenceSamples);
      }
      if (live === state && (commit || (segments.length && !state.stopping))) {
        emit(state.id, commit ? "commit" : "partial", {
          segments,
          audio_end: (offset + length) / RATE,
          processing_ms: Math.round(performance.now() - start),
        });
      }
    }
  } catch (error) {
    if (live === state) {
      live = null;
      emit(state.id, "error", { detail: error.message });
    }
  } finally {
    state.processing = false;
  }
}

function normalize(text) {
  return text.toLowerCase().replace(/[^\p{L}\p{N}_\s]/gu, " ").trim().replace(/\s+/gu, " ");
}

function align(reference, transcript, includeAlignment) {
  const width = transcript.length + 1;
  let previous = Uint32Array.from({ length: width }, (_, index) => index);
  let current = new Uint32Array(width);
  const trace = includeAlignment ? new Uint8Array(reference.length * transcript.length) : null;
  for (let i = 1; i <= reference.length; i++) {
    current[0] = i;
    for (let j = 1; j < width; j++) {
      const equal = reference[i - 1] === transcript[j - 1];
      const substitute = previous[j - 1] + Number(!equal);
      const remove = previous[j] + 1;
      const insert = current[j - 1] + 1;
      const best = equal ? substitute : Math.min(substitute, remove, insert);
      current[j] = best;
      if (trace) trace[(i - 1) * transcript.length + j - 1] = equal ? 0 : best === substitute ? 1 : best === remove ? 2 : 3;
    }
    [previous, current] = [current, previous];
  }
  const distance = previous[width - 1];
  if (!trace) return distance;
  const operations = ["ok", "sub", "del", "ins"];
  const counts = [0, 0, 0, 0];
  const pairs = [];
  let i = reference.length;
  let j = transcript.length;
  while (i || j) {
    const operation = !i ? 3 : !j ? 2 : trace[(i - 1) * transcript.length + j - 1];
    counts[operation]++;
    pairs.push({
      op: operations[operation],
      ref: operation === 3 ? "" : reference[--i],
      hyp: operation === 2 ? "" : transcript[--j],
    });
  }
  return { distance, counts, pairs: pairs.reverse() };
}

function evaluate(reference, transcript) {
  const normalized_ref = normalize(reference);
  const normalized_hyp = normalize(transcript);
  if (!normalized_ref) throw new Error("The reference transcript must contain at least one word.");
  const refChars = Array.from(normalized_ref);
  const hypChars = Array.from(normalized_hyp);
  if (refChars.length * hypChars.length > 4_000_000 || Math.max(refChars.length, hypChars.length) > 80_000) {
    throw new Error("Use a shorter excerpt to calculate WER and CER.");
  }
  const refWords = normalized_ref.split(" ");
  const hypWords = normalized_hyp ? normalized_hyp.split(" ") : [];
  const { distance, counts, pairs } = align(refWords, hypWords, true);
  const [hits, substitutions, deletions, insertions] = counts;
  const percent = (ratio) => Math.round(ratio * 10_000) / 100;
  return {
    normalized_ref, normalized_hyp,
    wer_pct: percent(distance / refWords.length),
    cer_pct: percent(align(refChars, hypChars, false) / refChars.length),
    mer_pct: percent(distance / (hits + distance)),
    word_accuracy_pct: percent(Math.max(0, 1 - distance / refWords.length)),
    hits, substitutions, deletions, insertions,
    ref_words: refWords.length, hyp_words: hypWords.length, word_alignment: pairs,
  };
}

async function receive(message) {
  const { id, type, language } = message;
  if (type === "evaluate") {
    emit(id, "result", { result: evaluate(message.reference, message.transcript) });
  } else if (type === "file") {
    const state = { id, language, engine: await getModel(id, message.preference) };
    reportEngine(id, state.engine);
    const started = performance.now();
    const segments = await transcribe(state, new Float32Array(message.audio), { file: true });
    emit(id, "result", { result: { segments, processing: performance.now() - started } });
  } else if (type === "start") {
    const state = {
      id, language, engine: null, buffer: new Float32Array(RATE * 30), length: 0, offset: 0,
      nextPreview: FIRST_PREVIEW, processing: false, stopping: false,
    };
    live = state;
    state.engine = await getModel(id, message.preference);
    if (live === state) {
      reportEngine(id, state.engine);
      emit(id, "ready");
    }
  } else if (live?.id === id) {
    if (type === "cancel") {
      live = null;
    } else if (type === "stop") {
      live.stopping = true;
      await drain(live);
    } else if (type === "audio") {
      const audio = new Float32Array(message.audio);
      if (live.length + audio.length > live.buffer.length) {
        live = null;
        throw new Error("The device could not keep up with the audio. The application saved the recording received so far.");
      }
      live.buffer.set(audio, live.length);
      live.length += audio.length;
      await drain(live);
    }
  }
}

self.addEventListener("message", ({ data }) => {
  receive(data).catch((error) => {
    if (live?.id === data.id) live = null;
    emit(data.id, "error", { detail: error.message });
  });
});
