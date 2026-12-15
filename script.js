const liveTranscribeBtn = document.getElementById("liveTranscribeBtn");
const liveTranscript = document.getElementById("liveTranscript");
const liveMeta = document.getElementById("liveMeta");

const recordBtn = document.getElementById("recordBtn");
const recordTimer = document.getElementById("recordTimer");
const fileInput = document.getElementById("fileInput");
const inputPreview = document.getElementById("inputPreview");
const sourceInfo = document.getElementById("sourceInfo");
const modeSelect = document.getElementById("modeSelect");
const modelSizeSelect = document.getElementById("modelSizeSelect");
const languageSelect = document.getElementById("languageSelect");
const referenceInput = document.getElementById("referenceInput");
const runBtn = document.getElementById("runBtn");
const statusBanner = document.getElementById("statusBanner");

const metricsPanel = document.getElementById("metricsPanel");
const copyReportBtn = document.getElementById("copyReportBtn");
const metricsPrompt = document.getElementById("metricsPrompt");
const metricsTableBody = document.getElementById("metricsTableBody");
const diffSection = document.getElementById("diffSection");
const rawDiffTokens = document.getElementById("rawDiffTokens");
const dfDiffTokens = document.getElementById("dfDiffTokens");
const plainTextReport = document.getElementById("plainTextReport");

const cardRaw = document.getElementById("cardRaw");
const rawAudioPlayer = document.getElementById("rawAudioPlayer");
const rawTranscript = document.getElementById("rawTranscript");
const rawMeta = document.getElementById("rawMeta");
const rawSegments = document.getElementById("rawSegments");

const cardDf = document.getElementById("cardDf");
const dfAudioPlayer = document.getElementById("dfAudioPlayer");
const dfDownloadLink = document.getElementById("dfDownloadLink");
const dfTranscript = document.getElementById("dfTranscript");
const dfMeta = document.getElementById("dfMeta");
const dfSegments = document.getElementById("dfSegments");

let currentAudioBlob = null;
let currentFilename = "audio.webm";
let previewObjectUrl = null;
let mediaRecorder = null;
let mediaStream = null;
let recordedChunks = [];
let timerInterval = null;
let recordStartMs = 0;
let lastPayload = null;

// Live WebSocket streaming state
let ws = null;
let liveAudioCtx = null;
let liveSourceNode = null;
let liveProcessorNode = null;
let liveTranscribe = null;
let liveSamples = [];
let isTranscribeing = false;

function setStatus(message, type) {
  statusBanner.textContent = message;
  statusBanner.className = "status" + (type ? " " + type : "");
}

function formatTimer(ms) {
  const totalSec = Math.floor(ms / 1000);
  const mins = String(Math.floor(totalSec / 60)).padStart(2, "0");
  const secs = String(totalSec % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

function setSelectedAudio(blob, filename, label) {
  currentAudioBlob = blob;
  currentFilename = filename;
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }
  previewObjectUrl = URL.createObjectURL(blob);
  inputPreview.src = previewObjectUrl;
  inputPreview.load();
  sourceInfo.textContent = label;
  runBtn.disabled = false;
  setStatus("", "");
}

function float32ToWavBlob(samples, sampleRate) {
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

async function stopLiveTranscribe() {
  isTranscribeing = false;
  liveTranscribeBtn.textContent = "Live Transcribe";
  liveTranscribeBtn.classList.remove("recording");
  recordBtn.disabled = false;

  if (liveProcessorNode) {
    liveProcessorNode.disconnect();
    liveProcessorNode.onaudioprocess = null;
    liveProcessorNode = null;
  }
  if (liveSourceNode) {
    liveSourceNode.disconnect();
    liveSourceNode = null;
  }
  if (liveTranscribe) {
    liveTranscribe.getTracks().forEach((t) => t.stop());
    liveTranscribe = null;
  }
  const sr = liveAudioCtx ? liveAudioCtx.sampleRate : 16000;
  if (liveAudioCtx) {
    await liveAudioCtx.close().catch(() => {});
    liveAudioCtx = null;
  }

  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "stop" }));
  }

  const totalLen = liveSamples.reduce((acc, arr) => acc + arr.length, 0);
  if (totalLen > 0) {
    const merged = new Float32Array(totalLen);
    let pos = 0;
    for (const arr of liveSamples) {
      merged.set(arr, pos);
      pos += arr.length;
    }
    const wavBlob = float32ToWavBlob(merged, sr);
    setSelectedAudio(
      wavBlob,
      "live_transcription.wav",
      `Live transcription (${(totalLen / sr).toFixed(1)}s, ${(wavBlob.size / 1024).toFixed(1)} KB)`
    );
  }
  liveSamples = [];
  liveMeta.textContent = "Stopped";
}

liveTranscribeBtn.addEventListener("click", async () => {
  if (isTranscribeing) {
    await stopLiveTranscribe();
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("Microphone streaming is not supported in this browser.", "error");
    return;
  }

  try {
    liveTranscribe = await navigator.mediaDevices.getUserMedia({ audio: true });
    liveAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const actualRate = liveAudioCtx.sampleRate;
    const useDf = modeSelect.value === "faster_whisper_df";

    const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${wsProto}//${window.location.host}/ws/transcribe`);
    liveSamples = [];
    liveTranscript.textContent = "Listening...";
    liveMeta.textContent = "Connecting...";

    ws.onopen = () => {
      ws.send(
        JSON.stringify({
          type: "start",
          model_size: modelSizeSelect.value,
          language: languageSelect.value,
          use_df: useDf,
          sample_rate: actualRate,
        })
      );
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "ready") {
        liveMeta.textContent = `Transcribeing (${msg.model_size}, ${msg.sample_rate} Hz)`;
      } else if (msg.type === "partial" || msg.type === "final") {
        liveTranscript.textContent = msg.text || "(Listening...)";
        liveMeta.textContent = `${msg.type} | total: ${msg.total_ms} ms | lang: ${msg.language || "?"}`;
      } else if (msg.type === "error") {
        setStatus(`Transcribe error: ${msg.detail}`, "error");
      }
    };

    ws.onerror = () => {
      setStatus("WebSocket connection error.", "error");
    };

    liveSourceNode = liveAudioCtx.createMediaStreamSource(liveTranscribe);
    liveProcessorNode = liveAudioCtx.createScriptProcessor(4096, 1, 1);
    liveProcessorNode.onaudioprocess = (e) => {
      if (!isTranscribeing || !ws || ws.readyState !== WebSocket.OPEN) return;
      const input = e.inputBuffer.getChannelData(0);
      const copy = new Float32Array(input.length);
      copy.set(input);
      liveSamples.push(copy);
      ws.send(copy.buffer);
    };

    liveSourceNode.connect(liveProcessorNode);
    liveProcessorNode.connect(liveAudioCtx.destination);

    isTranscribeing = true;
    recordBtn.disabled = true;
    liveTranscribeBtn.textContent = "Stop Transcribing";
    liveTranscribeBtn.classList.add("recording");
    setStatus("Live transcribing active. Speak into your microphone...", "info");
  } catch (err) {
    await stopLiveTranscribe();
    setStatus(`Live transcribe error: ${err.message}`, "error");
  }
});

function stopRecordingCleanup() {
  if (timerInterval) {
    clearInterval(timerInterval);
    timerInterval = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
  }
  recordBtn.textContent = "Record Clip";
  recordBtn.classList.remove("recording");
}

recordBtn.addEventListener("click", async () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("Microphone recording is not supported in this browser.", "error");
    return;
  }

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    mediaRecorder = new MediaRecorder(mediaStream);

    mediaRecorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        recordedChunks.push(event.data);
      }
    };

    mediaRecorder.onstop = () => {
      const mimeType = mediaRecorder.mimeType || "audio/webm";
      const ext = mimeType.includes("ogg") ? "ogg" : mimeType.includes("mp4") ? "mp4" : "webm";
      const blob = new Blob(recordedChunks, { type: mimeType });
      const elapsed = formatTimer(Date.now() - recordStartMs);
      stopRecordingCleanup();
      setSelectedAudio(blob, `mic_recording.${ext}`, `Mic recording (${elapsed}, ${(blob.size / 1024).toFixed(1)} KB)`);
    };

    recordStartMs = Date.now();
    recordTimer.textContent = "00:00";
    timerInterval = setInterval(() => {
      recordTimer.textContent = formatTimer(Date.now() - recordStartMs);
    }, 250);

    mediaRecorder.start();
    recordBtn.textContent = "Stop Recording";
    recordBtn.classList.add("recording");
    setStatus("Recording from microphone...", "info");
  } catch (err) {
    stopRecordingCleanup();
    setStatus(`Microphone error: ${err.message}`, "error");
  }
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files && fileInput.files[0];
  if (!file) return;
  setSelectedAudio(file, file.name, `File: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`);
});

function renderSegments(listEl, segments) {
  listEl.innerHTML = "";
  if (!segments || segments.length === 0) {
    const li = document.createElement("li");
    li.textContent = "No segments.";
    listEl.appendChild(li);
    return;
  }
  for (const seg of segments) {
    const li = document.createElement("li");
    const ts = document.createElement("span");
    ts.className = "ts";
    ts.textContent = `[${seg.start.toFixed(2)}s - ${seg.end.toFixed(2)}s]`;
    li.appendChild(ts);
    li.appendChild(document.createTextNode(seg.text || "(empty)"));
    listEl.appendChild(li);
  }
}

function renderModelCard(opts) {
  const { card, audioEl, transcriptEl, metaEl, segmentsEl, data, audioUrl, isDf, downloadLink } = opts;
  if (!data) {
    card.classList.add("inactive");
    audioEl.removeAttribute("src");
    audioEl.load();
    if (downloadLink) downloadLink.style.display = "none";
    transcriptEl.textContent = "Skipped in current mode.";
    metaEl.textContent = "";
    segmentsEl.innerHTML = "";
    return;
  }

  card.classList.remove("inactive");
  if (audioUrl) {
    audioEl.src = audioUrl;
    if (downloadLink) {
      downloadLink.href = audioUrl;
      downloadLink.style.display = "inline-block";
    }
  }

  transcriptEl.textContent = data.text ? data.text : "(No speech detected)";

  const lang = data.language || "unknown";
  const prob = typeof data.language_probability === "number"
    ? `${(data.language_probability * 100).toFixed(1)}%`
    : "-";

  const metaParts = [`lang: ${lang} (${prob})`];
  if (isDf) {
    metaParts.push(`denoise: ${data.denoise_ms} ms`);
  }
  metaParts.push(`transcribe: ${data.transcribe_ms} ms`);
  metaParts.push(`total: ${data.total_ms} ms`);
  metaEl.textContent = metaParts.join(" | ");

  renderSegments(segmentsEl, data.segments);
}

function normalizeText(text) {
  return (text || "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}_\s]/gu, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .join(" ");
}

function levenshteinAlign(refItems, hypItems) {
  const n = refItems.length;
  const m = hypItems.length;
  const dp = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
  const bp = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(""));

  for (let i = 1; i <= n; i++) {
    dp[i][0] = i;
    bp[i][0] = "del";
  }
  for (let j = 1; j <= m; j++) {
    dp[0][j] = j;
    bp[0][j] = "ins";
  }

  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      if (refItems[i - 1] === hypItems[j - 1]) {
        dp[i][j] = dp[i - 1][j - 1];
        bp[i][j] = "ok";
      } else {
        const subCost = dp[i - 1][j - 1] + 1;
        const delCost = dp[i - 1][j] + 1;
        const insCost = dp[i][j - 1] + 1;
        const best = Math.min(subCost, delCost, insCost);
        dp[i][j] = best;
        if (best === subCost) {
          bp[i][j] = "sub";
        } else if (best === delCost) {
          bp[i][j] = "del";
        } else {
          bp[i][j] = "ins";
        }
      }
    }
  }

  const alignment = [];
  let subs = 0, dels = 0, ins = 0, hits = 0;
  let i = n, j = m;
  while (i > 0 || j > 0) {
    const op = bp[i][j];
    if (op === "ok") {
      hits++;
      alignment.push({ op: "ok", ref: refItems[i - 1], hyp: hypItems[j - 1] });
      i--; j--;
    } else if (op === "sub") {
      subs++;
      alignment.push({ op: "sub", ref: refItems[i - 1], hyp: hypItems[j - 1] });
      i--; j--;
    } else if (op === "del") {
      dels++;
      alignment.push({ op: "del", ref: refItems[i - 1], hyp: "" });
      i--;
    } else {
      ins++;
      alignment.push({ op: "ins", ref: "", hyp: hypItems[j - 1] });
      j--;
    }
  }
  alignment.reverse();
  return { subs, dels, ins, hits, alignment };
}

function computeTextMetrics(reference, hypothesis) {
  const normRef = normalizeText(reference);
  if (!normRef) return null;
  const normHyp = normalizeText(hypothesis);

  const refWords = normRef.split(" ");
  const hypWords = normHyp ? normHyp.split(" ") : [];
  const wRes = levenshteinAlign(refWords, hypWords);
  const wer = (wRes.subs + wRes.dels + wRes.ins) / refWords.length;
  const merDenom = wRes.hits + wRes.subs + wRes.dels + wRes.ins;
  const mer = merDenom > 0 ? (wRes.subs + wRes.dels + wRes.ins) / merDenom : 0.0;

  const refChars = Array.from(normRef);
  const hypChars = Array.from(normHyp);
  const cRes = levenshteinAlign(refChars, hypChars);
  const cer = (cRes.subs + cRes.dels + cRes.ins) / refChars.length;

  const round2 = (v) => Math.round(v * 100) / 100;
  return {
    normalized_ref: normRef,
    normalized_hyp: normHyp,
    wer_pct: round2(wer * 100),
    cer_pct: round2(cer * 100),
    mer_pct: round2(mer * 100),
    word_accuracy_pct: round2(Math.max(0, 1 - wer) * 100),
    substitutions: wRes.subs,
    deletions: wRes.dels,
    insertions: wRes.ins,
    hits: wRes.hits,
    ref_words: refWords.length,
    hyp_words: hypWords.length,
    word_alignment: wRes.alignment,
  };
}

function fmtNum(val, suffix = "", digits = 2) {
  if (val === null || val === undefined || Number.isNaN(val)) return "-";
  const num = typeof val === "number" ? val.toFixed(digits).replace(/\.00$/, "") : String(val);
  return `${num}${suffix}`;
}

function fmtSignedDelta(a, b, suffix = "", digits = 2, lowerIsBetter = true) {
  if (a === null || a === undefined || b === null || b === undefined) return "-";
  const diff = b - a;
  const sign = diff > 0 ? "+" : "";
  const numStr = diff.toFixed(digits);
  if (Math.abs(diff) < 1e-9) return `0${suffix} (tie)`;
  const dfBetter = lowerIsBetter ? diff < 0 : diff > 0;
  return `${sign}${numStr}${suffix} (${dfBetter ? "DFNet3 better" : "Raw better"})`;
}

function renderDiffBox(containerEl, textMetrics) {
  containerEl.innerHTML = "";
  if (!textMetrics) {
    containerEl.textContent = "Not run in current mode.";
    return;
  }
  if (!textMetrics.word_alignment || textMetrics.word_alignment.length === 0) {
    containerEl.textContent = "(empty)";
    return;
  }
  textMetrics.word_alignment.forEach((step, idx) => {
    if (idx > 0) containerEl.appendChild(document.createTextNode(" "));
    const span = document.createElement("span");
    if (step.op === "ok") {
      span.className = "tok-ok";
      span.textContent = step.hyp;
    } else if (step.op === "sub") {
      span.className = "tok-sub";
      span.textContent = `[${step.ref} -> ${step.hyp}]`;
    } else if (step.op === "del") {
      span.className = "tok-del";
      span.textContent = `[-${step.ref}-]`;
    } else {
      span.className = "tok-ins";
      span.textContent = `[+${step.hyp}+]`;
    }
    containerEl.appendChild(span);
  });
}

function addSectionRow(tbody, title) {
  const tr = document.createElement("tr");
  tr.className = "section-row";
  const td = document.createElement("td");
  td.colSpan = 4;
  td.textContent = title;
  tr.appendChild(td);
  tbody.appendChild(tr);
}

function addMetricRow(tbody, label, rawText, dfText, deltaText, rawClass = "", dfClass = "") {
  const tr = document.createElement("tr");
  const tdLabel = document.createElement("td");
  tdLabel.textContent = label;
  const tdRaw = document.createElement("td");
  tdRaw.className = `num ${rawClass}`.trim();
  tdRaw.textContent = rawText;
  const tdDf = document.createElement("td");
  tdDf.className = `num ${dfClass}`.trim();
  tdDf.textContent = dfText;
  const tdDelta = document.createElement("td");
  tdDelta.className = "num";
  tdDelta.textContent = deltaText;
  tr.append(tdLabel, tdRaw, tdDf, tdDelta);
  tbody.appendChild(tr);
}

function buildPlainTextReport(payload, refText, fw, df, fwTm, dfTm) {
  const lines = [];
  lines.push(`=== Speech Model Evaluation Report ===`);
  lines.push(`Audio Duration : ${payload.duration_s}s | Model: faster-whisper (${payload.model_size}, CPU int8) | Mode: ${payload.mode}`);
  if (refText) {
    lines.push(`Reference Text : ${refText}`);
  }
  lines.push("");

  const col = (s, w) => String(s).padEnd(w, " ");
  lines.push(`${col("Metric", 28)} | ${col("Faster-Whisper (Raw)", 24)} | ${col("FW + DeepFilterNet3", 24)} | Delta`);
  lines.push("-".repeat(100));

  if (fwTm || dfTm) {
    const wAcc = (tm) => tm ? `${tm.word_accuracy_pct.toFixed(2)}%` : "-";
    const wPct = (tm, k) => tm ? `${tm[k].toFixed(2)}%` : "-";
    const wEdits = (tm) => tm ? `${tm.substitutions}/${tm.deletions}/${tm.insertions}/${tm.hits}` : "-";

    lines.push(`${col("WER (lower=better)", 28)} | ${col(wPct(fwTm, "wer_pct"), 24)} | ${col(wPct(dfTm, "wer_pct"), 24)} | ${fmtSignedDelta(fwTm?.wer_pct, dfTm?.wer_pct, "%", 2, true)}`);
    lines.push(`${col("CER (lower=better)", 28)} | ${col(wPct(fwTm, "cer_pct"), 24)} | ${col(wPct(dfTm, "cer_pct"), 24)} | ${fmtSignedDelta(fwTm?.cer_pct, dfTm?.cer_pct, "%", 2, true)}`);
    lines.push(`${col("MER (lower=better)", 28)} | ${col(wPct(fwTm, "mer_pct"), 24)} | ${col(wPct(dfTm, "mer_pct"), 24)} | ${fmtSignedDelta(fwTm?.mer_pct, dfTm?.mer_pct, "%", 2, true)}`);
    lines.push(`${col("Word Accuracy", 28)} | ${col(wAcc(fwTm), 24)} | ${col(wAcc(dfTm), 24)} | ${fmtSignedDelta(fwTm?.word_accuracy_pct, dfTm?.word_accuracy_pct, "%", 2, false)}`);
    lines.push(`${col("Edits (S/D/I/H)", 28)} | ${col(wEdits(fwTm), 24)} | ${col(wEdits(dfTm), 24)} | -`);
  }

  const fmtLat = (m, isDf) => {
    if (!m) return "-";
    return isDf ? `${m.total_ms} ms (${m.denoise_ms}+${m.transcribe_ms})` : `${m.total_ms} ms`;
  };
  const fmtRtf = (m) => m && m.rtf !== null ? `${m.rtf} (${m.speedup_x}x RT)` : "-";
  const fmtLang = (m) => m ? `${m.language || "?"} (${(m.language_probability * 100).toFixed(1)}%)` : "-";
  const fmtVal = (v, d = 4) => (v !== null && v !== undefined) ? Number(v).toFixed(d) : "-";
  const fmtWpm = (m) => m ? `${m.word_count} words (${m.speech_rate_wpm} WPM)` : "-";

  lines.push(`${col("Total Latency", 28)} | ${col(fmtLat(fw, false), 24)} | ${col(fmtLat(df, true), 24)} | ${fmtSignedDelta(fw?.total_ms, df?.total_ms, " ms", 1, true)}`);
  lines.push(`${col("RTF / Speed", 28)} | ${col(fmtRtf(fw), 24)} | ${col(fmtRtf(df), 24)} | ${fmtSignedDelta(fw?.rtf, df?.rtf, "", 3, true)}`);
  lines.push(`${col("Language Confidence", 28)} | ${col(fmtLang(fw), 24)} | ${col(fmtLang(df), 24)} | ${fmtSignedDelta(fw ? fw.language_probability * 100 : null, df ? df.language_probability * 100 : null, "%", 1, false)}`);
  lines.push(`${col("Avg Log-Prob", 28)} | ${col(fmtVal(fw?.avg_logprob, 4), 24)} | ${col(fmtVal(df?.avg_logprob, 4), 24)} | ${fmtSignedDelta(fw?.avg_logprob, df?.avg_logprob, "", 4, false)}`);
  lines.push(`${col("Avg No-Speech Prob", 28)} | ${col(fmtVal(fw?.avg_no_speech_prob, 4), 24)} | ${col(fmtVal(df?.avg_no_speech_prob, 4), 24)} | ${fmtSignedDelta(fw?.avg_no_speech_prob, df?.avg_no_speech_prob, "", 4, true)}`);
  lines.push(`${col("Avg Compression Ratio", 28)} | ${col(fmtVal(fw?.avg_compression_ratio, 3), 24)} | ${col(fmtVal(df?.avg_compression_ratio, 3), 24)} | -`);
  lines.push(`${col("Words / Speech Rate", 28)} | ${col(fmtWpm(fw), 24)} | ${col(fmtWpm(df), 24)} | -`);

  if (df && df.audio_metrics) {
    const rawAm = payload.raw_audio_metrics;
    const dfAm = df.audio_metrics;
    lines.push(`${col("RMS Level (dBFS)", 28)} | ${col(rawAm.rms_dbfs + " dBFS", 24)} | ${col(dfAm.rms_dbfs + " dBFS", 24)} | ${(dfAm.rms_dbfs - rawAm.rms_dbfs >= 0 ? "+" : "") + (dfAm.rms_dbfs - rawAm.rms_dbfs).toFixed(2)} dB`);
    lines.push(`${col("Est. Noise Floor (dBFS)", 28)} | ${col(rawAm.noise_floor_dbfs + " dBFS", 24)} | ${col(dfAm.noise_floor_dbfs + " dBFS", 24)} | Noise reduction: ${dfAm.noise_reduction_db} dB`);
    lines.push(`${col("Est. SNR (dB)", 28)} | ${col(rawAm.est_snr_db + " dB", 24)} | ${col(dfAm.est_snr_db + " dB", 24)} | SNR gain: ${dfAm.snr_gain_db >= 0 ? "+" : ""}${dfAm.snr_gain_db} dB`);
  }

  if (fwTm || dfTm) {
    const formatAlignText = (tm) => tm.word_alignment.map((s) => {
      if (s.op === "ok") return s.hyp;
      if (s.op === "sub") return `[${s.ref}->${s.hyp}]`;
      if (s.op === "del") return `[-${s.ref}-]`;
      return `[+${s.hyp}+]`;
    }).join(" ");
    lines.push("");
    if (fwTm) lines.push(`Raw Word Diff   : ${formatAlignText(fwTm)}`);
    if (dfTm) lines.push(`DFNet3 Word Diff: ${formatAlignText(dfTm)}`);
  }
  return lines.join("\n");
}

function renderEvaluationMetrics(payload) {
  if (!payload) return;
  metricsPanel.style.display = "block";
  metricsTableBody.innerHTML = "";

  const fw = payload.faster_whisper;
  const df = payload.faster_whisper_df;
  const refText = referenceInput.value.trim();
  const fwTm = fw ? (refText === (payload.reference_text || "") ? fw.text_metrics : computeTextMetrics(refText, fw.text)) : null;
  const dfTm = df ? (refText === (payload.reference_text || "") ? df.text_metrics : computeTextMetrics(refText, df.text)) : null;

  const hasRef = Boolean(normalizeText(refText));
  metricsPrompt.style.display = hasRef ? "none" : "block";
  diffSection.style.display = hasRef ? "block" : "none";

  if (hasRef) {
    addSectionRow(metricsTableBody, "ASR Accuracy (vs Reference Transcript)");
    const bestPair = (a, b, lowerBetter) => {
      if (a === null || a === undefined || b === null || b === undefined || Math.abs(a - b) < 1e-9) return ["", ""];
      const dfBetter = lowerBetter ? b < a : b > a;
      return dfBetter ? ["", "val-best"] : ["val-best", ""];
    };

    const [werR, werD] = bestPair(fwTm?.wer_pct, dfTm?.wer_pct, true);
    addMetricRow(
      metricsTableBody,
      "WER (Word Error Rate)",
      fwTm ? `${fwTm.wer_pct.toFixed(2)}%` : "-",
      dfTm ? `${dfTm.wer_pct.toFixed(2)}%` : "-",
      fmtSignedDelta(fwTm?.wer_pct, dfTm?.wer_pct, "%", 2, true),
      werR,
      werD
    );

    const [cerR, cerD] = bestPair(fwTm?.cer_pct, dfTm?.cer_pct, true);
    addMetricRow(
      metricsTableBody,
      "CER (Char Error Rate)",
      fwTm ? `${fwTm.cer_pct.toFixed(2)}%` : "-",
      dfTm ? `${dfTm.cer_pct.toFixed(2)}%` : "-",
      fmtSignedDelta(fwTm?.cer_pct, dfTm?.cer_pct, "%", 2, true),
      cerR,
      cerD
    );

    const [merR, merD] = bestPair(fwTm?.mer_pct, dfTm?.mer_pct, true);
    addMetricRow(
      metricsTableBody,
      "MER (Match Error Rate)",
      fwTm ? `${fwTm.mer_pct.toFixed(2)}%` : "-",
      dfTm ? `${dfTm.mer_pct.toFixed(2)}%` : "-",
      fmtSignedDelta(fwTm?.mer_pct, dfTm?.mer_pct, "%", 2, true),
      merR,
      merD
    );

    const [accR, accD] = bestPair(fwTm?.word_accuracy_pct, dfTm?.word_accuracy_pct, false);
    addMetricRow(
      metricsTableBody,
      "Word Accuracy",
      fwTm ? `${fwTm.word_accuracy_pct.toFixed(2)}%` : "-",
      dfTm ? `${dfTm.word_accuracy_pct.toFixed(2)}%` : "-",
      fmtSignedDelta(fwTm?.word_accuracy_pct, dfTm?.word_accuracy_pct, "%", 2, false),
      accR,
      accD
    );

    const fmtEdits = (tm) => tm ? `S:${tm.substitutions}  D:${tm.deletions}  I:${tm.insertions}  H:${tm.hits} (of ${tm.ref_words})` : "-";
    addMetricRow(metricsTableBody, "Word Edits (S / D / I / H)", fmtEdits(fwTm), fmtEdits(dfTm), "-");

    renderDiffBox(rawDiffTokens, fwTm);
    renderDiffBox(dfDiffTokens, dfTm);
  }

  addSectionRow(metricsTableBody, "Efficiency & Model Confidence");
  addMetricRow(
    metricsTableBody,
    "Total Latency (ms)",
    fw ? `${fw.total_ms} ms` : "-",
    df ? `${df.total_ms} ms (${df.denoise_ms} + ${df.transcribe_ms})` : "-",
    fmtSignedDelta(fw?.total_ms, df?.total_ms, " ms", 1, true)
  );
  addMetricRow(
    metricsTableBody,
    "Real-Time Factor (RTF)",
    fw && fw.rtf !== null ? `${fw.rtf} (${fw.speedup_x}x RT)` : "-",
    df && df.rtf !== null ? `${df.rtf} (${df.speedup_x}x RT)` : "-",
    fmtSignedDelta(fw?.rtf, df?.rtf, "", 3, true)
  );
  addMetricRow(
    metricsTableBody,
    "Language Confidence",
    fw ? `${fw.language || "?"} (${(fw.language_probability * 100).toFixed(1)}%)` : "-",
    df ? `${df.language || "?"} (${(df.language_probability * 100).toFixed(1)}%)` : "-",
    fmtSignedDelta(fw ? fw.language_probability * 100 : null, df ? df.language_probability * 100 : null, "%", 1, false)
  );
  addMetricRow(
    metricsTableBody,
    "Avg Log-Prob (closer to 0 better)",
    fmtNum(fw?.avg_logprob, "", 4),
    fmtNum(df?.avg_logprob, "", 4),
    fmtSignedDelta(fw?.avg_logprob, df?.avg_logprob, "", 4, false)
  );
  addMetricRow(
    metricsTableBody,
    "Avg No-Speech Prob",
    fmtNum(fw?.avg_no_speech_prob, "", 4),
    fmtNum(df?.avg_no_speech_prob, "", 4),
    fmtSignedDelta(fw?.avg_no_speech_prob, df?.avg_no_speech_prob, "", 4, true)
  );

  const fmtComp = (v) => {
    if (v === null || v === undefined) return { text: "-", cls: "" };
    return v > 2.4 ? { text: `${v.toFixed(3)} (hallucination risk > 2.4)`, cls: "val-warn" } : { text: v.toFixed(3), cls: "" };
  };
  const cRaw = fmtComp(fw?.avg_compression_ratio);
  const cDf = fmtComp(df?.avg_compression_ratio);
  addMetricRow(metricsTableBody, "Avg Compression Ratio", cRaw.text, cDf.text, "-", cRaw.cls, cDf.cls);

  addMetricRow(
    metricsTableBody,
    "Words / Speech Rate (WPM)",
    fw ? `${fw.word_count} words (${fw.speech_rate_wpm} WPM)` : "-",
    df ? `${df.word_count} words (${df.speech_rate_wpm} WPM)` : "-",
    "-"
  );

  if (df && df.audio_metrics && payload.raw_audio_metrics) {
    const rawAm = payload.raw_audio_metrics;
    const dfAm = df.audio_metrics;
    addSectionRow(metricsTableBody, "Noise Suppression & Signal Quality (DeepFilterNet3)");
    addMetricRow(
      metricsTableBody,
      "RMS Level (dBFS)",
      `${rawAm.rms_dbfs} dBFS`,
      `${dfAm.rms_dbfs} dBFS`,
      `${(dfAm.rms_dbfs - rawAm.rms_dbfs) >= 0 ? "+" : ""}${(dfAm.rms_dbfs - rawAm.rms_dbfs).toFixed(2)} dB`
    );
    addMetricRow(
      metricsTableBody,
      "Est. Noise Floor (dBFS)",
      `${rawAm.noise_floor_dbfs} dBFS`,
      `${dfAm.noise_floor_dbfs} dBFS`,
      `Noise reduction: ${dfAm.noise_reduction_db} dB`,
      "",
      dfAm.noise_reduction_db > 0 ? "val-best" : ""
    );
    addMetricRow(
      metricsTableBody,
      "Est. SNR (dB)",
      `${rawAm.est_snr_db} dB`,
      `${dfAm.est_snr_db} dB`,
      `SNR gain: ${dfAm.snr_gain_db >= 0 ? "+" : ""}${dfAm.snr_gain_db} dB`,
      "",
      dfAm.snr_gain_db > 0 ? "val-best" : ""
    );
  }

  plainTextReport.textContent = buildPlainTextReport(payload, refText, fw, df, fwTm, dfTm);
}

referenceInput.addEventListener("input", () => {
  if (lastPayload) {
    renderEvaluationMetrics(lastPayload);
  }
});

copyReportBtn.addEventListener("click", async () => {
  if (!plainTextReport.textContent) return;
  try {
    await navigator.clipboard.writeText(plainTextReport.textContent);
    const orig = copyReportBtn.textContent;
    copyReportBtn.textContent = "Copied!";
    setTimeout(() => {
      copyReportBtn.textContent = orig;
    }, 1500);
  } catch (err) {
    setStatus(`Copy failed: ${err.message}`, "error");
  }
});

runBtn.addEventListener("click", async () => {
  if (!currentAudioBlob) return;

  const formData = new FormData();
  formData.append("audio", currentAudioBlob, currentFilename);
  formData.append("mode", modeSelect.value);
  formData.append("model_size", modelSizeSelect.value);
  formData.append("language", languageSelect.value);
  formData.append("reference_text", referenceInput.value);

  runBtn.disabled = true;
  setStatus("Running models on CPU (first run may download weights)...", "info");

  try {
    const res = await fetch("/api/transcribe", {
      method: "POST",
      body: formData,
    });
    const payload = await res.json();
    if (!res.ok) {
      throw new Error(payload.detail || `Server error (${res.status})`);
    }

    renderModelCard({
      card: cardRaw,
      audioEl: rawAudioPlayer,
      transcriptEl: rawTranscript,
      metaEl: rawMeta,
      segmentsEl: rawSegments,
      data: payload.faster_whisper,
      audioUrl: payload.raw_audio_url,
      isDf: false,
    });

    renderModelCard({
      card: cardDf,
      audioEl: dfAudioPlayer,
      transcriptEl: dfTranscript,
      metaEl: dfMeta,
      segmentsEl: dfSegments,
      data: payload.faster_whisper_df,
      audioUrl: payload.faster_whisper_df ? payload.faster_whisper_df.denoised_audio_url : null,
      isDf: true,
      downloadLink: dfDownloadLink,
    });

    lastPayload = payload;
    renderEvaluationMetrics(payload);
    setStatus(`Done (${payload.duration_s}s audio, model: ${payload.model_size}).`, "ok");
  } catch (err) {
    setStatus(`Error: ${err.message}`, "error");
  } finally {
    runBtn.disabled = !currentAudioBlob;
  }
});