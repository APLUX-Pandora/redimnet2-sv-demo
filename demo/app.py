# SPDX-License-Identifier: Apache-2.0
"""Interactive Web Demo for ReDimNet2-B6 Speaker Verification (1:1 Verify & 1:N Gallery)."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import wave
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response

from pandora_redimnet2_sv import Redimnet2SVError, SpeakerGallery, SpeakerVerificationModel

MODEL_DIR = os.environ.get("REDIMNET2_SV_MODEL_DIR", "models")
DEMO_ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIR = DEMO_ROOT / "examples" / "audio"

BUILTIN_SAMPLES: list[dict[str, str]] = [
    {"id": "speaker_a_1.wav", "label": "Alice - Clip 1 (speaker_a_1.wav)", "group": "enroll"},
    {"id": "speaker_a_2.wav", "label": "Alice - Clip 2 / Probe (speaker_a_2.wav)", "group": "probe"},
    {"id": "speaker_b_1.wav", "label": "Bob - Clip 1 (speaker_b_1.wav)", "group": "enroll"},
    {"id": "speaker_c_1.wav", "label": "Charlie - Clip 1 (speaker_c_1.wav)", "group": "enroll"},
    {"id": "speaker_d_1.wav", "label": "Diana - Clip 1 (speaker_d_1.wav)", "group": "enroll"},
    {"id": "speaker_e_1.wav", "label": "Ethan - Clip 1 (speaker_e_1.wav)", "group": "enroll"},
    {
        "id": "speaker_unknown_probe.wav",
        "label": "Unregistered Probe (speaker_unknown_probe.wav)",
        "group": "probe",
    },
]

PRESET_SPEAKERS: list[tuple[str, str, dict[str, str]]] = [
    ("alice", "speaker_a_1.wav", {"source": "preset", "clip": "speaker_a_1.wav"}),
    ("bob", "speaker_b_1.wav", {"source": "preset", "clip": "speaker_b_1.wav"}),
    ("charlie", "speaker_c_1.wav", {"source": "preset", "clip": "speaker_c_1.wav"}),
    ("diana", "speaker_d_1.wav", {"source": "preset", "clip": "speaker_d_1.wav"}),
    ("ethan", "speaker_e_1.wav", {"source": "preset", "clip": "speaker_e_1.wav"}),
]

_ALLOWED_SAMPLE_IDS = {s["id"] for s in BUILTIN_SAMPLES}
_lock = threading.Lock()
_model: SpeakerVerificationModel | None = None
_gallery: SpeakerGallery | None = None


def _wav_duration_sec(data: bytes) -> float | None:
    try:
        with wave.open(BytesIO(data), "rb") as wf:
            sr = wf.getframerate()
            if sr > 0:
                return wf.getnframes() / float(sr)
    except Exception:
        return None
    return None


def _load_sample_bytes(sample_id: str) -> bytes:
    if sample_id not in _ALLOWED_SAMPLE_IDS:
        raise HTTPException(status_code=400, detail=f"Unknown sample: {sample_id}")
    path = AUDIO_DIR / sample_id
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Sample file missing: {sample_id}")
    return path.read_bytes()


def _seed_preset_speakers(model: SpeakerVerificationModel, gallery: SpeakerGallery) -> None:
    gallery.clear()
    for speaker_id, filename, meta in PRESET_SPEAKERS:
        path = AUDIO_DIR / filename
        if path.is_file():
            gallery.enroll(speaker_id, path, model=model, metadata=meta)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _gallery
    model = SpeakerVerificationModel.from_pretrained(MODEL_DIR)
    gallery = SpeakerGallery(model, threshold=model.default_threshold)
    _seed_preset_speakers(model, gallery)
    _model = model
    _gallery = gallery
    try:
        yield
    finally:
        with _lock:
            if _model is not None:
                _model.close()
                _model = None
                _gallery = None


app = FastAPI(title="ReDimNet2-B6 Speaker Verification Demo", lifespan=lifespan)


def _require_model() -> tuple[SpeakerVerificationModel, SpeakerGallery]:
    if _model is None or _gallery is None:
        raise HTTPException(status_code=503, detail="Model not initialized")
    return _model, _gallery


def _gallery_snapshot(gallery: SpeakerGallery) -> list[dict]:
    items = []
    for spk in gallery.list_speakers():
        entry = gallery.get(spk)
        items.append(
            {
                "speaker_id": spk,
                "num_embeddings": 1 if entry is not None else 0,
                "metadata": dict(entry.metadata) if entry is not None else {},
            }
        )
    return items


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pandora · ReDimNet2-B6 Speaker Verification</title>
<style>
  :root {
    --bg: #f5f7fa;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #1e293b;
    --muted: #64748b;
    --primary: #2563eb;
    --primary-hover: #1d4ed8;
    --ok: #16a34a;
    --ok-bg: #dcfce7;
    --bad: #dc2626;
    --bad-bg: #fee2e2;
    --warn: #d97706;
    --warn-bg: #fef3c7;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
  }
  header {
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 0.9rem 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
  }
  .brand-tag {
    font-weight: 700;
    letter-spacing: 0.04em;
    color: var(--primary);
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    padding: 0.2rem 0.6rem;
    border-radius: 6px;
    font-size: 0.82rem;
  }
  .brand h1 {
    margin: 0;
    font-size: 1.15rem;
    font-weight: 700;
  }
  .meta-pill {
    font-size: 0.82rem;
    color: var(--muted);
    background: var(--bg);
    border: 1px solid var(--border);
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
  }
  main {
    max-width: 1080px;
    margin: 1.25rem auto 2.5rem;
    padding: 0 1rem;
  }
  .tabs {
    display: flex;
    gap: 0.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.25rem;
  }
  .tab-btn {
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 0.65rem 1.15rem;
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--muted);
    cursor: pointer;
    margin-bottom: -1px;
  }
  .tab-btn.active {
    color: var(--primary);
    border-bottom-color: var(--primary);
  }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 1rem;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  .card h2, .card h3 {
    margin: 0 0 0.75rem;
    font-size: 1rem;
  }
  label {
    display: block;
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--muted);
    margin: 0.6rem 0 0.25rem;
  }
  select, input[type="text"], input[type="file"] {
    width: 100%;
    padding: 0.45rem 0.6rem;
    border: 1px solid var(--border);
    border-radius: 6px;
    font-size: 0.9rem;
    background: #fff;
  }
  audio {
    width: 100%;
    margin-top: 0.65rem;
    height: 36px;
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.6rem;
    margin: 1rem 0;
  }
  button.primary {
    background: var(--primary);
    color: #fff;
    border: none;
    padding: 0.55rem 1.15rem;
    border-radius: 7px;
    font-weight: 600;
    font-size: 0.9rem;
    cursor: pointer;
  }
  button.primary:hover { background: var(--primary-hover); }
  button.secondary {
    background: #fff;
    color: var(--text);
    border: 1px solid var(--border);
    padding: 0.45rem 0.85rem;
    border-radius: 7px;
    font-weight: 500;
    font-size: 0.85rem;
    cursor: pointer;
  }
  button.secondary:hover { background: var(--bg); }
  button.danger {
    background: #fff;
    color: var(--bad);
    border: 1px solid #fecaca;
    padding: 0.25rem 0.55rem;
    border-radius: 6px;
    font-size: 0.78rem;
    cursor: pointer;
  }
  .slider-row {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    flex: 1;
    min-width: 240px;
  }
  .slider-row input[type="range"] { flex: 1; }
  .score-box {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
  }
  .score-big {
    font-size: 2.2rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
  }
  .badge {
    display: inline-block;
    padding: 0.3rem 0.8rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.88rem;
  }
  .badge-ok { background: var(--ok-bg); color: var(--ok); }
  .badge-bad { background: var(--bad-bg); color: var(--bad); }
  .badge-warn { background: var(--warn-bg); color: var(--warn); }
  .meter {
    position: relative;
    height: 14px;
    background: #e2e8f0;
    border-radius: 999px;
    margin: 0.85rem 0 0.5rem;
    overflow: visible;
  }
  .meter-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.2s ease;
    background: var(--primary);
  }
  .meter-thr {
    position: absolute;
    top: -5px;
    bottom: -5px;
    width: 3px;
    background: #0f172a;
    border-radius: 2px;
  }
  .sub-meta {
    font-size: 0.83rem;
    color: var(--muted);
  }
  .speaker-list {
    list-style: none;
    padding: 0;
    margin: 0.5rem 0 0;
    max-height: 260px;
    overflow-y: auto;
  }
  .speaker-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.45rem 0.6rem;
    border: 1px solid var(--border);
    border-radius: 7px;
    margin-bottom: 0.4rem;
    font-size: 0.88rem;
  }
  .cand-row {
    margin: 0.55rem 0;
  }
  .cand-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.86rem;
    margin-bottom: 0.2rem;
  }
  .cand-bar {
    height: 10px;
    background: #e2e8f0;
    border-radius: 999px;
    position: relative;
  }
  .cand-fill {
    height: 100%;
    border-radius: 999px;
  }
  .status-msg {
    font-size: 0.85rem;
    color: var(--muted);
    margin-top: 0.5rem;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="brand-tag">APLUX | Pandora</span>
    <h1>ReDimNet2-B6 Speaker Verification</h1>
  </div>
  <div class="meta-pill" id="model-meta">Loading model info...</div>
</header>

<main>
  <div class="tabs" role="tablist">
    <button class="tab-btn active" data-tab="verify" onclick="switchTab('verify')">1:1 Verification</button>
    <button class="tab-btn" data-tab="gallery" onclick="switchTab('gallery')">1:N Speaker Gallery</button>
  </div>

  <!-- Tab 1: 1:1 Verification -->
  <section id="tab-verify" class="tab-panel active">
    <div class="grid-2">
      <div class="card">
        <h2>Audio A</h2>
        <label for="va-sample">Built-in Sample</label>
        <select id="va-sample" onchange="onSampleChange('va')"></select>
        <label for="va-file">Or Upload Audio (WAV / FLAC / MP3)</label>
        <input type="file" id="va-file" accept="audio/*" onchange="onFileChange('va')">
        <audio id="va-player" controls></audio>
      </div>
      <div class="card">
        <h2>Audio B</h2>
        <label for="vb-sample">Built-in Sample</label>
        <select id="vb-sample" onchange="onSampleChange('vb')"></select>
        <label for="vb-file">Or Upload Audio (WAV / FLAC / MP3)</label>
        <input type="file" id="vb-file" accept="audio/*" onchange="onFileChange('vb')">
        <audio id="vb-player" controls></audio>
      </div>
    </div>

    <div class="card" style="margin-top: 1rem;">
      <div class="toolbar" style="margin-top: 0;">
        <button class="secondary" onclick="applyVerifyPreset('same')">Same Speaker Preset</button>
        <button class="secondary" onclick="applyVerifyPreset('diff')">Different Speakers Preset</button>
        <div class="slider-row">
          <label for="v-thr" style="margin:0; white-space:nowrap;">Threshold: <strong id="v-thr-val">0.45</strong></label>
          <input type="range" id="v-thr" min="0" max="1" step="0.01" value="0.45" oninput="onVerifyThresholdInput()">
        </div>
        <button class="primary" onclick="runVerify()">Verify</button>
      </div>

      <div id="v-result" style="display:none; border-top:1px solid var(--border); padding-top:0.9rem;">
        <div class="score-box">
          <div>
            <div class="sub-meta">Cosine Similarity</div>
            <div class="score-big" id="v-score">0.0000</div>
          </div>
          <span class="badge" id="v-badge">-</span>
        </div>
        <div class="meter">
          <div class="meter-fill" id="v-meter-fill" style="width:0%"></div>
          <div class="meter-thr" id="v-meter-thr" style="left:45%"></div>
        </div>
        <div class="sub-meta" id="v-stats"></div>
      </div>
      <div class="status-msg" id="v-status">Choose built-in samples or upload two audio clips, then click Verify.</div>
    </div>
  </section>

  <!-- Tab 2: 1:N Speaker Gallery -->
  <section id="tab-gallery" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <h2>Enrolled Speakers (<span id="g-count">0</span>)</h2>
        <div class="toolbar" style="margin-top:0;">
          <button class="secondary" onclick="exportGallery()">Export JSON</button>
          <button class="secondary" onclick="document.getElementById('g-import-file').click()">Import JSON</button>
          <input type="file" id="g-import-file" accept=".json,application/json" style="display:none" onchange="importGallery()">
          <button class="secondary" onclick="resetGallery()">Reset Presets</button>
        </div>
        <ul class="speaker-list" id="g-list"></ul>

        <hr style="border:none; border-top:1px solid var(--border); margin:1rem 0;">
        <h3>Enroll New / Additional Clip</h3>
        <label for="g-id">Speaker Name / ID</label>
        <input type="text" id="g-id" placeholder="e.g. frank">
        <label for="g-enroll-sample">Built-in Sample</label>
        <select id="g-enroll-sample"></select>
        <label for="g-enroll-file">Or Upload Enrollment Audio</label>
        <input type="file" id="g-enroll-file" accept="audio/*">
        <div class="toolbar">
          <button class="primary" onclick="doEnroll()">Enroll Speaker</button>
        </div>
        <div class="status-msg" id="g-enroll-status"></div>
      </div>

      <div class="card">
        <h2>Identify Probe</h2>
        <label for="gp-sample">Built-in Probe Sample</label>
        <select id="gp-sample" onchange="onSampleChange('gp')"></select>
        <label for="gp-file">Or Upload Probe Audio</label>
        <input type="file" id="gp-file" accept="audio/*" onchange="onFileChange('gp')">
        <audio id="gp-player" controls></audio>

        <div class="toolbar">
          <div class="slider-row">
            <label for="g-thr" style="margin:0; white-space:nowrap;">Threshold: <strong id="g-thr-val">0.45</strong></label>
            <input type="range" id="g-thr" min="0" max="1" step="0.01" value="0.45" oninput="onGalleryThresholdInput()">
          </div>
          <button class="primary" onclick="runIdentify()">Identify</button>
        </div>

        <div id="g-result" style="display:none; border-top:1px solid var(--border); padding-top:0.85rem;">
          <div class="score-box">
            <div>
              <div class="sub-meta">Identification Result</div>
              <div class="score-big" style="font-size:1.6rem;" id="g-match-name">-</div>
            </div>
            <span class="badge" id="g-match-badge">-</span>
          </div>
          <div class="sub-meta" id="g-stats" style="margin-bottom:0.75rem;"></div>
          <div id="g-cands"></div>
        </div>
        <div class="status-msg" id="g-id-status">Select a probe clip and click Identify.</div>
      </div>
    </div>
  </section>
</main>

<script>
let SAMPLES = [];
let LAST_VERIFY = null;
let LAST_IDENTIFY = null;

function switchTab(name) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === name));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === 'tab-' + name));
}

function clampPct(score) {
  return Math.max(0, Math.min(100, score * 100));
}

function populateSelect(id, items, defaultVal) {
  const el = document.getElementById(id);
  el.innerHTML = '';
  for (const s of items) {
    const opt = document.createElement('option');
    opt.value = s.id;
    opt.textContent = s.label;
    el.appendChild(opt);
  }
  if (defaultVal) el.value = defaultVal;
}

function onSampleChange(prefix) {
  const sel = document.getElementById(prefix + '-sample').value;
  document.getElementById(prefix + '-file').value = '';
  const player = document.getElementById(prefix + '-player');
  if (sel) {
    player.src = '/api/samples/' + encodeURIComponent(sel);
  }
}

function onFileChange(prefix) {
  const f = document.getElementById(prefix + '-file').files[0];
  const player = document.getElementById(prefix + '-player');
  if (f) {
    player.src = URL.createObjectURL(f);
  }
}

function applyVerifyPreset(kind) {
  if (kind === 'same') {
    document.getElementById('va-sample').value = 'speaker_a_1.wav';
    document.getElementById('vb-sample').value = 'speaker_a_2.wav';
  } else {
    document.getElementById('va-sample').value = 'speaker_c_1.wav';
    document.getElementById('vb-sample').value = 'speaker_d_1.wav';
  }
  onSampleChange('va');
  onSampleChange('vb');
  runVerify();
}

function renderVerifyResult() {
  if (!LAST_VERIFY) return;
  const thr = parseFloat(document.getElementById('v-thr').value);
  const score = LAST_VERIFY.score;
  const isSame = score >= thr;
  document.getElementById('v-result').style.display = 'block';
  document.getElementById('v-score').textContent = score.toFixed(4);
  const badge = document.getElementById('v-badge');
  badge.textContent = isSame ? 'Same Speaker' : 'Different Speakers';
  badge.className = 'badge ' + (isSame ? 'badge-ok' : 'badge-bad');
  const fill = document.getElementById('v-meter-fill');
  fill.style.width = clampPct(score) + '%';
  fill.style.background = isSame ? 'var(--ok)' : 'var(--bad)';
  document.getElementById('v-meter-thr').style.left = clampPct(thr) + '%';
  const rtfText = LAST_VERIFY.rtf != null ? (' · RTF ' + LAST_VERIFY.rtf.toFixed(4)) : '';
  document.getElementById('v-stats').textContent =
    'Threshold: ' + thr.toFixed(2) + ' · Inference: ' + LAST_VERIFY.elapsed_ms.toFixed(1) + ' ms' + rtfText;
}

function onVerifyThresholdInput() {
  const v = parseFloat(document.getElementById('v-thr').value);
  document.getElementById('v-thr-val').textContent = v.toFixed(2);
  renderVerifyResult();
}

async function runVerify() {
  const status = document.getElementById('v-status');
  status.textContent = 'Running verification...';
  const fd = new FormData();
  const fa = document.getElementById('va-file').files[0];
  const fb = document.getElementById('vb-file').files[0];
  if (fa) fd.append('audio_a', fa);
  else fd.append('sample_a', document.getElementById('va-sample').value);
  if (fb) fd.append('audio_b', fb);
  else fd.append('sample_b', document.getElementById('vb-sample').value);
  fd.append('threshold', document.getElementById('v-thr').value);
  try {
    const r = await fetch('/api/verify', { method: 'POST', body: fd });
    const data = await r.json();
    if (!r.ok) {
      status.textContent = 'Error: ' + (data.detail || r.statusText);
      return;
    }
    LAST_VERIFY = data;
    renderVerifyResult();
    status.textContent = 'Drag the threshold slider to preview the decision live without re-running inference.';
  } catch (err) {
    status.textContent = 'Request failed: ' + err;
  }
}

async function refreshGallery() {
  const r = await fetch('/api/gallery');
  const data = await r.json();
  const list = document.getElementById('g-list');
  document.getElementById('g-count').textContent = data.speakers.length;
  list.innerHTML = '';
  for (const spk of data.speakers) {
    const li = document.createElement('li');
    li.className = 'speaker-item';
    const info = document.createElement('span');
    const strong = document.createElement('strong');
    strong.textContent = spk.speaker_id;
    const count = document.createElement('span');
    count.className = 'sub-meta';
    count.textContent = ' (' + spk.num_embeddings + ' clip' + (spk.num_embeddings === 1 ? '' : 's') + ')';
    info.appendChild(strong);
    info.appendChild(count);
    li.appendChild(info);
    const btn = document.createElement('button');
    btn.className = 'danger';
    btn.textContent = 'Remove';
    btn.onclick = () => removeSpeaker(spk.speaker_id);
    li.appendChild(btn);
    list.appendChild(li);
  }
}

async function removeSpeaker(speakerId) {
  await fetch('/api/gallery/' + encodeURIComponent(speakerId), { method: 'DELETE' });
  await refreshGallery();
}

async function doEnroll() {
  const id = document.getElementById('g-id').value.trim();
  const status = document.getElementById('g-enroll-status');
  if (!id) { status.textContent = 'Please enter a speaker name / ID.'; return; }
  const fd = new FormData();
  fd.append('speaker_id', id);
  const f = document.getElementById('g-enroll-file').files[0];
  if (f) fd.append('audio', f);
  else fd.append('sample', document.getElementById('g-enroll-sample').value);
  status.textContent = 'Enrolling...';
  const r = await fetch('/api/enroll', { method: 'POST', body: fd });
  const data = await r.json();
  if (!r.ok) {
    status.textContent = 'Error: ' + (data.detail || r.statusText);
    return;
  }
  document.getElementById('g-id').value = '';
  document.getElementById('g-enroll-file').value = '';
  status.textContent = 'Enrolled "' + data.enrolled + '".';
  await refreshGallery();
}

function renderIdentifyResult() {
  if (!LAST_IDENTIFY) return;
  const thr = parseFloat(document.getElementById('g-thr').value);
  const cands = LAST_IDENTIFY.candidates || [];
  const top = cands.length > 0 ? cands[0] : null;
  const matched = top != null && top.score >= thr;
  document.getElementById('g-result').style.display = 'block';
  document.getElementById('g-match-name').textContent = matched ? top.speaker_id : 'Unknown';
  const badge = document.getElementById('g-match-badge');
  badge.textContent = matched ? ('Matched · ' + top.score.toFixed(4)) : 'Unknown (Below Threshold)';
  badge.className = 'badge ' + (matched ? 'badge-ok' : 'badge-warn');
  document.getElementById('g-stats').textContent =
    'Threshold: ' + thr.toFixed(2) + ' · Inference: ' + LAST_IDENTIFY.elapsed_ms.toFixed(1) + ' ms';
  const box = document.getElementById('g-cands');
  box.innerHTML = '';
  for (const c of cands) {
    const ok = c.score >= thr;
    const row = document.createElement('div');
    row.className = 'cand-row';
    const head = document.createElement('div');
    head.className = 'cand-head';
    const nameEl = document.createElement('strong');
    nameEl.textContent = c.speaker_id;
    const scoreEl = document.createElement('span');
    scoreEl.textContent = c.score.toFixed(4);
    head.appendChild(nameEl);
    head.appendChild(scoreEl);
    const bar = document.createElement('div');
    bar.className = 'cand-bar';
    const fill = document.createElement('div');
    fill.className = 'cand-fill';
    fill.style.width = clampPct(c.score) + '%';
    fill.style.background = ok ? 'var(--ok)' : '#94a3b8';
    const marker = document.createElement('div');
    marker.className = 'meter-thr';
    marker.style.left = clampPct(thr) + '%';
    bar.appendChild(fill);
    bar.appendChild(marker);
    row.appendChild(head);
    row.appendChild(bar);
    box.appendChild(row);
  }
}

function onGalleryThresholdInput() {
  const v = parseFloat(document.getElementById('g-thr').value);
  document.getElementById('g-thr-val').textContent = v.toFixed(2);
  renderIdentifyResult();
}

async function runIdentify() {
  const status = document.getElementById('g-id-status');
  status.textContent = 'Identifying...';
  const fd = new FormData();
  const f = document.getElementById('gp-file').files[0];
  if (f) fd.append('audio', f);
  else fd.append('sample', document.getElementById('gp-sample').value);
  fd.append('threshold', document.getElementById('g-thr').value);
  fd.append('top_k', '5');
  const r = await fetch('/api/identify', { method: 'POST', body: fd });
  const data = await r.json();
  if (!r.ok) {
    status.textContent = 'Error: ' + (data.detail || r.statusText);
    return;
  }
  LAST_IDENTIFY = data;
  renderIdentifyResult();
  status.textContent = 'Done.';
}

async function exportGallery() {
  window.location.href = '/api/gallery/export';
}

async function importGallery() {
  const f = document.getElementById('g-import-file').files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append('file', f);
  const r = await fetch('/api/gallery/import', { method: 'POST', body: fd });
  const data = await r.json();
  document.getElementById('g-import-file').value = '';
  document.getElementById('g-enroll-status').textContent =
    r.ok ? ('Imported ' + data.speakers.length + ' speakers.') : ('Import failed: ' + (data.detail || r.statusText));
  await refreshGallery();
}

async function resetGallery() {
  await fetch('/api/gallery/reset', { method: 'POST' });
  document.getElementById('g-enroll-status').textContent = 'Reset to 5 preset speakers.';
  await refreshGallery();
}

async function init() {
  const [hr, sr] = await Promise.all([fetch('/health'), fetch('/api/samples')]);
  const health = await hr.json();
  const samples = await sr.json();
  SAMPLES = samples.samples;
  const info = health.model || {};
  document.getElementById('model-meta').textContent =
    (info.model_name || 'ReDimNet2-B6') + ' · ' + (info.embedding_dim || 192) + '-d · ' +
    ((info.sample_rate || 16000) / 1000) + ' kHz';
  const defThr = (info.default_threshold != null ? info.default_threshold : 0.45).toFixed(2);
  document.getElementById('v-thr').value = defThr;
  document.getElementById('v-thr-val').textContent = defThr;
  document.getElementById('g-thr').value = defThr;
  document.getElementById('g-thr-val').textContent = defThr;

  populateSelect('va-sample', SAMPLES, 'speaker_a_1.wav');
  populateSelect('vb-sample', SAMPLES, 'speaker_a_2.wav');
  populateSelect('g-enroll-sample', SAMPLES, 'speaker_unknown_probe.wav');
  populateSelect('gp-sample', SAMPLES, 'speaker_a_2.wav');
  onSampleChange('va');
  onSampleChange('vb');
  onSampleChange('gp');
  await refreshGallery();
}

init();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_HTML


@app.get("/health")
def health() -> dict:
    model, gallery = _require_model()
    with _lock:
        return {
            "status": "ok",
            "model": model.info.to_dict(),
            "enrolled_speakers": gallery.list_speakers(),
        }


@app.get("/api/samples")
def api_samples() -> dict:
    available = [s for s in BUILTIN_SAMPLES if (AUDIO_DIR / s["id"]).is_file()]
    return {
        "samples": available,
        "presets": [spk for spk, _, _ in PRESET_SPEAKERS],
    }


@app.get("/api/samples/{sample_id}")
def api_sample_file(sample_id: str) -> FileResponse:
    if sample_id not in _ALLOWED_SAMPLE_IDS:
        raise HTTPException(status_code=404, detail="Sample not found")
    path = AUDIO_DIR / sample_id
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Sample file missing")
    return FileResponse(path, media_type="audio/wav", filename=sample_id)


@app.get("/api/gallery")
def api_gallery_list() -> dict:
    model, gallery = _require_model()
    with _lock:
        return {
            "speakers": _gallery_snapshot(gallery),
            "default_threshold": model.default_threshold,
        }


@app.delete("/api/gallery/{speaker_id}")
def api_gallery_delete(speaker_id: str) -> dict:
    _, gallery = _require_model()
    with _lock:
        removed = gallery.remove(speaker_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Speaker not found: {speaker_id}")
        return {"removed": speaker_id, "speakers": gallery.list_speakers()}


@app.post("/api/gallery/reset")
def api_gallery_reset() -> dict:
    model, gallery = _require_model()
    with _lock:
        _seed_preset_speakers(model, gallery)
        return {"speakers": gallery.list_speakers()}


@app.get("/api/gallery/export")
def api_gallery_export() -> Response:
    _, gallery = _require_model()
    with _lock, tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        with _lock:
            gallery.save(tmp_path)
        payload = tmp_path.read_text(encoding="utf-8")
    finally:
        tmp_path.unlink(missing_ok=True)
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="speaker_gallery.json"'},
    )


@app.post("/api/gallery/import")
async def api_gallery_import(file: UploadFile = File(...)) -> dict:
    model, gallery = _require_model()
    raw = await file.read()
    try:
        json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = Path(tf.name)
        tmp_path.write_bytes(raw)
    try:
        loaded = SpeakerGallery.load(tmp_path, model=model)
        with _lock:
            gallery.clear()
            gallery._entries.update(loaded._entries)
            return {"speakers": gallery.list_speakers()}
    except (Redimnet2SVError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/verify")
async def api_verify(
    audio_a: UploadFile | None = File(None),
    audio_b: UploadFile | None = File(None),
    sample_a: str | None = Form(None),
    sample_b: str | None = Form(None),
    threshold: float | None = Form(None),
) -> dict:
    model, _ = _require_model()
    if audio_a is not None:
        data_a = await audio_a.read()
    elif sample_a:
        data_a = _load_sample_bytes(sample_a)
    else:
        raise HTTPException(status_code=400, detail="Provide audio_a or sample_a")

    if audio_b is not None:
        data_b = await audio_b.read()
    elif sample_b:
        data_b = _load_sample_bytes(sample_b)
    else:
        raise HTTPException(status_code=400, detail="Provide audio_b or sample_b")

    try:
        t0 = time.perf_counter()
        with _lock:
            res = model.verify(data_a, data_b, threshold=threshold)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        dur_a = _wav_duration_sec(data_a)
        dur_b = _wav_duration_sec(data_b)
        total_audio_s = (dur_a or 0.0) + (dur_b or 0.0)
        out = res.to_dict()
        out["elapsed_ms"] = round(elapsed_ms, 2)
        out["rtf"] = round((elapsed_ms / 1000.0) / total_audio_s, 4) if total_audio_s > 0 else None
        return out
    except (Redimnet2SVError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/enroll")
async def api_enroll(
    speaker_id: str = Form(...),
    audio: UploadFile | None = File(None),
    sample: str | None = Form(None),
) -> dict:
    _, gallery = _require_model()
    if audio is not None:
        data = await audio.read()
    elif sample:
        data = _load_sample_bytes(sample)
    else:
        raise HTTPException(status_code=400, detail="Provide audio or sample")
    try:
        with _lock:
            gallery.enroll(speaker_id, data)
            return {"enrolled": speaker_id, "speakers": gallery.list_speakers()}
    except (Redimnet2SVError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/identify")
async def api_identify(
    audio: UploadFile | None = File(None),
    sample: str | None = Form(None),
    top_k: int = Form(5),
    threshold: float | None = Form(None),
) -> dict:
    _, gallery = _require_model()
    if audio is not None:
        data = await audio.read()
    elif sample:
        data = _load_sample_bytes(sample)
    else:
        raise HTTPException(status_code=400, detail="Provide audio or sample")
    try:
        t0 = time.perf_counter()
        with _lock:
            res = gallery.identify(data, top_k=top_k, threshold=threshold)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out = res.to_dict()
        out["elapsed_ms"] = round(elapsed_ms, 2)
        return out
    except (Redimnet2SVError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
