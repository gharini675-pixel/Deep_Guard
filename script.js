/**
 * DeepGuard AI — Frontend Script
 * Handles: file upload, backend integration, results display,
 *          localStorage history, export, toasts, sidebar.
 */

'use strict';

// ── Config ────────────────────────────────────────────────────────────────────
const API_BASE      = (typeof window !== 'undefined' && window.location.origin && window.location.origin.startsWith('http')) ? window.location.origin : 'http://localhost:5000';
const ANALYZE_URL   = `${API_BASE}/analyze`;
const HEALTH_URL    = `${API_BASE}/health`;
const HISTORY_KEY   = 'dg_history';
const MAX_HISTORY   = 20;

// ── DOM refs ──────────────────────────────────────────────────────────────────
const dropZone        = document.getElementById('drop-zone');
const fileInput       = document.getElementById('file-input');
const browseBtn       = document.getElementById('browse-btn');
const previewWrap     = document.getElementById('preview-wrap');
const previewImg      = document.getElementById('preview-img');
const previewVid      = document.getElementById('preview-vid');
const previewName     = document.getElementById('preview-name');
const previewSize     = document.getElementById('preview-size');
const analyzeBtn      = document.getElementById('analyze-btn');

const loaderCard      = document.getElementById('loader-card');
const loaderStep      = document.getElementById('loader-step');
const stepDots        = [1,2,3,4].map(i => document.getElementById(`step-${i}`));

const resultsGrid     = document.getElementById('results-grid');
const verdictCard     = document.getElementById('verdict-card');
const verdictIconWrap = document.getElementById('verdict-icon-wrap');
const verdictIcon     = document.getElementById('verdict-icon');
const verdictValue    = document.getElementById('verdict-value');
const confValue       = document.getElementById('conf-value');
const confBarFill     = document.getElementById('conf-bar-fill');
const confBarBg       = document.getElementById('conf-bar-bg');

const sigFwPct  = document.getElementById('sig-fw-pct');
const sigFwBar  = document.getElementById('sig-fw-bar');
const sigLsPct  = document.getElementById('sig-ls-pct');
const sigLsBar  = document.getElementById('sig-ls-bar');
const sigNmPct  = document.getElementById('sig-nm-pct');
const sigNmBar  = document.getElementById('sig-nm-bar');
const modeBadge = document.getElementById('mode-badge');

const metaModel     = document.getElementById('meta-model');
const metaDataset   = document.getElementById('meta-dataset');
const metaAccuracy  = document.getElementById('meta-accuracy');
const metaFramesItem= document.getElementById('meta-frames-item');
const metaFrames    = document.getElementById('meta-frames');

const explanationText = document.getElementById('explanation-text');
const hashValue       = document.getElementById('hash-value');
const copyHashBtn     = document.getElementById('copy-hash-btn');
const resetBtn        = document.getElementById('reset-btn');
const exportBtn       = document.getElementById('export-btn');

const errorBanner  = document.getElementById('error-banner');
const errorText    = document.getElementById('error-text');
const errorCloseBtn= document.getElementById('error-close-btn');

const historyBtn    = document.getElementById('history-btn');
const historyBadge  = document.getElementById('history-badge');
const sidebar       = document.getElementById('sidebar');
const sidebarClose  = document.getElementById('sidebar-close-btn');
const sidebarOverlay= document.getElementById('sidebar-overlay');
const historyList   = document.getElementById('history-list');
const historyEmpty  = document.getElementById('history-empty');
const clearHistoryBtn = document.getElementById('clear-history-btn');

const statusPill  = document.getElementById('backend-status-pill');
const statusDot   = document.getElementById('status-dot');
const statusText  = document.getElementById('status-text');

const toastContainer = document.getElementById('toast-container');

// ── State ─────────────────────────────────────────────────────────────────────
let currentFile   = null;
let currentResult = null;
let loadingTimer  = null;

// ── Health check ──────────────────────────────────────────────────────────────

async function checkHealth() {
  try {
    const res = await fetch(HEALTH_URL, { signal: AbortSignal.timeout(4000) });
    if (res.ok) {
      const data = await res.json();
      statusPill.className = 'status-pill online';
      statusText.textContent = data.realModel ? 'Model Ready' : 'Simulation Mode';
    } else {
      setOffline();
    }
  } catch {
    setOffline();
  }
}

function setOffline() {
  statusPill.className = 'status-pill offline';
  statusText.textContent = 'Backend Offline';
}

checkHealth();
setInterval(checkHealth, 30_000);

// ── Drag & Drop ───────────────────────────────────────────────────────────────

dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFileSelected(file);
});

dropZone.addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
});

browseBtn.addEventListener('click', e => {
  e.stopPropagation();
  fileInput.click();
});
dropZone.addEventListener('click', e => {
  if (!previewWrap.hidden) return; // don't re-open if preview showing
  if (e.target === browseBtn || browseBtn.contains(e.target)) return;
  fileInput.click();
});
fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) handleFileSelected(fileInput.files[0]);
});

// ── File selection ────────────────────────────────────────────────────────────

function handleFileSelected(file) {
  const allowed = /\.(png|jpe?g|webp|gif|bmp|mp4|avi|mov|mkv|webm)$/i;
  if (!allowed.test(file.name)) {
    showError('Unsupported file type. Please upload an image (JPG, PNG, WEBP, GIF) or video (MP4, MOV, AVI, MKV, WEBM).');
    return;
  }
  if (file.size > 50 * 1024 * 1024) {
    showError('File is too large. Maximum allowed size is 50 MB.');
    return;
  }

  currentFile = file;
  hideError();
  hideResults();
  showPreview(file);
}

function showPreview(file) {
  const isVideo = file.type.startsWith('video/') || /\.(mp4|avi|mov|mkv|webm)$/i.test(file.name);
  const url = URL.createObjectURL(file);

  previewImg.hidden = true;
  previewVid.hidden = true;

  if (isVideo) {
    previewVid.src = url;
    previewVid.hidden = false;
    previewVid.play().catch(() => {});
  } else {
    previewImg.src = url;
    previewImg.hidden = false;
  }

  previewName.textContent = truncate(file.name, 36);
  previewSize.textContent = formatSize(file.size);
  previewWrap.hidden = false;
}

// ── Analyze ───────────────────────────────────────────────────────────────────

analyzeBtn.addEventListener('click', () => {
  if (currentFile) runAnalysis(currentFile);
});

async function runAnalysis(file) {
  hideError();
  hideResults();
  showLoader();

  const form = new FormData();
  form.append('file', file);

  try {
    const res = await fetch(ANALYZE_URL, {
      method: 'POST',
      body: form,
      signal: AbortSignal.timeout(60_000),
    });

    const data = await res.json();
    hideLoader();

    if (!res.ok) {
      showError(data.error || `Server error (${res.status}). Please try again.`);
      return;
    }

    currentResult = data;
    renderResults(data, file);
    saveToHistory(data, file);

  } catch (err) {
    hideLoader();
    if (err.name === 'TimeoutError') {
      showError('Request timed out. Make sure the backend is running at localhost:5000.');
    } else if (err.name === 'TypeError') {
      showError('Cannot reach the backend. Start it with: python app.py');
    } else {
      showError('An unexpected error occurred. Please try again.');
    }
  }
}

// ── Loader ────────────────────────────────────────────────────────────────────

const LOADER_STEPS = [
  'Preprocessing media…',
  'Running EfficientNet-B0 inference…',
  'Computing forensic signals…',
  'Generating report…',
];

function showLoader() {
  dropZone.hidden = true;
  loaderCard.hidden = false;

  let step = 0;
  loaderStep.textContent = LOADER_STEPS[0];
  stepDots.forEach((d, i) => d.classList.toggle('active', i === 0));

  loadingTimer = setInterval(() => {
    step = (step + 1) % LOADER_STEPS.length;
    loaderStep.textContent = LOADER_STEPS[step];
    stepDots.forEach((d, i) => d.classList.toggle('active', i === step));
  }, 700);
}

function hideLoader() {
  clearInterval(loadingTimer);
  loaderCard.hidden = true;
  dropZone.hidden = false;
}

// ── Results rendering ─────────────────────────────────────────────────────────

function renderResults(data, file) {
  const verdict = data.verdict;  // "Real" | "Deepfake" | "Suspicious"
  const conf    = data.confidence;
  const signals = data.signals || {};
  const verdictClass = verdict === 'Real' ? 'real' : verdict === 'Deepfake' ? 'fake' : 'sus';

  // Verdict icon
  verdictIconWrap.className = `verdict-icon-wrap ${verdictClass}`;
  const iconNames = { real: 'shield-check', fake: 'shield-warning', sus: 'warning' };
  verdictIcon.setAttribute('name', iconNames[verdictClass] || 'shield');
  verdictValue.className = `verdict-value ${verdictClass}`;
  verdictValue.textContent = verdict;

  // Confidence bar
  confValue.textContent = `${conf.toFixed(1)}%`;
  confBarBg.setAttribute('aria-valuenow', Math.round(conf));
  confBarFill.className = `conf-bar-fill ${verdictClass}`;
  // Animate after frame
  requestAnimationFrame(() => {
    requestAnimationFrame(() => { confBarFill.style.width = `${conf}%`; });
  });

  // Meta
  metaModel.textContent   = data.model    || 'EfficientNet-B0';
  metaDataset.textContent = data.dataset  || 'FaceForensics++';
  metaAccuracy.textContent= `${data.accuracy || '96.4%'} accuracy`;

  if (data.framesAnalyzed && data.framesAnalyzed > 1) {
    metaFramesItem.style.display = 'flex';
    metaFrames.textContent = `${data.framesAnalyzed} frames analysed`;
  }

  // Signals
  renderSignal(signals.faceWarping,   sigFwPct, sigFwBar, verdictClass);
  renderSignal(signals.lipSync,       sigLsPct, sigLsBar, verdictClass);
  renderSignal(signals.noiseMismatch, sigNmPct, sigNmBar, verdictClass);

  // Mode badge
  modeBadge.textContent  = data.mode === 'inference' ? '🧠 Real AI Inference' : '🔮 Simulation Mode';
  modeBadge.className    = `mode-badge ${data.mode === 'inference' ? 'inference' : 'simulation'}`;

  // Explanation
  explanationText.textContent = data.explanation || '—';

  // Hash
  hashValue.textContent = data.hash || '—';

  // Show results
  resultsGrid.hidden = false;
  previewWrap.hidden = true;

  // Scroll into view
  resultsGrid.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  showToast(`Analysis complete — ${verdict} (${conf.toFixed(1)}%)`, verdictClass === 'real' ? 'success' : 'error');
}

function renderSignal(value, pctEl, barEl, verdictClass) {
  const pct = Math.round((value || 0) * 100);
  pctEl.textContent = `${pct}%`;
  pctEl.style.color = signalColor(pct);
  barEl.style.background = signalGradient(pct);
  requestAnimationFrame(() => {
    requestAnimationFrame(() => { barEl.style.width = `${pct}%`; });
  });
}

function signalColor(pct) {
  if (pct >= 70) return 'var(--c-fake)';
  if (pct >= 45) return 'var(--c-sus)';
  return 'var(--c-real)';
}
function signalGradient(pct) {
  if (pct >= 70) return 'linear-gradient(90deg,#b91c1c,#ef4444)';
  if (pct >= 45) return 'linear-gradient(90deg,#b45309,#f59e0b)';
  return 'linear-gradient(90deg,#059669,#10b981)';
}

// ── Reset / scan another ──────────────────────────────────────────────────────

resetBtn.addEventListener('click', resetUI);

function resetUI() {
  currentFile   = null;
  currentResult = null;
  hideResults();
  hideError();
  previewWrap.hidden = true;
  previewImg.src = '';
  previewVid.src = '';
  fileInput.value = '';
  confBarFill.style.width = '0%';
  metaFramesItem.style.display = 'none';
  [sigFwBar, sigLsBar, sigNmBar].forEach(b => b.style.width = '0%');
  dropZone.hidden = false;
  dropZone.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function hideResults() { resultsGrid.hidden = true; }

// ── Export report ─────────────────────────────────────────────────────────────

exportBtn.addEventListener('click', () => {
  if (!currentResult) return;
  const r = currentResult;
  const s = r.signals || {};

  const md = [
    `# DeepGuard AI — Forensic Report`,
    `**Date:** ${new Date().toLocaleString()}`,
    `**Verdict:** ${r.verdict}`,
    `**Confidence:** ${r.confidence?.toFixed?.(1) ?? r.confidence}%`,
    ``,
    `## Model Details`,
    `- Model   : ${r.model}`,
    `- Dataset : ${r.dataset}`,
    `- Accuracy: ${r.accuracy}`,
    `- Mode    : ${r.mode}`,
    ``,
    `## Forensic Signals`,
    `- Face Warping   : ${Math.round((s.faceWarping   || 0) * 100)}%`,
    `- Lip Sync       : ${Math.round((s.lipSync       || 0) * 100)}%`,
    `- Noise Mismatch : ${Math.round((s.noiseMismatch || 0) * 100)}%`,
    ``,
    `## AI Explanation`,
    r.explanation,
    ``,
    `## File Integrity`,
    `SHA-256: ${r.hash}`,
    ``,
    `---`,
    `Generated by DeepGuard AI`,
  ].join('\n');

  const blob = new Blob([md], { type: 'text/markdown' });
  const a    = document.createElement('a');
  a.href     = URL.createObjectURL(blob);
  a.download = `deepguard-report-${Date.now()}.md`;
  a.click();
  showToast('Report exported successfully.', 'success');
});

// ── Copy hash ─────────────────────────────────────────────────────────────────

copyHashBtn.addEventListener('click', async () => {
  const hash = hashValue.textContent;
  if (!hash || hash === '—') return;
  try {
    await navigator.clipboard.writeText(hash);
    copyHashBtn.classList.add('copied');
    copyHashBtn.querySelector('ph-icon').setAttribute('name', 'check');
    showToast('Hash copied to clipboard.', 'success');
    setTimeout(() => {
      copyHashBtn.classList.remove('copied');
      copyHashBtn.querySelector('ph-icon').setAttribute('name', 'copy');
    }, 2000);
  } catch {
    showToast('Could not copy — please copy manually.', 'error');
  }
});

// ── Error ─────────────────────────────────────────────────────────────────────

function showError(msg) {
  errorText.textContent = msg;
  errorBanner.hidden = false;
}
function hideError() { errorBanner.hidden = true; }
errorCloseBtn.addEventListener('click', hideError);

// ── Sidebar / History ─────────────────────────────────────────────────────────

historyBtn.addEventListener('click', openSidebar);
sidebarClose.addEventListener('click', closeSidebar);
sidebarOverlay.addEventListener('click', closeSidebar);

function openSidebar() {
  sidebar.classList.add('open');
  sidebarOverlay.classList.add('visible');
  sidebarOverlay.setAttribute('aria-hidden', 'false');
  renderHistory();
}
function closeSidebar() {
  sidebar.classList.remove('open');
  sidebarOverlay.classList.remove('visible');
  sidebarOverlay.setAttribute('aria-hidden', 'true');
}

function loadHistory() {
  try { return JSON.parse(localStorage.getItem(HISTORY_KEY)) || []; }
  catch { return []; }
}
function saveHistory(entries) {
  localStorage.setItem(HISTORY_KEY, JSON.stringify(entries));
}

function saveToHistory(data, file) {
  const history = loadHistory();
  const entry = {
    id        : Date.now(),
    timestamp : new Date().toISOString(),
    fileName  : file.name,
    fileSize  : file.size,
    verdict   : data.verdict,
    confidence: data.confidence,
    signals   : data.signals,
    hash      : data.hash,
    model     : data.model,
    dataset   : data.dataset,
    accuracy  : data.accuracy,
    explanation: data.explanation,
    mode      : data.mode,
    framesAnalyzed: data.framesAnalyzed,
    fileType  : data.fileType,
  };
  history.unshift(entry);
  if (history.length > MAX_HISTORY) history.splice(MAX_HISTORY);
  saveHistory(history);
  updateBadge(history.length);
}

function updateBadge(count) {
  if (count > 0) {
    historyBadge.textContent = count;
    historyBadge.style.display = 'grid';
  } else {
    historyBadge.style.display = 'none';
  }
}

function renderHistory() {
  const history = loadHistory();
  updateBadge(history.length);
  historyList.innerHTML = '';

  if (history.length === 0) {
    const li = document.createElement('li');
    li.className = 'history-empty';
    li.id = 'history-empty';
    li.innerHTML = `
      <ph-icon name="folder-open" weight="duotone" class="history-empty-icon"></ph-icon>
      <p>No scans yet. Upload a file to begin.</p>`;
    historyList.appendChild(li);
    return;
  }

  history.forEach(entry => {
    const li     = document.createElement('li');
    li.className = 'history-item';
    li.tabIndex  = 0;
    li.setAttribute('role', 'button');
    li.setAttribute('aria-label', `View result for ${entry.fileName}`);

    const verdictClass = entry.verdict === 'Real' ? 'real' : entry.verdict === 'Deepfake' ? 'fake' : 'sus';
    const relTime = formatRelativeTime(entry.timestamp);

    li.innerHTML = `
      <div class="history-item-top">
        <span class="h-verdict ${verdictClass}">${entry.verdict}</span>
        <span class="h-conf">${entry.confidence?.toFixed?.(1) ?? entry.confidence}%</span>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center">
        <span class="h-name">${entry.fileName}</span>
        <span class="h-time">${relTime}</span>
      </div>`;

    li.addEventListener('click', () => {
      currentResult = entry;
      renderResults(entry, { name: entry.fileName, size: entry.fileSize || 0 });
      closeSidebar();
    });
    li.addEventListener('keydown', e => {
      if (e.key === 'Enter') li.click();
    });

    historyList.appendChild(li);
  });
}

clearHistoryBtn.addEventListener('click', () => {
  saveHistory([]);
  updateBadge(0);
  renderHistory();
  showToast('History cleared.', 'success');
});

// Initialise badge on load
updateBadge(loadHistory().length);

// ── Toast notifications ───────────────────────────────────────────────────────

function showToast(message, type = 'success') {
  const iconMap = { success: 'check-circle', error: 'warning-circle' };
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.innerHTML = `<ph-icon name="${iconMap[type] || 'info'}" weight="fill" style="font-size:18px;color:${type === 'success' ? 'var(--c-real)' : 'var(--c-fake)'}"></ph-icon>${message}`;
  toastContainer.appendChild(toast);

  setTimeout(() => {
    toast.style.animation = 'toastOut 0.3s ease both';
    toast.addEventListener('animationend', () => toast.remove());
  }, 3500);
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function formatSize(bytes) {
  if (bytes < 1024)       return `${bytes} B`;
  if (bytes < 1024**2)    return `${(bytes/1024).toFixed(1)} KB`;
  return `${(bytes/1024**2).toFixed(1)} MB`;
}

function truncate(str, len) {
  return str.length > len ? str.slice(0, len - 1) + '…' : str;
}

function formatRelativeTime(iso) {
  const diff = Date.now() - new Date(iso).getTime();
  const sec = Math.floor(diff / 1000);
  if (sec < 60)   return 'just now';
  const min = Math.floor(sec / 60);
  if (min < 60)   return `${min}m ago`;
  const hr = Math.floor(min / 60);
  if (hr < 24)    return `${hr}h ago`;
  return `${Math.floor(hr / 24)}d ago`;
}
