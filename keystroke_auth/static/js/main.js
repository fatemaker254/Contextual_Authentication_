/* ══════════════════════════════════════════════
   KEYSTROKE AUTH — FRONTEND LOGIC
   ══════════════════════════════════════════════ */

// ─── STATE ───────────────────────────────────────
const state = {
  mode: null,
  user: '',
  threshold: 70,

  // Mode 1: raw events + text
  events: [],   // [{type:'Down'|'Up', time: ms}]
  text: '',

  // Mode 2&3: structured timings (like Python's final_timings)
  timings: [],          // [{down: sec, up: sec}]
  tempPresses: {},      // key -> down timestamp

  isRecording: false,
};

// ─── DOM REFS ─────────────────────────────────────
const steps = {
  mode:   document.getElementById('step-mode'),
  config: document.getElementById('step-config'),
  type:   document.getElementById('step-type'),
  result: document.getElementById('step-result'),
};
const progressFill  = document.getElementById('progress-fill');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingText    = document.getElementById('loading-text');

// ─── STEP NAVIGATION ─────────────────────────────
function showStep(name) {
  Object.values(steps).forEach(s => s.classList.remove('active'));
  steps[name].classList.add('active');
  const pcts = { mode: 10, config: 35, type: 65, result: 100 };
  progressFill.style.width = pcts[name] + '%';
}

// ─── MODE SELECTION ──────────────────────────────
document.querySelectorAll('.mode-card').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.mode-card').forEach(b => b.classList.remove('selected'));
    btn.classList.add('selected');
    state.mode = parseInt(btn.dataset.mode);
    setTimeout(() => goToConfig(), 200);
  });
});

async function goToConfig() {
  const configTitle = document.getElementById('config-title');
  const names = { 1: 'Individual User Model', 2: 'Combined Model (Basic)', 3: 'Dynamic Dataset Model' };
  configTitle.textContent = names[state.mode];

  const userInput  = document.getElementById('username-input');
  const userSelect = document.getElementById('username-select');

  if (state.mode === 1) {
    userInput.style.display  = '';
    userSelect.style.display = 'none';
  } else {
    userInput.style.display  = 'none';
    userSelect.style.display = '';
    userSelect.innerHTML = '<option value="">Loading users…</option>';
    try {
      const res   = await fetch(`/api/users/${state.mode}`);
      const data  = await res.json();
      if (data.error) throw new Error(data.error);
      userSelect.innerHTML = '<option value="">— select user —</option>' +
        data.users.map(u => `<option value="${u}">${u}</option>`).join('');
    } catch (e) {
      userSelect.innerHTML = `<option value="">⚠ ${e.message}</option>`;
    }
  }

  document.getElementById('user-error').textContent = '';
  showStep('config');
}

// ─── THRESHOLD SLIDER ────────────────────────────
const slider     = document.getElementById('threshold-slider');
const threshVal  = document.getElementById('thresh-val');
const sliderFill = document.getElementById('slider-fill');

function updateSlider() {
  const pct = slider.value + '%';
  threshVal.textContent   = slider.value;
  sliderFill.style.width  = pct;
  state.threshold         = parseInt(slider.value);
}
slider.addEventListener('input', updateSlider);
updateSlider();

// ─── CONFIG NAVIGATION ───────────────────────────
document.getElementById('btn-back-config').addEventListener('click', () => showStep('mode'));

document.getElementById('btn-proceed').addEventListener('click', () => {
  const userInput  = document.getElementById('username-input');
  const userSelect = document.getElementById('username-select');
  const errEl      = document.getElementById('user-error');

  const user = state.mode === 1
    ? userInput.value.trim()
    : userSelect.value.trim();

  if (!user) {
    errEl.textContent = state.mode === 1 ? 'Enter a username.' : 'Select a user.';
    return;
  }
  errEl.textContent = '';
  state.user = user;
  state.threshold = parseInt(slider.value);

  document.getElementById('display-user').textContent   = user;
  document.getElementById('display-thresh').textContent = state.threshold + '%';

  const hint = state.mode === 1
    ? 'Type any sentence and press ENTER'
    : 'Type at least 11 characters and press ENTER';
  document.getElementById('typing-instruction').textContent = hint;

  resetTyping();
  showStep('type');
});

// ─── TYPING CAPTURE ──────────────────────────────
const typingField = document.getElementById('typing-field');
const typedText   = document.getElementById('typed-text');
const ksCount     = document.getElementById('keystroke-count');
const analyzeBtn  = document.getElementById('btn-analyze');
const typingHint  = document.getElementById('typing-hint');

function resetTyping() {
  state.events     = [];
  state.text       = '';
  state.timings    = [];
  state.tempPresses = {};
  state.isRecording = false;
  typedText.textContent = '';
  ksCount.textContent   = '0 keystrokes';
  analyzeBtn.disabled   = true;
  typingHint.textContent = 'Click above to start typing';
  clearWave();
}

// Make field focusable
typingField.addEventListener('focus', () => {
  state.isRecording = true;
  typingHint.textContent = 'Recording… press ENTER when done';
});
typingField.addEventListener('blur', () => {
  typingHint.textContent = 'Click above to resume typing';
});

// Intercept ALL keydown/keyup
document.addEventListener('keydown', handleKeyDown);
document.addEventListener('keyup',   handleKeyUp);

function handleKeyDown(e) {
  if (!state.isRecording) return;

  const now = Date.now();

  if (e.key === 'Enter') {
    e.preventDefault();
    state.isRecording = false;
    checkAnalyzeReady();
    return;
  }
  if (e.key === 'Backspace') {
    e.preventDefault();
    state.text = state.text.slice(0, -1);
    typedText.textContent = state.text;
    state.events.push({ type: 'Down', time: now });
    return;
  }
  if (e.key.length !== 1) return; // skip modifier keys

  e.preventDefault();

  const ch = e.key;
  state.text += ch;
  typedText.textContent = state.text;
  state.events.push({ type: 'Down', time: now });

  // Mode 2&3: track down time per key for structured timings
  const keyId = ch + '_' + now; // unique enough; use physical key
  if (!state.tempPresses[ch]) {
    state.tempPresses[ch] = now / 1000; // store in seconds
  }

  updateCounter();
  drawWave();
}

function handleKeyUp(e) {
  if (!state.isRecording) return;
  const now = Date.now();

  if (e.key.length !== 1 && e.key !== 'Backspace') return;

  state.events.push({ type: 'Up', time: now });

  // Mode 2&3: finalise timing pair
  const ch = e.key;
  if (state.tempPresses[ch] !== undefined) {
    state.timings.push({
      down: state.tempPresses[ch],
      up: now / 1000,
    });
    delete state.tempPresses[ch];
  }
}

function updateCounter() {
  const downs = state.events.filter(ev => ev.type === 'Down').length;
  ksCount.textContent = `${downs} keystroke${downs !== 1 ? 's' : ''}`;
}

function checkAnalyzeReady() {
  const downs = state.events.filter(ev => ev.type === 'Down').length;
  const minRequired = state.mode === 1 ? 5 : 11;
  if (downs >= minRequired) {
    analyzeBtn.disabled = false;
    typingHint.textContent = `✓ ${downs} keystrokes captured — click ANALYZE`;
  } else {
    typingHint.textContent = `⚠ Need ${minRequired} keystrokes, got ${downs}. Keep typing.`;
    state.isRecording = true; // allow more typing
  }
}

document.getElementById('btn-back-type').addEventListener('click', () => {
  resetTyping();
  showStep('config');
});

// ─── WAVEFORM CANVAS ─────────────────────────────
const canvas  = document.getElementById('wave-canvas');
const ctx2d   = canvas.getContext('2d');
const waveData = [];

function clearWave() {
  waveData.length = 0;
  ctx2d.clearRect(0, 0, canvas.width, canvas.height);
}

function drawWave() {
  const downs = state.events.filter(ev => ev.type === 'Down');
  if (downs.length < 2) return;

  const last2 = downs.slice(-2);
  const interval = last2[1].time - last2[0].time;
  // Normalise: fast = tall bar
  const height = Math.max(4, Math.min(50, 2000 / (interval + 1)));
  waveData.push(height);

  const W = canvas.width, H = canvas.height;
  ctx2d.clearRect(0, 0, W, H);

  const barW = 6, gap = 3, total = Math.floor(W / (barW + gap));
  const slice = waveData.slice(-total);

  ctx2d.fillStyle = getComputedStyle(document.documentElement)
    .getPropertyValue('--accent').trim() || '#00d4ff';

  slice.forEach((h, i) => {
    const x = W - (slice.length - i) * (barW + gap);
    const y = (H - h) / 2;
    ctx2d.globalAlpha = 0.4 + 0.6 * (i / slice.length);
    ctx2d.fillRect(x, y, barW, h);
  });
  ctx2d.globalAlpha = 1;
}

// ─── ANALYSE ─────────────────────────────────────
analyzeBtn.addEventListener('click', async () => {
  loadingText.textContent = 'Analysing keystroke dynamics…';
  loadingOverlay.classList.remove('hidden');

  const payload = {
    mode:      state.mode,
    user:      state.user,
    threshold: state.threshold,
    events:    state.events,
    text:      state.text,
    timings:   state.timings,
  };

  try {
    const res  = await fetch('/api/authenticate', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify(payload),
    });
    const data = await res.json();

    loadingOverlay.classList.add('hidden');

    if (data.error) {
      alert('Error: ' + data.error);
      return;
    }

    renderResult(data);
    showStep('result');
  } catch (err) {
    loadingOverlay.classList.add('hidden');
    alert('Network error: ' + err.message);
  }
});

// ─── RESULT RENDERING ────────────────────────────
function renderResult(data) {
  const card         = document.getElementById('result-card');
  const iconEl       = document.getElementById('result-icon');
  const statusEl     = document.getElementById('result-status');
  const scoreNumEl   = document.getElementById('score-number');
  const ringFill     = document.getElementById('ring-fill');
  const detailsEl    = document.getElementById('result-details');

  card.classList.remove('granted', 'denied');
  card.classList.add(data.granted ? 'granted' : 'denied');

  iconEl.textContent   = data.granted ? '✅' : '🚫';
  statusEl.textContent = data.granted ? 'ACCESS GRANTED' : 'ACCESS DENIED';

  // Animate score number
  animateNumber(scoreNumEl, 0, Math.round(data.score), 800);

  // Ring animation — circumference = 2π×52 ≈ 326.73
  const circ = 326.73;
  const offset = circ - (data.score / 100) * circ;
  ringFill.style.strokeDashoffset = offset;

  // Details
  let html = `
    <div class="detail-row"><span>User</span><span class="detail-val">${data.user}</span></div>
    <div class="detail-row"><span>Score</span><span class="detail-accent">${data.score}%</span></div>
    <div class="detail-row"><span>Threshold</span><span class="detail-val">${data.threshold}%</span></div>
    <div class="detail-row"><span>Mode</span><span class="detail-val">Mode ${data.mode}</span></div>
  `;

  if (data.predicted_user !== undefined) {
    html += `<div class="detail-row"><span>Best Match</span><span class="detail-val">${data.predicted_user} (${data.predicted_conf}%)</span></div>`;
    html += `<div class="detail-row"><span>2nd Closest</span><span class="detail-val">${data.second_user} (${data.second_conf}%)</span></div>`;
  }

  if (data.dataset_updated !== undefined) {
    html += `<div class="detail-row"><span>Dataset Updated</span><span class="detail-val">${data.dataset_updated ? '✓ Yes' : '✗ No'}</span></div>`;
  }

  if (!data.granted && data.predicted_user && data.predicted_user !== data.user) {
    html += `<div class="detail-row" style="margin-top:.5rem; color:var(--denied)"><span>⚠</span><span>Pattern closer to: ${data.predicted_user}</span></div>`;
  }

  detailsEl.innerHTML = html;
}

function animateNumber(el, from, to, duration) {
  const start = performance.now();
  function tick(now) {
    const t = Math.min((now - start) / duration, 1);
    const ease = 1 - Math.pow(1 - t, 3);
    el.textContent = Math.round(from + (to - from) * ease);
    if (t < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

// ─── RESTART ─────────────────────────────────────
document.getElementById('btn-restart').addEventListener('click', () => {
  resetTyping();
  document.querySelectorAll('.mode-card').forEach(b => b.classList.remove('selected'));
  state.mode = null;
  showStep('mode');
});

// ─── INIT ─────────────────────────────────────────
showStep('mode');
