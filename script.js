/* =========================================================================
   FaceMark AI — Client-side face recognition attendance system (MTCNN)
   -------------------------------------------------------------------------
   Uses face-api.js with the MTCNN detector. All data (registered face
   signatures + attendance log) is stored in localStorage on this device.
   ========================================================================= */

(() => {
  'use strict';

  // ------------------------------ Config ------------------------------
  const CONFIG = {
    MODELS_URL: './models',
    TRAINING_SAMPLES: 30,
    CAPTURE_INTERVAL_MS: 350,      // between successful training captures
    DETECTION_INTERVAL_MS: 500,    // attendance loop interval
    RECOGNITION_THRESHOLD: 0.5,    // FaceMatcher distance (lower = stricter)
    ATTENDANCE_COOLDOWN_MIN: 30,   // don't re-log same user within N minutes
    MTCNN_OPTS: {
      minFaceSize: 120,
      scaleFactor: 0.8,
      maxNumScales: 8,
      scoreThresholds: [0.6, 0.7, 0.7],
    },
    STORAGE_KEYS: {
      users: 'fads_users_v1',
      attendance: 'fads_attendance_v1',
      settings: 'fads_settings_v1',
    },
  };

  // ------------------------------ State ------------------------------
  const state = {
    modelsReady: false,
    users: [],           // {id, name, descriptors: number[][], createdAt}
    attendance: [],      // {id, userId, name, timestamp}
    faceMatcher: null,
    train: {
      running: false,
      samples: 0,
      descriptors: [],
      lastCaptureAt: 0,
      stream: null,
      rafId: null,
    },
    attend: {
      running: false,
      stream: null,
      loopId: null,
      lastAnnouncedUserId: null,
      lastAnnounceAt: 0,
    },
    settings: { voiceEnabled: true },
  };

  // ------------------------------ DOM refs ------------------------------
  const $ = (sel) => document.querySelector(sel);
  const el = {
    navLinks: document.querySelectorAll('[data-nav]'),
    views: document.querySelectorAll('.view'),
    modelStatusText: $('#modelStatusText'),
    modelStatusDot: $('#modelStatusDot'),
    navStatus: $('.nav-status'),

    // stats
    statUsers: $('#statUsers'),
    statToday: $('#statToday'),
    statTotal: $('#statTotal'),

    // train
    trainVideo: $('#trainVideo'),
    trainOverlay: $('#trainOverlay'),
    trainName: $('#trainName'),
    trainStatusBadge: $('#trainStatusBadge'),
    trainStatusText: $('#trainStatusText'),
    trainHint: $('#trainHint'),
    trainProgressBar: $('#trainProgressBar'),
    trainProgressText: $('#trainProgressText'),
    btnStartTraining: $('#btnStartTraining'),
    btnCancelTraining: $('#btnCancelTraining'),

    // attend
    attendVideo: $('#attendVideo'),
    attendOverlay: $('#attendOverlay'),
    attendStatusText: $('#attendStatusText'),
    attendBanner: $('#attendBanner'),
    bannerAvatar: $('#bannerAvatar'),
    bannerLabel: $('#bannerLabel'),
    bannerName: $('#bannerName'),
    bannerConfidence: $('#bannerConfidence'),
    bannerTime: $('#bannerTime'),
    bannerStatus: $('#bannerStatus'),
    btnStartAttend: $('#btnStartAttend'),
    btnStopAttend: $('#btnStopAttend'),
    voiceToggle: $('#voiceToggle'),
    todayLog: $('#todayLog'),
    todayCount: $('#todayCount'),

    // records
    searchName: $('#searchName'),
    filterFrom: $('#filterFrom'),
    filterTo: $('#filterTo'),
    recordsBody: $('#recordsBody'),
    usersList: $('#usersList'),
    usersCount: $('#usersCount'),
    btnExportCsv: $('#btnExportCsv'),
    btnClearRecords: $('#btnClearRecords'),

    // shared
    toasts: $('#toasts'),
    confetti: $('#confetti'),
  };

  // ============================================================
  //                           STORAGE
  // ============================================================
  const storage = {
    load() {
      try {
        state.users = JSON.parse(localStorage.getItem(CONFIG.STORAGE_KEYS.users) || '[]');
        state.attendance = JSON.parse(localStorage.getItem(CONFIG.STORAGE_KEYS.attendance) || '[]');
        const s = JSON.parse(localStorage.getItem(CONFIG.STORAGE_KEYS.settings) || 'null');
        if (s) state.settings = { ...state.settings, ...s };
      } catch (err) {
        console.warn('Storage load failed:', err);
      }
    },
    saveUsers() {
      localStorage.setItem(CONFIG.STORAGE_KEYS.users, JSON.stringify(state.users));
    },
    saveAttendance() {
      localStorage.setItem(CONFIG.STORAGE_KEYS.attendance, JSON.stringify(state.attendance));
    },
    saveSettings() {
      localStorage.setItem(CONFIG.STORAGE_KEYS.settings, JSON.stringify(state.settings));
    },
  };

  // ============================================================
  //                          UTILITIES
  // ============================================================
  const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);

  const initials = (name) => {
    return name
      .split(/\s+/)
      .filter(Boolean)
      .slice(0, 2)
      .map((s) => s[0].toUpperCase())
      .join('') || '?';
  };

  const formatTime = (d) => {
    return d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  };
  const formatDate = (d) => d.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: '2-digit' });
  const isSameLocalDay = (a, b) => {
    return a.getFullYear() === b.getFullYear() && a.getMonth() === b.getMonth() && a.getDate() === b.getDate();
  };

  const toast = (msg, kind = 'info', ms = 3000) => {
    const t = document.createElement('div');
    t.className = `toast ${kind}`;
    const iconMap = { info: 'ℹ️', success: '✅', error: '⚠️' };
    t.innerHTML = `<span class="toast-icon">${iconMap[kind] || 'ℹ️'}</span><span>${msg}</span>`;
    el.toasts.appendChild(t);
    setTimeout(() => {
      t.classList.add('leaving');
      t.addEventListener('animationend', () => t.remove(), { once: true });
    }, ms);
  };

  const speak = (text) => {
    if (!state.settings.voiceEnabled) return;
    if (!('speechSynthesis' in window)) return;
    try {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = 'en-US';
      u.rate = 1.02;
      u.pitch = 1.0;
      window.speechSynthesis.speak(u);
    } catch (err) { /* ignore */ }
  };

  // ============================================================
  //                       MODEL LOADING
  // ============================================================
  async function loadModels() {
    try {
      el.modelStatusText.textContent = 'Loading MTCNN…';
      await faceapi.nets.mtcnn.loadFromUri(CONFIG.MODELS_URL);
      el.modelStatusText.textContent = 'Loading landmarks…';
      await faceapi.nets.faceLandmark68Net.loadFromUri(CONFIG.MODELS_URL);
      el.modelStatusText.textContent = 'Loading recognition…';
      await faceapi.nets.faceRecognitionNet.loadFromUri(CONFIG.MODELS_URL);

      state.modelsReady = true;
      el.navStatus.classList.add('ready');
      el.modelStatusText.textContent = 'Models ready';
      toast('AI models loaded successfully.', 'success');
      rebuildFaceMatcher();
    } catch (err) {
      console.error(err);
      el.navStatus.classList.add('error');
      el.modelStatusText.textContent = 'Model load failed';
      toast('Failed to load AI models. Check the /models folder.', 'error', 6000);
    }
  }

  function rebuildFaceMatcher() {
    if (!state.users.length) { state.faceMatcher = null; return; }
    const labeled = state.users.map((u) => {
      const descs = u.descriptors.map((d) => new Float32Array(d));
      return new faceapi.LabeledFaceDescriptors(u.id, descs);
    });
    state.faceMatcher = new faceapi.FaceMatcher(labeled, CONFIG.RECOGNITION_THRESHOLD);
  }

  // ============================================================
  //                       NAVIGATION
  // ============================================================
  function navigateTo(name) {
    el.views.forEach((v) => v.classList.toggle('active', v.id === `view-${name}`));
    document.querySelectorAll('.nav-link').forEach((a) => {
      a.classList.toggle('active', a.dataset.nav === name);
    });
    window.scrollTo({ top: 0, behavior: 'smooth' });

    // Auto-stop cameras when navigating away
    if (name !== 'train') stopTraining(true);
    if (name !== 'attendance') stopAttendance();

    // Refresh dynamic content
    if (name === 'home') refreshStats();
    if (name === 'attendance') refreshTodayLog();
    if (name === 'records') { refreshUsers(); refreshRecords(); }
  }

  el.navLinks.forEach((link) => {
    link.addEventListener('click', (e) => {
      e.preventDefault();
      navigateTo(link.dataset.nav);
    });
  });

  // ============================================================
  //                       CAMERA HELPERS
  // ============================================================
  async function startCamera(videoEl) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Camera API not supported in this browser.');
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: false,
    });
    videoEl.srcObject = stream;
    await new Promise((resolve) => {
      const done = () => resolve();
      if (videoEl.readyState >= 2) done();
      else videoEl.addEventListener('loadeddata', done, { once: true });
    });
    return stream;
  }

  function stopCamera(stream, videoEl) {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (videoEl) videoEl.srcObject = null;
  }

  function sizeCanvas(video, canvas) {
    const w = video.videoWidth || 640;
    const h = video.videoHeight || 480;
    canvas.width = w;
    canvas.height = h;
  }

  function drawDetectionBox(canvas, detection, opts = {}) {
    const { label = '', color = '#8b5cf6', confidence = null, isKnown = true } = opts;
    const ctx = canvas.getContext('2d');
    const box = detection.detection ? detection.detection.box : detection.box;

    // Convert to mirrored coordinates (video is mirrored via CSS)
    const mirroredX = canvas.width - box.x - box.width;
    const x = mirroredX;
    const y = box.y;
    const w = box.width;
    const h = box.height;

    ctx.save();
    ctx.lineWidth = 3;
    ctx.strokeStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 12;
    // Corner brackets, not full rectangle, for a modern look
    const c = Math.min(24, w * 0.2);
    const paths = [
      [x, y + c, x, y, x + c, y],
      [x + w - c, y, x + w, y, x + w, y + c],
      [x + w, y + h - c, x + w, y + h, x + w - c, y + h],
      [x + c, y + h, x, y + h, x, y + h - c],
    ];
    paths.forEach((p) => {
      ctx.beginPath();
      ctx.moveTo(p[0], p[1]);
      ctx.lineTo(p[2], p[3]);
      ctx.lineTo(p[4], p[5]);
      ctx.stroke();
    });

    // Label
    if (label) {
      ctx.shadowBlur = 0;
      ctx.font = '600 18px Inter, sans-serif';
      const txt = label + (confidence != null ? `  ${(confidence * 100).toFixed(0)}%` : '');
      const tw = ctx.measureText(txt).width + 22;
      const th = 30;
      const ly = Math.max(y - th - 8, 8);
      // pill background
      ctx.fillStyle = isKnown ? 'rgba(16,185,129,0.95)' : 'rgba(239,68,68,0.95)';
      roundRect(ctx, x, ly, tw, th, 8);
      ctx.fill();
      ctx.fillStyle = 'white';
      ctx.fillText(txt, x + 11, ly + 20);
    }
    ctx.restore();
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  function clearCanvas(canvas) {
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  // ============================================================
  //                        TRAINING FLOW
  // ============================================================
  async function detectSingleFaceMTCNN(video) {
    const options = new faceapi.MtcnnOptions(CONFIG.MTCNN_OPTS);
    return await faceapi
      .detectSingleFace(video, options)
      .withFaceLandmarks()
      .withFaceDescriptor();
  }

  async function detectAllFacesMTCNN(video) {
    const options = new faceapi.MtcnnOptions(CONFIG.MTCNN_OPTS);
    return await faceapi
      .detectAllFaces(video, options)
      .withFaceLandmarks()
      .withFaceDescriptors();
  }

  function setTrainStatus(text, kind = '') {
    el.trainStatusText.textContent = text;
    el.trainStatusBadge.className = 'camera-badge ' + kind;
  }

  function updateTrainProgress() {
    const pct = Math.min(100, Math.round((state.train.samples / CONFIG.TRAINING_SAMPLES) * 100));
    el.trainProgressBar.style.width = pct + '%';
    el.trainProgressText.textContent = `${state.train.samples} / ${CONFIG.TRAINING_SAMPLES}`;
  }

  async function startTraining() {
    if (!state.modelsReady) { toast('Models not ready yet.', 'error'); return; }
    const name = (el.trainName.value || '').trim();
    if (!name) {
      toast('Please enter your name first.', 'error');
      el.trainName.focus();
      return;
    }

    try {
      setTrainStatus('Starting camera…', '');
      state.train.stream = await startCamera(el.trainVideo);
      sizeCanvas(el.trainVideo, el.trainOverlay);
    } catch (err) {
      toast('Cannot access camera: ' + err.message, 'error', 5000);
      return;
    }

    state.train.running = true;
    state.train.samples = 0;
    state.train.descriptors = [];
    state.train.lastCaptureAt = 0;
    updateTrainProgress();

    setTrainStatus('Recording samples', 'recording');
    el.trainHint.innerHTML = 'Slowly turn your head <strong>left, right, up & down</strong>…';
    el.btnStartTraining.disabled = true;
    el.btnCancelTraining.disabled = false;
    el.trainName.disabled = true;

    trainLoop().catch((err) => {
      console.error(err);
      toast('Training error: ' + err.message, 'error');
      stopTraining(true);
    });
  }

  async function trainLoop() {
    while (state.train.running && state.train.samples < CONFIG.TRAINING_SAMPLES) {
      const now = performance.now();
      try {
        const result = await detectSingleFaceMTCNN(el.trainVideo);
        clearCanvas(el.trainOverlay);
        if (result && result.descriptor) {
          drawDetectionBox(el.trainOverlay, result, {
            label: `Capturing ${state.train.samples + 1}/${CONFIG.TRAINING_SAMPLES}`,
            color: '#10b981',
            isKnown: true,
          });
          if (now - state.train.lastCaptureAt >= CONFIG.CAPTURE_INTERVAL_MS) {
            state.train.descriptors.push(Array.from(result.descriptor));
            state.train.samples += 1;
            state.train.lastCaptureAt = now;
            updateTrainProgress();
          }
        } else {
          el.trainHint.textContent = 'No face detected — center yourself in the frame.';
        }
      } catch (err) {
        console.warn('Detection frame failed:', err);
      }
      await new Promise((r) => setTimeout(r, 80));
    }
    if (state.train.running && state.train.samples >= CONFIG.TRAINING_SAMPLES) {
      await finishTraining();
    }
  }

  async function finishTraining() {
    const name = (el.trainName.value || '').trim();
    const existingIdx = state.users.findIndex((u) => u.name.toLowerCase() === name.toLowerCase());
    if (existingIdx >= 0) {
      state.users[existingIdx].descriptors = state.train.descriptors;
      state.users[existingIdx].updatedAt = Date.now();
    } else {
      state.users.push({
        id: uid(),
        name,
        descriptors: state.train.descriptors,
        createdAt: Date.now(),
      });
    }
    storage.saveUsers();
    rebuildFaceMatcher();

    setTrainStatus('Training complete!', 'live');
    el.trainHint.innerHTML = `<strong>${name}</strong> is ready to be recognized. 🎉`;
    fireConfetti();
    toast(`Trained "${name}" successfully with ${state.train.samples} samples.`, 'success', 4500);

    stopTraining(false);
    el.trainName.value = '';
    setTimeout(() => refreshStats(), 100);
  }

  function stopTraining(silent = false) {
    state.train.running = false;
    stopCamera(state.train.stream, el.trainVideo);
    state.train.stream = null;
    clearCanvas(el.trainOverlay);
    el.btnStartTraining.disabled = false;
    el.btnCancelTraining.disabled = true;
    el.trainName.disabled = false;
    if (silent) {
      setTrainStatus('Idle', '');
      el.trainHint.innerHTML = 'Position your face inside the frame and click <strong>Start Training</strong>.';
      el.trainProgressBar.style.width = '0%';
      el.trainProgressText.textContent = `0 / ${CONFIG.TRAINING_SAMPLES}`;
    }
  }

  // ============================================================
  //                     LIVE ATTENDANCE FLOW
  // ============================================================
  function updateBanner({ label, name, status, kind, confidence, avatarText }) {
    el.attendBanner.classList.remove('recognized', 'unknown');
    if (kind === 'recognized') el.attendBanner.classList.add('recognized');
    if (kind === 'unknown') el.attendBanner.classList.add('unknown');
    el.bannerLabel.textContent = label;
    el.bannerName.textContent = name;
    el.bannerStatus.textContent = status;
    el.bannerAvatar.textContent = avatarText || '?';
    el.bannerConfidence.textContent = confidence != null ? `match: ${(confidence * 100).toFixed(0)}%` : 'confidence: —';
    el.bannerTime.textContent = formatTime(new Date());
  }

  async function startAttendance() {
    if (!state.modelsReady) { toast('Models not ready yet.', 'error'); return; }
    if (!state.users.length) {
      toast('No users trained yet — please train first.', 'error', 4500);
      return;
    }
    try {
      state.attend.stream = await startCamera(el.attendVideo);
      sizeCanvas(el.attendVideo, el.attendOverlay);
    } catch (err) {
      toast('Cannot access camera: ' + err.message, 'error');
      return;
    }
    state.attend.running = true;
    el.btnStartAttend.disabled = true;
    el.btnStopAttend.disabled = false;
    el.attendStatusText.textContent = 'Live';
    document.querySelector('#attendCameraFrame .camera-badge').classList.add('live');
    updateBanner({ label: 'Scanning…', name: 'Looking for a face', status: 'Scanning', kind: '', avatarText: '…' });

    attendLoop();
  }

  async function attendLoop() {
    if (!state.attend.running) return;
    let detections = [];
    try {
      detections = await detectAllFacesMTCNN(el.attendVideo);
    } catch (err) {
      console.warn('Attendance detection failed:', err);
    }

    clearCanvas(el.attendOverlay);

    if (!detections.length) {
      updateBanner({ label: 'Waiting…', name: 'No face detected', status: 'Waiting', kind: '', avatarText: '?' });
    } else {
      // Take the largest face
      const primary = detections.reduce((a, b) => {
        const ab = a.detection.box.area;
        const bb = b.detection.box.area;
        return bb > ab ? b : a;
      });
      const match = state.faceMatcher ? state.faceMatcher.findBestMatch(primary.descriptor) : null;
      const isKnown = match && match.label !== 'unknown';
      const user = isKnown ? state.users.find((u) => u.id === match.label) : null;
      const confidence = match ? Math.max(0, 1 - match.distance) : 0;

      if (isKnown && user) {
        drawDetectionBox(el.attendOverlay, primary, {
          label: user.name,
          color: '#10b981',
          confidence,
          isKnown: true,
        });
        updateBanner({
          label: 'Welcome',
          name: user.name,
          status: 'Recognized',
          kind: 'recognized',
          confidence,
          avatarText: initials(user.name),
        });
        maybeMarkAttendance(user);
      } else {
        drawDetectionBox(el.attendOverlay, primary, {
          label: 'Unknown',
          color: '#ef4444',
          isKnown: false,
        });
        updateBanner({
          label: 'Face detected',
          name: 'Unknown person',
          status: 'Not recognized',
          kind: 'unknown',
          confidence,
          avatarText: '?',
        });
      }
      // Draw other faces (secondary) with light box
      detections.filter((d) => d !== primary).forEach((d) => {
        drawDetectionBox(el.attendOverlay, d, { color: 'rgba(255,255,255,0.5)', isKnown: false });
      });
    }

    state.attend.loopId = setTimeout(attendLoop, CONFIG.DETECTION_INTERVAL_MS);
  }

  function maybeMarkAttendance(user) {
    const now = Date.now();
    // Prevent re-log within cooldown
    const cooldownMs = CONFIG.ATTENDANCE_COOLDOWN_MIN * 60 * 1000;
    const lastForUser = [...state.attendance]
      .reverse()
      .find((r) => r.userId === user.id);
    if (lastForUser && now - lastForUser.timestamp < cooldownMs) {
      // Announce name once per session even if not logging
      announceOnce(user);
      return;
    }

    state.attendance.push({
      id: uid(),
      userId: user.id,
      name: user.name,
      timestamp: now,
    });
    storage.saveAttendance();
    announceOnce(user, true);
    refreshTodayLog();
    toast(`Attendance marked for ${user.name}.`, 'success');
  }

  function announceOnce(user, forceGreet = false) {
    const now = Date.now();
    if (state.attend.lastAnnouncedUserId === user.id && now - state.attend.lastAnnounceAt < 30000) return;
    state.attend.lastAnnouncedUserId = user.id;
    state.attend.lastAnnounceAt = now;
    const greeting = forceGreet
      ? `Attendance marked. Welcome ${user.name}.`
      : `Hello ${user.name}.`;
    speak(greeting);
  }

  function stopAttendance() {
    state.attend.running = false;
    if (state.attend.loopId) { clearTimeout(state.attend.loopId); state.attend.loopId = null; }
    stopCamera(state.attend.stream, el.attendVideo);
    state.attend.stream = null;
    clearCanvas(el.attendOverlay);
    el.btnStartAttend.disabled = false;
    el.btnStopAttend.disabled = true;
    el.attendStatusText.textContent = 'Standby';
    const badge = document.querySelector('#attendCameraFrame .camera-badge');
    if (badge) badge.classList.remove('live');
    updateBanner({ label: 'Standby', name: 'Camera off', status: 'Standby', kind: '', avatarText: '⏸' });
    if (window.speechSynthesis) window.speechSynthesis.cancel();
  }

  // ============================================================
  //                          RECORDS
  // ============================================================
  function refreshStats() {
    el.statUsers.textContent = state.users.length;
    const today = new Date();
    const todayCount = state.attendance.filter((r) => isSameLocalDay(new Date(r.timestamp), today)).length;
    el.statToday.textContent = todayCount;
    el.statTotal.textContent = state.attendance.length;
  }

  function refreshTodayLog() {
    const today = new Date();
    const items = state.attendance
      .filter((r) => isSameLocalDay(new Date(r.timestamp), today))
      .sort((a, b) => b.timestamp - a.timestamp);
    el.todayCount.textContent = items.length;
    if (!items.length) {
      el.todayLog.innerHTML = '<li class="log-empty">No entries yet today.</li>';
      return;
    }
    el.todayLog.innerHTML = items.map((r) => {
      const d = new Date(r.timestamp);
      return `
        <li>
          <div class="log-avatar">${initials(r.name)}</div>
          <div class="log-body">
            <div class="log-name">${escapeHtml(r.name)}</div>
            <div class="log-time">${formatTime(d)}</div>
          </div>
        </li>
      `;
    }).join('');
  }

  function refreshUsers() {
    el.usersCount.textContent = state.users.length;
    if (!state.users.length) {
      el.usersList.innerHTML = '<li class="log-empty">No users registered yet.</li>';
      return;
    }
    el.usersList.innerHTML = state.users.map((u) => `
      <li data-user-id="${u.id}">
        <div class="log-avatar">${initials(u.name)}</div>
        <div class="log-body">
          <div class="log-name">${escapeHtml(u.name)}</div>
          <div class="log-time">${u.descriptors.length} samples · ${formatDate(new Date(u.createdAt))}</div>
        </div>
        <button class="icon-btn" data-action="delete-user" data-id="${u.id}" title="Delete user">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3,6 5,6 21,6"/><path d="M19 6l-2 14a2 2 0 01-2 2H9a2 2 0 01-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4a2 2 0 012-2h2a2 2 0 012 2v2"/></svg>
        </button>
      </li>
    `).join('');
    el.usersList.querySelectorAll('[data-action="delete-user"]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.id;
        const user = state.users.find((u) => u.id === id);
        if (!user) return;
        if (!confirm(`Delete "${user.name}" and all their attendance records?`)) return;
        state.users = state.users.filter((u) => u.id !== id);
        state.attendance = state.attendance.filter((r) => r.userId !== id);
        storage.saveUsers();
        storage.saveAttendance();
        rebuildFaceMatcher();
        refreshUsers();
        refreshRecords();
        refreshStats();
        toast(`Deleted "${user.name}".`, 'success');
      });
    });
  }

  function refreshRecords() {
    const q = (el.searchName.value || '').toLowerCase().trim();
    const from = el.filterFrom.value ? new Date(el.filterFrom.value + 'T00:00:00') : null;
    const to = el.filterTo.value ? new Date(el.filterTo.value + 'T23:59:59') : null;

    const items = state.attendance
      .filter((r) => (!q || r.name.toLowerCase().includes(q)))
      .filter((r) => (!from || r.timestamp >= from.getTime()))
      .filter((r) => (!to || r.timestamp <= to.getTime()))
      .sort((a, b) => b.timestamp - a.timestamp);

    if (!items.length) {
      el.recordsBody.innerHTML = '<tr><td colspan="5" class="empty-row">No attendance records match your filter.</td></tr>';
      return;
    }
    el.recordsBody.innerHTML = items.map((r, i) => {
      const d = new Date(r.timestamp);
      return `
        <tr>
          <td>${i + 1}</td>
          <td class="name-cell">${escapeHtml(r.name)}</td>
          <td>${formatDate(d)}</td>
          <td>${formatTime(d)}</td>
          <td style="text-align:right;">
            <button class="icon-btn" data-action="delete-record" data-id="${r.id}" title="Delete">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
            </button>
          </td>
        </tr>
      `;
    }).join('');

    el.recordsBody.querySelectorAll('[data-action="delete-record"]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.id;
        state.attendance = state.attendance.filter((r) => r.id !== id);
        storage.saveAttendance();
        refreshRecords();
        refreshStats();
        refreshTodayLog();
      });
    });
  }

  function exportCsv() {
    if (!state.attendance.length) { toast('No records to export.', 'error'); return; }
    const rows = [['#', 'Name', 'Date', 'Time', 'Timestamp']];
    state.attendance
      .slice()
      .sort((a, b) => a.timestamp - b.timestamp)
      .forEach((r, i) => {
        const d = new Date(r.timestamp);
        rows.push([
          String(i + 1),
          r.name,
          formatDate(d),
          formatTime(d),
          d.toISOString(),
        ]);
      });
    const csv = rows.map((row) => row.map(csvCell).join(',')).join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `attendance_${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 500);
    toast('Attendance CSV downloaded.', 'success');
  }

  const csvCell = (s) => {
    const str = String(s);
    if (/[",\n]/.test(str)) return '"' + str.replace(/"/g, '""') + '"';
    return str;
  };
  const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));

  // ============================================================
  //                         CONFETTI
  // ============================================================
  function fireConfetti() {
    const c = el.confetti;
    c.width = window.innerWidth;
    c.height = window.innerHeight;
    c.classList.add('active');
    const ctx = c.getContext('2d');
    const colors = ['#6366f1', '#8b5cf6', '#ec4899', '#10b981', '#f59e0b', '#06b6d4'];
    const pieces = Array.from({ length: 140 }, () => ({
      x: c.width / 2,
      y: c.height / 2,
      vx: (Math.random() - 0.5) * 14,
      vy: (Math.random() - 1.2) * 14,
      g: 0.35 + Math.random() * 0.15,
      s: 6 + Math.random() * 6,
      r: Math.random() * Math.PI,
      vr: (Math.random() - 0.5) * 0.3,
      color: colors[Math.floor(Math.random() * colors.length)],
    }));
    const start = performance.now();
    function loop(t) {
      const elapsed = t - start;
      ctx.clearRect(0, 0, c.width, c.height);
      pieces.forEach((p) => {
        p.vy += p.g;
        p.x += p.vx;
        p.y += p.vy;
        p.r += p.vr;
        ctx.save();
        ctx.translate(p.x, p.y);
        ctx.rotate(p.r);
        ctx.fillStyle = p.color;
        ctx.fillRect(-p.s / 2, -p.s / 2, p.s, p.s * 0.6);
        ctx.restore();
      });
      if (elapsed < 2400) requestAnimationFrame(loop);
      else { ctx.clearRect(0, 0, c.width, c.height); c.classList.remove('active'); }
    }
    requestAnimationFrame(loop);
  }

  // ============================================================
  //                        EVENT WIRING
  // ============================================================
  function bindEvents() {
    el.btnStartTraining.addEventListener('click', startTraining);
    el.btnCancelTraining.addEventListener('click', () => stopTraining(true));

    el.btnStartAttend.addEventListener('click', startAttendance);
    el.btnStopAttend.addEventListener('click', stopAttendance);

    el.voiceToggle.checked = state.settings.voiceEnabled;
    el.voiceToggle.addEventListener('change', () => {
      state.settings.voiceEnabled = el.voiceToggle.checked;
      storage.saveSettings();
    });

    el.btnExportCsv.addEventListener('click', exportCsv);
    el.btnClearRecords.addEventListener('click', () => {
      if (!state.attendance.length) { toast('No records to clear.', 'info'); return; }
      if (!confirm('Delete ALL attendance records? This cannot be undone.')) return;
      state.attendance = [];
      storage.saveAttendance();
      refreshRecords();
      refreshTodayLog();
      refreshStats();
      toast('All attendance records cleared.', 'success');
    });

    [el.searchName, el.filterFrom, el.filterTo].forEach((inp) => {
      inp.addEventListener('input', refreshRecords);
    });

    window.addEventListener('beforeunload', () => {
      stopTraining(true);
      stopAttendance();
    });

    // Keep overlay canvas sized when video metadata arrives
    el.trainVideo.addEventListener('loadedmetadata', () => sizeCanvas(el.trainVideo, el.trainOverlay));
    el.attendVideo.addEventListener('loadedmetadata', () => sizeCanvas(el.attendVideo, el.attendOverlay));
  }

  // ============================================================
  //                            INIT
  // ============================================================
  async function init() {
    storage.load();
    bindEvents();
    refreshStats();
    refreshTodayLog();
    refreshUsers();
    refreshRecords();
    await loadModels();
  }

  document.addEventListener('DOMContentLoaded', init);
})();
