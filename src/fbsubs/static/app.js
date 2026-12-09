"use strict";

const state = {
  preview: null,
  selectedSessionId: null,
  activeSessionId: null,
  lastSubtitleId: 0,
  uploadId: null,
  uploadedFile: null,
  player: null,
  websocket: null,
  reconnectDelay: 500,
  reconnectTimer: null,
  shouldReconnect: true,
  autoScroll: true,
  originalByStart: [],
  cueId: null,
  currentCueStart: null,
  elapsedSeconds: 0,
  pendingPlayback: false,
  sessionStatus: "idle",
  deviceAvailable: false,
  mediaObjectUrl: null,
  isAsking: false,
  isSavingMatch: false,
  lastWarningMessage: "",
  cudaAvailable: null,
  pipWindow: null,
  transcriptQuery: "",
};

const byId = (id) => document.getElementById(id);
const serverError = byId("server-error");

// Speed / quality presets. "gpu" matches the tested default profile in the
// HTML, so a machine with CUDA keeps exactly the original behaviour.
const PROFILES = {
  gpu: {
    model: "large-v3", asr: "cuda", mt: "cuda", compute: "float16",
    hint: "Most accurate. Needs an NVIDIA GPU with CUDA.",
  },
  "cpu-balanced": {
    model: "small", asr: "cpu", mt: "cpu", compute: "int8",
    hint: "Good accuracy on a fast multi-core CPU. If the subtitle delay keeps growing, switch to Fastest.",
  },
  "cpu-fast": {
    model: "base", asr: "cpu", mt: "cpu", compute: "int8",
    hint: "Keeps up with live audio on most laptops; names and rare words are less accurate.",
  },
};

const prefs = {
  get(name, fallback = null) {
    try {
      const value = window.localStorage.getItem(`fbsubs.${name}`);
      return value === null ? fallback : value;
    } catch (_error) {
      return fallback;
    }
  },
  set(name, value) {
    try {
      window.localStorage.setItem(`fbsubs.${name}`, value);
    } catch (_error) {
      // Private browsing or storage disabled: preferences are just not kept.
    }
  },
};

function applyProfile(name, { remember = true } = {}) {
  const select = byId("quality-profile");
  const profile = PROFILES[name];
  select.value = profile ? name : "custom";
  if (profile) {
    byId("model-size").value = profile.model;
    byId("asr-device").value = profile.asr;
    byId("mt-device").value = profile.mt;
    byId("compute-type").value = profile.compute;
  }
  updateProfileHint();
  if (remember) prefs.set("profile", select.value);
}

function matchingProfile() {
  const current = {
    model: byId("model-size").value,
    asr: byId("asr-device").value,
    mt: byId("mt-device").value,
    compute: byId("compute-type").value,
  };
  return Object.keys(PROFILES).find((name) => {
    const profile = PROFILES[name];
    return profile.model === current.model && profile.asr === current.asr
      && profile.mt === current.mt && profile.compute === current.compute;
  }) || "custom";
}

function updateProfileHint() {
  const name = byId("quality-profile").value;
  const hint = byId("profile-hint");
  let text = PROFILES[name] ? PROFILES[name].hint : "Using the values in Advanced options.";
  if (state.cudaAvailable === false && (name === "gpu" || byId("asr-device").value === "cuda")) {
    text = "No CUDA GPU was detected on this computer, so this setting will fail or fall back to CPU. Choose Balanced or Fastest.";
    hint.classList.add("is-warning");
  } else {
    hint.classList.remove("is-warning");
  }
  hint.textContent = text;
}

function showError(message) {
  serverError.textContent = message;
  serverError.hidden = !message;
}

function setSessionState(value) {
  const label = byId("session-state");
  label.textContent = value ? value[0].toUpperCase() + value.slice(1) : "Idle";
  label.dataset.state = value || "idle";
}

function sessionStatusMessage(status) {
  if (status === "loading") {
    return "Preparing the model and audio input. Large models may take several minutes on CPU.";
  }
  if (status === "stopping") {
    return "Stop requested. The current model load or transcription must finish first; Start will unlock afterward.";
  }
  if (status === "running") return "Session running.";
  if (status === "stopped") return "Session stopped. Transcript is saved.";
  if (status === "finished") return "Session finished. Transcript is saved.";
  if (status === "error") return "Session failed. Check the message above for details.";
  return "";
}

function formatTime(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds) || 0));
  return `${String(Math.floor(total / 60)).padStart(2, "0")}:${String(total % 60).padStart(2, "0")}`;
}

function apiError(response, payload) {
  const message = payload && (payload.detail || payload.message);
  return new Error(message || `Request failed (${response.status})`);
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  let payload = null;
  try {
    payload = await response.json();
  } catch (_error) {
    payload = null;
  }
  if (!response.ok) {
    throw apiError(response, payload);
  }
  return payload;
}

function activateTab(name) {
  document.querySelectorAll(".tab").forEach((tab) => {
    const active = tab.dataset.tab === name;
    tab.classList.toggle("is-active", active);
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.hidden = panel.id !== `panel-${name}`;
  });
}

async function loadTeamOptions() {
  try {
    const data = await requestJson("/api/teams");
    const list = byId("builtin-teams");
    list.replaceChildren();
    data.teams.forEach((name) => {
      const option = document.createElement("option");
      option.value = name;
      list.append(option);
    });
  } catch (error) {
    showError(`Could not load built-in teams: ${error.message}`);
  }
}

const LOOPBACK_RE = /stereo mix|loopback|what u hear|wave out|cable output|voicemeeter|monitor of/i;

async function loadDevices() {
  const select = byId("device-select");
  const previous = select.value || prefs.get("device", "");
  state.deviceAvailable = false;
  select.replaceChildren(new Option("Checking input devices...", ""));
  updateStartAvailability();
  try {
    const data = await requestJson("/api/devices");
    select.replaceChildren();
    if (!data.devices.length) {
      select.add(new Option("No input devices found", ""));
      byId("source-feedback").textContent =
        "No microphone or loopback input was found. Connect or enable one, then retry.";
      updateStartAvailability();
      return;
    }
    // Loopback inputs first: they are what you need for video playing on this PC.
    const devices = [...data.devices].sort(
      (left, right) => Number(LOOPBACK_RE.test(right.name)) - Number(LOOPBACK_RE.test(left.name)),
    );
    devices.forEach((device) => {
      const loopback = LOOPBACK_RE.test(device.name);
      const label = `${loopback ? "🔊 " : ""}${device.name} (device ${device.index}, ${Math.round(device.default_rate)} Hz)`
        + (loopback ? " — PC audio" : "");
      select.add(new Option(label, device.index));
    });
    const options = [...select.options];
    if (previous && options.some((option) => option.value === String(previous))) {
      select.value = String(previous);
    }
    state.deviceAvailable = true;
    const chosen = select.options[select.selectedIndex];
    byId("source-feedback").textContent = chosen && LOOPBACK_RE.test(chosen.text)
      ? "PC audio selected: it hears whatever plays on this computer."
      : "For video playing on this PC, pick Stereo Mix / loopback.";
    updateStartAvailability();
  } catch (error) {
    select.replaceChildren(new Option("Devices unavailable", ""));
    byId("source-feedback").textContent = `Could not list input devices: ${error.message}`;
    updateStartAvailability();
  }
}

async function loadConfig() {
  try {
    const config = await requestJson("/api/config");
    byId("simple-mode-note").hidden = Boolean(config.llm_available);
    const groqConfigured = config.llm_available && config.llm_provider === "groq";
    byId("groq-llm-note").hidden = !groqConfigured;
    byId("answer-heading").textContent = groqConfigured
      ? "Groq answer (English)"
      : config.llm_available
        ? "LLM answer (English)"
        : "Transcript answer (English)";
    byId("answer-caption").textContent = groqConfigured
      ? "RAG retrieves relevant transcript and match-fact context; Groq generates the English answer."
      : config.llm_available
        ? "RAG retrieves relevant transcript and match-fact context for the configured LLM."
        : "A local extractive answer uses any relevant transcript lines and match facts.";
    byId("demo-mode-note").hidden = !config.demo;

    const pill = byId("hw-pill");
    if (typeof config.cuda_available === "boolean") {
      state.cudaAvailable = config.cuda_available;
      pill.textContent = config.cuda_available ? "GPU (CUDA) available" : "CPU only";
      pill.className = `pill ${config.cuda_available ? "pill-gpu" : "pill-cpu"}`;
    } else {
      pill.textContent = "Hardware unknown";
    }
    const saved = prefs.get("profile");
    if (saved && (saved in PROFILES || saved === "custom")) {
      if (saved !== "custom") applyProfile(saved, { remember: false });
      else byId("quality-profile").value = "custom";
    } else if (state.cudaAvailable === false) {
      // No GPU: the GPU defaults would fail, so start with a CPU preset.
      applyProfile("cpu-fast", { remember: false });
    } else {
      byId("quality-profile").value = matchingProfile();
    }
    updateProfileHint();
  } catch (error) {
    showError(`Could not load server settings: ${error.message}`);
  }
}

function currentSourceType() {
  return document.querySelector('input[name="source-type"]:checked').value;
}

function updateStage() {
  const stage = byId("stage");
  const live = currentSourceType() === "live";
  const hasMedia = !live && Boolean(state.player);
  stage.classList.toggle("has-media", hasMedia);
  stage.classList.toggle("has-video", hasMedia && state.player.tagName === "VIDEO");
  stage.classList.toggle(
    "is-active",
    ["loading", "running", "stopping"].includes(state.sessionStatus),
  );
  byId("stage-empty-hint").textContent = live
    ? "Press Start, then play the video. Captions appear here and in Pop-out captions."
    : "Choose a source below, then press Start.";
}

function refreshSourceFields() {
  const live = currentSourceType() === "live";
  prefs.set("source", live ? "live" : "file");
  byId("file-source-fields").hidden = live;
  byId("live-source-fields").hidden = !live;
  byId("media-player").hidden = live;
  if (live && state.player) state.player.pause();
  byId("source-feedback").textContent = live
    ? "Checking for microphone and loopback inputs..."
    : "";
  updateStage();
  updateStartAvailability();
  if (live) {
    return loadDevices();
  }
  return Promise.resolve();
}

function updateStartAvailability() {
  const hasMatch = Boolean(state.preview && state.preview.matchId);
  const sourceType = currentSourceType();
  const hasSource = sourceType === "live"
    ? state.deviceAvailable
    : Boolean(byId("media-file").files[0]);
  const sessionActive = ["loading", "running", "stopping"].includes(state.sessionStatus);
  byId("start-session").disabled = sessionActive;
  byId("stop-session").disabled = !sessionActive || state.sessionStatus === "stopping";
  byId("save-match").disabled =
    state.isSavingMatch || Boolean(state.preview && state.preview.matchId);

  const guidance = byId("start-guidance");
  if (sessionActive) {
    guidance.textContent = "";
  } else if (!hasSource && sourceType === "file") {
    guidance.textContent = "Choose an audio or video file below.";
  } else if (!hasSource) {
    guidance.textContent = "Select an input device below.";
  } else if (!hasMatch) {
    guidance.textContent = sourceType === "live"
      ? "Ready. Press Start, then play your video."
      : "Ready. Press Start.";
  } else {
    guidance.textContent = sourceType === "live"
      ? "Ready. Press Start, then play your video."
      : "Ready. Press Start.";
  }
  updateStage();
  updateAskAvailability();
}

function updateAskAvailability() {
  const hasQuestion = Boolean(byId("question-input").value.trim());
  byId("ask-button").disabled = state.isAsking;
  const feedback = byId("ask-feedback");
  if (!state.selectedSessionId) {
    feedback.textContent = "Start a session or select one from History to ask questions.";
  } else if (state.isAsking) {
    feedback.textContent = "Checking the saved transcript and match facts...";
  } else if (!hasQuestion) {
    feedback.textContent = "Type a question or choose an example above.";
  } else {
    feedback.textContent = "Ready to search this session's transcript and match facts.";
  }
}

function updateLineupSummary() {
  const summary = byId("setup-summary");
  const setup = state.preview && state.preview.setup;
  if (setup && state.preview.matchId) {
    const players = Array.isArray(setup.players) ? setup.players.length : 0;
    summary.textContent =
      `${setup.home_team || "Home"} vs ${setup.away_team || "Away"} · ${players} players · saved`;
  } else if (setup) {
    summary.textContent = "Previewed, not saved yet. It is saved automatically when you start.";
  } else {
    summary.textContent =
      "Add the teams and players so names like “Vinícius” and “Modrić” are spelled correctly.";
  }
}

function lineupHasInput() {
  const tab = document.querySelector(".tab.is-active").dataset.tab;
  if (tab === "upload") return Boolean(byId("lineup-file").files[0]);
  const text = tab === "paste" ? byId("pasted-lineup").value : byId("typed-lineup").value;
  return Boolean(text.trim());
}

// Starting never requires the lineup step: use the saved match, save what was
// typed, or fall back to a player-free "quick match" from the team names.
async function ensureMatchForStart() {
  if (state.preview && state.preview.matchId) return state.preview.matchId;
  if (state.preview || lineupHasInput()) {
    if (!state.preview) await previewMatch();
    if (state.preview && !state.preview.matchId) await saveMatch();
    if (state.preview && state.preview.matchId) return state.preview.matchId;
    throw new Error("The lineup in step 03 could not be saved. Fix it or clear it, then start again.");
  }
  const home = byId("home-team").value.trim() || "Home";
  const away = byId("away-team").value.trim() || "Away";
  const data = await requestJson("/api/match", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ setup: { home_team: home, away_team: away, players: [] } }),
  });
  return data.match_id;
}

function invalidateMatchPreview() {
  state.preview = null;
  byId("match-preview").hidden = true;
  byId("match-feedback").textContent =
    "Lineup changed. Preview to check it, or just start: it is saved for you.";
  updateLineupSummary();
  updateStartAvailability();
}

function activeLineupPayload() {
  const home = byId("home-team").value.trim();
  const away = byId("away-team").value.trim();
  const tab = document.querySelector(".tab.is-active").dataset.tab;
  if (tab === "upload") {
    const file = byId("lineup-file").files[0];
    if (!file) {
      throw new Error("Choose a CSV, TXT, or JSON lineup file first.");
    }
    const form = new FormData();
    form.append("file", file);
    if (home) form.append("home", home);
    if (away) form.append("away", away);
    return { body: form };
  }

  let text = tab === "paste" ? byId("pasted-lineup").value : byId("typed-lineup").value;
  if (!text.trim() && (home || away)) {
    text = `Home: ${home}\nAway: ${away}`;
  }
  if (!text.trim()) {
    throw new Error("Enter or paste a lineup before previewing.");
  }
  return {
    body: JSON.stringify({ text, home, away }),
    headers: { "Content-Type": "application/json" },
  };
}

function renderPreview(data) {
  const box = byId("match-preview");
  box.replaceChildren();
  const setup = data.setup;
  const title = document.createElement("p");
  title.innerHTML = `<strong>${escapeHtml(setup.home_team || "Home")} vs ${escapeHtml(setup.away_team || "Away")}</strong>`;
  const count = document.createElement("p");
  count.textContent = `${setup.players.length} players, ${data.warnings.length} warnings`;
  box.append(title, count);
  if (setup.players.length) {
    const list = document.createElement("ul");
    setup.players.forEach((player) => {
      const item = document.createElement("li");
      const number = player.number == null ? "" : `${player.number} `;
      item.textContent = `${number}${player.name} (${player.team})`;
      list.append(item);
    });
    box.append(list);
  }
  if (data.warnings.length) {
    const warnings = document.createElement("ul");
    data.warnings.forEach((warning) => {
      const item = document.createElement("li");
      item.textContent = warning;
      warnings.append(item);
    });
    box.append(warnings);
  }
  box.hidden = false;
}

function setupToLineupText(setup) {
  const players = Array.isArray(setup.players) ? setup.players : [];
  const lines = [];
  [["Home", setup.home_team], ["Away", setup.away_team]].forEach(([label, team]) => {
    lines.push(`${label}: ${team || ""}`);
    players.filter((player) => player.team === team).forEach((player) => {
      const number = player.number == null ? "" : `${player.number} `;
      const position = player.position ? ` (${player.position})` : "";
      const aliases = Array.isArray(player.aliases) && player.aliases.length
        ? ` | ${player.aliases.join(", ")}`
        : "";
      lines.push(`${number}${player.name}${position}${aliases}`);
    });
  });
  return lines.join("\n");
}

async function restoreSavedMatch(matchId, force = false) {
  const hasLineupInput = Boolean(
    byId("home-team").value.trim()
    || byId("away-team").value.trim()
    || byId("typed-lineup").value.trim()
    || byId("pasted-lineup").value.trim()
    || byId("lineup-file").files.length
  );
  if (!matchId || (!force && (state.preview || hasLineupInput))) return;
  try {
    const match = await requestJson(`/api/match/${encodeURIComponent(matchId)}`);
    state.preview = { setup: match.setup, matchId: match.id };
    byId("home-team").value = match.setup.home_team || "";
    byId("away-team").value = match.setup.away_team || "";
    byId("typed-lineup").value = setupToLineupText(match.setup);
    renderPreview({ setup: match.setup, warnings: [] });
    byId("match-feedback").textContent =
      `${match.name || "Saved match"} restored from history. Review it or edit the lineup.`;
    updateLineupSummary();
    updateStartAvailability();
  } catch (error) {
    showError(`Could not restore the saved match: ${error.message}`);
  }
}

async function restoreSessionPreferences(session) {
  const language = byId("language-select");
  if ([...language.options].some((option) => option.value === session.lang)) {
    language.value = session.lang;
  }
  if (session.source_type !== "live") return;

  const liveSource = document.querySelector('input[name="source-type"][value="live"]');
  liveSource.checked = true;
  await refreshSourceFields();
  const device = byId("device-select");
  const deviceIndex = String(session.source_name);
  if ([...device.options].some((option) => option.value === deviceIndex)) {
    device.value = deviceIndex;
  }
  updateStartAvailability();
}

function escapeHtml(value) {
  const span = document.createElement("span");
  span.textContent = value;
  return span.innerHTML;
}

async function previewMatch() {
  showError("");
  byId("match-feedback").textContent = "Checking the lineup...";
  byId("preview-match").disabled = true;
  byId("save-match").disabled = true;
  try {
    const payload = activeLineupPayload();
    const data = await requestJson("/api/match/parse", {
      method: "POST",
      headers: payload.headers,
      body: payload.body,
    });
    state.preview = { setup: data.setup, matchId: null };
    renderPreview(data);
    byId("save-match").disabled = false;
    byId("match-feedback").textContent =
      "Looks good? Save lineup, or just start.";
    updateLineupSummary();
  } catch (error) {
    state.preview = null;
    byId("match-feedback").textContent = `Preview failed: ${error.message}`;
    updateStartAvailability();
    showError(error.message);
  } finally {
    byId("preview-match").disabled = false;
  }
}

async function saveMatch() {
  if (!state.preview) {
    byId("match-feedback").textContent = "Preview a valid lineup before saving.";
    return;
  }
  if (state.preview.matchId) {
    byId("match-feedback").textContent = "This match is already saved. Edit the lineup and preview it to create another match.";
    return;
  }
  if (state.isSavingMatch) return;
  state.isSavingMatch = true;
  updateStartAvailability();
  byId("match-feedback").textContent = "Saving match...";
  try {
    const data = await requestJson("/api/match", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ setup: state.preview.setup }),
    });
    state.preview.matchId = data.match_id;
    byId("match-preview").insertAdjacentText("beforeend", ` Saved (${data.match_id.slice(0, 8)}).`);
    byId("match-feedback").textContent =
      `${data.setup.home_team || "Home"} vs ${data.setup.away_team || "Away"} saved.`;
    updateLineupSummary();
    updateStartAvailability();
  } catch (error) {
    byId("match-feedback").textContent = `Save failed: ${error.message}`;
    showError(error.message);
  } finally {
    state.isSavingMatch = false;
    updateStartAvailability();
  }
}

function clearTranscript() {
  byId("transcript-list").replaceChildren();
  byId("transcript-list").innerHTML = '<p class="transcript-empty">No transcript lines yet.</p>';
  state.lastSubtitleId = 0;
  state.originalByStart = [];
  updateExportLinks();
}

function appendTranscriptRow(row) {
  const list = byId("transcript-list");
  if (list.querySelector(".transcript-empty")) {
    list.replaceChildren();
  }
  if (list.querySelector(`[data-subtitle-id="${CSS.escape(String(row.id || row.subtitle_id))}"]`)) {
    return;
  }
  const wasNearBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 48;
  const line = document.createElement("div");
  line.className = "transcript-line";
  line.dataset.subtitleId = row.id || row.subtitle_id;
  line.dataset.start = String(Number(row.start_s) || 0);
  line.tabIndex = 0;
  line.title = "Jump the recording to this moment";
  const time = document.createElement("span");
  time.className = "transcript-time";
  time.textContent = formatTime(row.start_s);
  const copy = document.createElement("span");
  copy.className = "transcript-copy";
  copy.textContent = row.english_text || row.english || "";
  line.dataset.search = `${copy.textContent} ${row.original_text || row.original || ""}`.toLowerCase();
  line.append(time, copy);
  applyTranscriptFilter(line);
  list.append(line);
  if (state.autoScroll && wasNearBottom) {
    list.scrollTop = list.scrollHeight;
  } else if (!wasNearBottom) {
    byId("jump-latest").hidden = false;
  }
  if (row.id) {
    state.lastSubtitleId = Math.max(state.lastSubtitleId, Number(row.id));
  }
  if (row.original_text || row.original) {
    state.originalByStart.push({
      start: Number(row.start_s),
      text: row.original_text || row.original,
    });
    if (state.originalByStart.length > 100) state.originalByStart.shift();
    if (state.currentCueStart !== null) {
      const currentOriginal = state.originalByStart
        .filter((entry) => entry.start <= state.currentCueStart + 0.5)
        .sort((left, right) => right.start - left.start)[0];
      if (currentOriginal) byId("original-text").textContent = currentOriginal.text;
    }
  }
  updateExportLinks();
}

function applyTranscriptFilter(line) {
  const query = state.transcriptQuery;
  const copy = line.querySelector(".transcript-copy");
  const text = copy.textContent;
  const matches = !query || line.dataset.search.includes(query);
  line.classList.toggle("is-hidden-by-search", !matches);
  copy.replaceChildren(document.createTextNode(text));
  if (query && matches) {
    const index = text.toLowerCase().indexOf(query);
    if (index >= 0) {
      const mark = document.createElement("mark");
      mark.textContent = text.slice(index, index + query.length);
      copy.replaceChildren(
        document.createTextNode(text.slice(0, index)),
        mark,
        document.createTextNode(text.slice(index + query.length)),
      );
    }
  }
}

function filterTranscript(query) {
  state.transcriptQuery = query.trim().toLowerCase();
  byId("transcript-list").querySelectorAll(".transcript-line").forEach(applyTranscriptFilter);
}

function seekToLine(line) {
  if (!line || !state.player || currentSourceType() !== "file") return;
  const start = Number(line.dataset.start);
  if (!Number.isFinite(start)) return;
  // During a session the server's timeline drives the captions; seeking the
  // player would put them out of sync.
  if (["loading", "running", "stopping"].includes(state.sessionStatus)) {
    byId("watch-message").textContent =
      "Jumping to a line is available after the session ends, so captions stay in sync.";
    return;
  }
  state.player.currentTime = start;
  byId("watch-message").textContent = `Jumped to ${formatTime(start)}.`;
}

async function loadTranscript(sessionId, replace = true) {
  if (!sessionId) return null;
  try {
    if (replace) clearTranscript();
    const data = await requestJson(
      `/api/transcript?session_id=${encodeURIComponent(sessionId)}&since_id=${state.lastSubtitleId}`,
    );
    data.subtitles.forEach(appendTranscriptRow);
    state.selectedSessionId = sessionId;
    updateExportLinks();
    updateStartAvailability();
    return data.subtitles;
  } catch (error) {
    showError(`Could not load transcript: ${error.message}`);
    return null;
  }
}

function showHistoryTranscript(session, subtitles) {
  const modal = byId("history-modal");
  const list = byId("history-transcript-list");
  modal.dataset.sessionId = session.id;
  byId("history-modal-title").textContent = session.match_name || "Untitled match";
  byId("history-modal-meta").textContent =
    `${session.lang.toUpperCase()} | ${session.status} | ${new Date(session.started_at).toLocaleString()}`;
  list.replaceChildren();

  if (subtitles === null) {
    const error = document.createElement("p");
    error.className = "history-transcript-empty";
    error.textContent = "Could not load this transcript. Check the error message on the page.";
    list.append(error);
  } else if (!subtitles.length) {
    const empty = document.createElement("p");
    empty.className = "history-transcript-empty";
    empty.textContent = "No transcript lines were saved for this session.";
    list.append(empty);
  } else {
    subtitles.forEach((subtitle) => {
      const entry = document.createElement("article");
      entry.className = "history-transcript-entry";
      const time = document.createElement("time");
      time.className = "history-transcript-time";
      time.textContent = `${formatTime(subtitle.start_s)} – ${formatTime(subtitle.end_s)}`;
      const copy = document.createElement("div");
      copy.className = "history-transcript-copy";

      const appendText = (label, text) => {
        if (!text) return;
        const line = document.createElement("p");
        line.className = "history-transcript-text";
        const heading = document.createElement("strong");
        heading.textContent = `${label}: `;
        line.append(heading, document.createTextNode(text));
        copy.append(line);
      };

      appendText("English", subtitle.english_text);
      appendText("Original", subtitle.original_text);
      if (subtitle.corrected_text && subtitle.corrected_text !== subtitle.original_text) {
        appendText("Corrected", subtitle.corrected_text);
      }
      entry.append(time, copy);
      list.append(entry);
    });
  }

  if (!modal.open) modal.showModal();
}

function updateExportLinks() {
  const sessionId = state.selectedSessionId;
  ["srt", "txt", "json"].forEach((format) => {
    const link = byId(`export-${format}`);
    const enabled = Boolean(sessionId);
    link.classList.toggle("is-disabled", !enabled);
    link.setAttribute("aria-disabled", "false");
    link.href = enabled
      ? `/api/export?session_id=${encodeURIComponent(sessionId)}&format=${format}`
      : "#";
    if (enabled) link.download = `transcript.${format}`;
    else link.removeAttribute("download");
  });
}

function renderHistory(sessions) {
  const list = byId("history-list");
  list.replaceChildren();
  if (!sessions.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "No saved sessions yet.";
    list.append(empty);
    return;
  }
  sessions.forEach((session) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "history-item";
    button.classList.toggle("is-selected", session.id === state.selectedSessionId);
    const title = document.createElement("strong");
    title.textContent = session.match_name || "Untitled match";
    const details = document.createElement("span");
    const started = new Date(session.started_at).toLocaleString();
    details.textContent = `${session.lang.toUpperCase()} | ${session.subtitle_count} lines | ${session.status} | ${started}`;
    button.append(title, details);
    button.addEventListener("click", async () => {
      document.querySelectorAll(".history-item").forEach((item) => item.classList.remove("is-selected"));
      button.classList.add("is-selected");
      byId("transcript-caption").textContent = `${session.match_name || "Match"} - ${session.status}`;
      const modal = byId("history-modal");
      const list = byId("history-transcript-list");
      modal.dataset.sessionId = session.id;
      byId("history-modal-title").textContent = session.match_name || "Untitled match";
      byId("history-modal-meta").textContent =
        `${session.lang.toUpperCase()} | ${session.status} | ${new Date(session.started_at).toLocaleString()}`;
      list.replaceChildren();
      const loading = document.createElement("p");
      loading.className = "history-transcript-empty";
      loading.textContent = "Loading transcript...";
      list.append(loading);
      if (!modal.open) modal.showModal();

      const [subtitles] = await Promise.all([
        loadTranscript(session.id),
        restoreSavedMatch(session.match_id, true),
      ]);
      if (modal.dataset.sessionId === session.id) {
        showHistoryTranscript(session, subtitles);
      }
    });
    list.append(button);
  });
}

async function refreshHistory() {
  try {
    const data = await requestJson("/api/sessions");
    renderHistory(data.sessions);
    return data.sessions;
  } catch (error) {
    showError(`Could not load session history: ${error.message}`);
    return [];
  }
}

async function uploadSelectedMedia() {
  const file = byId("media-file").files[0];
  if (!file) throw new Error("Choose a recorded file first.");
  if (state.uploadedFile === file && state.uploadId) return state.uploadId;
  byId("source-feedback").textContent = `Uploading ${file.name}...`;
  byId("watch-message").textContent = "Uploading the recording to the local server...";
  const form = new FormData();
  form.append("file", file);
  const data = await requestJson("/api/upload", { method: "POST", body: form });
  state.uploadId = data.upload_id;
  state.uploadedFile = file;
  byId("media-file-name").textContent = `${data.filename} (${formatBytes(data.size)})`;
  byId("source-feedback").textContent =
    `${data.filename} uploaded. The server will prepare transcription when you start.`;
  return data.upload_id;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function installMediaPlayer(file) {
  const root = byId("media-player");
  if (state.mediaObjectUrl) {
    URL.revokeObjectURL(state.mediaObjectUrl);
  }
  const filename = file.name;
  const audioFile = file.type.startsWith("audio/")
    || /\.(aac|flac|m4a|mp3|ogg|wav)$/i.test(filename);
  const player = document.createElement(audioFile ? "audio" : "video");
  player.controls = true;
  player.preload = "metadata";
  if (!audioFile) player.playsInline = true;
  state.mediaObjectUrl = URL.createObjectURL(file);
  player.src = state.mediaObjectUrl;
  player.setAttribute("aria-label", "Local recording preview and playback");
  player.addEventListener("error", () => {
    byId("source-feedback").textContent =
      "The browser cannot preview this media format. You can still try starting transcription.";
  });
  root.replaceChildren(player);
  state.player = player;
  updateStage();
}

function clearMediaPlayer() {
  if (state.mediaObjectUrl) {
    URL.revokeObjectURL(state.mediaObjectUrl);
    state.mediaObjectUrl = null;
  }
  state.player = null;
  byId("media-player").replaceChildren();
  updateStage();
}

function selectedOptions() {
  return {
    no_vad: byId("no-vad").checked,
    chunk_seconds: Number(byId("chunk-seconds").value),
    model: byId("model-size").value,
    device: byId("asr-device").value,
    mt_device: byId("mt-device").value,
    compute_type: byId("compute-type").value === "auto"
      ? null
      : byId("compute-type").value,
    use_prompt: byId("use-prompt").checked,
    correct: byId("correct-names").checked,
  };
}

function startRecordedPlayback() {
  if (!state.player) return;
  state.player.play().catch(() => {
    byId("watch-message").textContent = "Press play on the media controls to begin playback.";
  });
}

async function startSession() {
  if (currentSourceType() === "file" && !byId("media-file").files[0]) {
    byId("source-feedback").textContent = "Choose an audio or video file before starting.";
    byId("watch-message").textContent = "Choose a recorded file before starting.";
    return;
  }
  if (currentSourceType() === "live" && !state.deviceAvailable) {
    byId("source-feedback").textContent = "No input device is available. Connect or enable one, then retry.";
    byId("watch-message").textContent = "Select a live input before starting.";
    return;
  }
  if (["loading", "running", "stopping"].includes(state.sessionStatus)) {
    byId("watch-message").textContent = `Session ${state.sessionStatus}. End it before starting another.`;
    return;
  }
  const button = byId("start-session");
  button.disabled = true;
  showError("");
  byId("watch-message").textContent = "";
  try {
    const matchId = await ensureMatchForStart();
    state.pendingPlayback = currentSourceType() === "file"
      && Boolean(byId("media-file").files[0]);
    if (state.pendingPlayback) {
      if (state.player) {
        state.player.pause();
        state.player.currentTime = 0;
      }
    } else if (state.player) {
      state.player.pause();
    }
    let source;
    if (currentSourceType() === "file") {
      const uploadId = await uploadSelectedMedia();
      source = { type: "file", upload_id: uploadId };
    } else {
      const rawDevice = byId("device-select").value;
      source = {
        type: "live",
        device_index: rawDevice === "" ? null : Number(rawDevice),
      };
    }

    clearTranscript();
    state.elapsedSeconds = 0;
    byId("elapsed-time").textContent = "00:00";
    byId("last-delay").textContent = "--";
    byId("backlog-count").textContent = "0";
    byId("chunk-count").textContent = "0 / 0";
    state.lastWarningMessage = "";
    const startRequest = requestJson("/api/session/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        match_id: matchId,
        lang: byId("language-select").value,
        source,
        options: selectedOptions(),
      }),
    });
    const data = await startRequest;
    state.activeSessionId = data.session_id;
    state.selectedSessionId = data.session_id;
    state.lastSubtitleId = 0;
    state.sessionStatus = data.status || "loading";
    byId("transcript-caption").textContent = "Live session";
    setSessionState(state.sessionStatus);
    byId("watch-message").textContent = sessionStatusMessage(state.sessionStatus);
    if (state.pendingPlayback && data.status === "running") {
      state.pendingPlayback = false;
      startRecordedPlayback();
    }
    byId("stop-session").disabled = false;
    await refreshHistory();
    updateExportLinks();
    updateStartAvailability();
  } catch (error) {
    state.pendingPlayback = false;
    if (state.player) state.player.pause();
    byId("watch-message").textContent = `Could not start: ${error.message}`;
    showError(error.message);
    updateStartAvailability();
  }
}

async function stopSession() {
  if (!["loading", "running", "stopping"].includes(state.sessionStatus)) {
    byId("watch-message").textContent = "No session is running. Press Start to begin one.";
    return;
  }
  if (state.sessionStatus === "stopping") {
    byId("watch-message").textContent = "The session is already stopping.";
    return;
  }
  byId("stop-session").disabled = true;
  state.pendingPlayback = false;
  if (state.player) state.player.pause();
  try {
    const data = await requestJson("/api/session/stop", { method: "POST" });
    state.sessionStatus = data.status || "idle";
    setSessionState(data.status || "idle");
    byId("watch-message").textContent =
      state.lastWarningMessage || sessionStatusMessage(state.sessionStatus);
  } catch (error) {
    showError(error.message);
    byId("stop-session").disabled = false;
  }
  updateStartAvailability();
  await refreshHistory();
}

// ---- Pop-out captions -------------------------------------------------
// Chrome/Edge support Document Picture-in-Picture: an always-on-top window
// that floats over YouTube or any other app. Other browsers get a popup.

const POPOUT_CSS = `
  html, body { margin: 0; height: 100%; background: #05090c; color: #fff;
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; }
  body { display: flex; align-items: center; justify-content: center; padding: 8px 14px;
    box-sizing: border-box; overflow: hidden; }
  #lines { text-align: center; font-weight: 750; line-height: 1.25;
    font-size: clamp(18px, 6.2vw, 44px); text-shadow: 0 2px 3px #000; transition: opacity 200ms; }
  #lines.is-hidden { opacity: 0; }
  #idle { color: #a4b2bc; font-size: 14px; }
`;

function popoutDocument() {
  const win = state.pipWindow;
  return win && !win.closed ? win.document : null;
}

function mirrorCueToPopout(lines) {
  const doc = popoutDocument();
  if (!doc) return;
  const target = doc.getElementById("lines");
  if (!target) return;
  if (!lines) {
    target.classList.add("is-hidden");
    return;
  }
  doc.getElementById("idle")?.remove();
  target.replaceChildren();
  (Array.isArray(lines) ? lines : []).slice(0, 2).forEach((text) => {
    const line = doc.createElement("div");
    line.textContent = text;
    target.append(line);
  });
  target.classList.remove("is-hidden");
}

function preparePopout(win) {
  const doc = win.document;
  doc.title = "Football Subtitles — captions";
  const style = doc.createElement("style");
  style.textContent = POPOUT_CSS;
  doc.head.append(style);
  doc.body.replaceChildren();
  const lines = doc.createElement("div");
  lines.id = "lines";
  const idle = doc.createElement("div");
  idle.id = "idle";
  idle.textContent = "Captions will appear here. Keep this window over your video.";
  lines.append(idle);
  doc.body.append(lines);
  state.pipWindow = win;
  byId("popout-captions").textContent = "Close pop-out";
  const onClose = () => {
    if (state.pipWindow === win) state.pipWindow = null;
    byId("popout-captions").textContent = "Pop-out captions";
  };
  win.addEventListener("pagehide", onClose);
  win.addEventListener("unload", onClose);
  const current = [...byId("subtitle-lines").children].map((node) => node.textContent);
  if (current.length && !byId("subtitle-box").classList.contains("is-hidden")) {
    mirrorCueToPopout(current);
  }
}

async function togglePopout() {
  if (popoutDocument()) {
    state.pipWindow.close();
    state.pipWindow = null;
    byId("popout-captions").textContent = "Pop-out captions";
    return;
  }
  try {
    if ("documentPictureInPicture" in window) {
      const win = await window.documentPictureInPicture.requestWindow({ width: 760, height: 170 });
      preparePopout(win);
      byId("watch-message").textContent =
        "Caption window opened. It stays on top: drag it over your video.";
      return;
    }
  } catch (error) {
    console.warn("Document Picture-in-Picture failed, using a popup", error);
  }
  const win = window.open("", "fbsubs-captions", "width=760,height=190");
  if (!win) {
    byId("watch-message").textContent =
      "The browser blocked the caption window. Allow pop-ups for this page and try again.";
    return;
  }
  preparePopout(win);
  byId("watch-message").textContent =
    "Caption window opened. (Chrome or Edge can keep it always on top.)";
}

async function toggleFullscreen() {
  const stage = byId("stage");
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await stage.requestFullscreen();
  } catch (error) {
    byId("watch-message").textContent = `Fullscreen is unavailable: ${error.message}`;
  }
}

function setCaptionSize(size) {
  document.body.dataset.captionSize = size;
  byId("caption-size").value = size;
  prefs.set("captionSize", size);
}

function delayLevel(ms) {
  if (ms < 3000) return "good";
  if (ms < 6000) return "warn";
  return "bad";
}

function setConnection(connected) {
  const pill = byId("conn-pill");
  pill.classList.toggle("pill-ok", connected);
  pill.classList.toggle("pill-bad", !connected);
  byId("conn-label").textContent = connected ? "Connected" : "Reconnecting…";
}

function renderCue(lines, cueId, streamStart) {
  state.cueId = cueId;
  state.currentCueStart = Number(streamStart);
  const target = byId("subtitle-lines");
  target.replaceChildren();
  (Array.isArray(lines) ? lines : []).slice(0, 2).forEach((text) => {
    const line = document.createElement("div");
    line.textContent = text;
    target.append(line);
  });
  byId("subtitle-box").classList.remove("is-hidden");
  mirrorCueToPopout(lines);
  const original = state.originalByStart
    .filter((row) => row.start <= state.currentCueStart + 0.5)
    .sort((left, right) => right.start - left.start)[0];
  if (original) byId("original-text").textContent = original.text;
}

function hideCue(cueId) {
  if (cueId !== state.cueId) return;
  byId("subtitle-box").classList.add("is-hidden");
  mirrorCueToPopout(null);
  window.setTimeout(() => {
    if (state.cueId === cueId && byId("subtitle-box").classList.contains("is-hidden")) {
      byId("subtitle-lines").replaceChildren();
      byId("original-text").textContent = "";
      state.currentCueStart = null;
    }
  }, 240);
}

function handleSocketEvent(event) {
  if (!event || !event.type) return;
  if (event.type === "status") {
    state.sessionStatus = event.status || "idle";
    setSessionState(event.status);
    if (event.session_id) {
      state.activeSessionId = event.session_id;
      if (!state.selectedSessionId) state.selectedSessionId = event.session_id;
      updateExportLinks();
    }
    if (event.status === "running" && state.pendingPlayback) {
      state.pendingPlayback = false;
      startRecordedPlayback();
    } else if (["stopped", "error"].includes(event.status)) {
      state.pendingPlayback = false;
      if (state.player) state.player.pause();
    }
    if (event.status === "loading") {
      byId("watch-message").textContent = sessionStatusMessage(event.status);
    } else if (event.status === "running") {
      byId("watch-message").textContent = currentSourceType() === "live"
        ? "Session running. Listening to the selected input..."
        : "Session running. Use the player controls to pause or seek.";
    } else if (event.status === "stopping") {
      byId("watch-message").textContent = sessionStatusMessage(event.status);
    } else if (event.status === "finished") {
      byId("watch-message").textContent = state.lastWarningMessage
        || sessionStatusMessage(event.status);
    } else if (event.status === "stopped") {
      byId("watch-message").textContent = state.lastWarningMessage
        || sessionStatusMessage(event.status);
    } else if (event.status === "error") {
      byId("watch-message").textContent = sessionStatusMessage(event.status);
    }
    const running = ["loading", "running", "stopping"].includes(event.status);
    byId("stop-session").disabled = !running;
    updateStartAvailability();
    if (event.status === "finished" || event.status === "stopped" || event.status === "error") {
      updateStartAvailability();
      refreshHistory();
    }
  } else if (event.type === "cue_show") {
    renderCue(event.lines, event.cue_id, event.stream_s);
  } else if (event.type === "cue_hide") {
    hideCue(event.cue_id);
  } else if (event.type === "transcript") {
    if (!state.activeSessionId) state.activeSessionId = state.selectedSessionId;
    if (state.selectedSessionId === state.activeSessionId) appendTranscriptRow(event);
  } else if (event.type === "stats") {
    state.elapsedSeconds = Number(event.elapsed_s) || state.elapsedSeconds;
    byId("elapsed-time").textContent = formatTime(state.elapsedSeconds);
    byId("chunk-count").textContent =
      `${Number(event.chunks) || 0} / ${Number(event.skipped) || 0}`;
    const delayMs = Number(event.last_delay_ms) || 0;
    const delayLabel = byId("last-delay");
    delayLabel.textContent = delayMs >= 1000
      ? `${(delayMs / 1000).toFixed(1)} s`
      : `${Math.round(delayMs)} ms`;
    delayLabel.dataset.level = delayLevel(delayMs);
    delayLabel.title = delayLevel(delayMs) === "bad"
      ? "Processing is slower than real time. Choose a faster Speed / quality setting."
      : "Time from hearing the audio to showing the subtitle.";
    byId("backlog-count").textContent = String(Number(event.backlog_cues) || 0);
  } else if (event.type === "warning") {
    state.lastWarningMessage = event.message;
    byId("watch-message").textContent = event.message;
  } else if (event.type === "error") {
    showError(event.message || "The session encountered an error.");
    byId("watch-message").textContent = event.message || "The session encountered an error.";
  }
}

function connectWebSocket() {
  if (!state.shouldReconnect) return;
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(`${protocol}//${window.location.host}/ws`);
  state.websocket = socket;
  socket.addEventListener("open", () => {
    state.reconnectDelay = 500;
    byId("reconnect-note").hidden = true;
    setConnection(true);
    syncCurrentSession();
  });
  socket.addEventListener("message", (message) => {
    try {
      handleSocketEvent(JSON.parse(message.data));
    } catch (error) {
      console.error("Invalid WebSocket event", error);
    }
  });
  socket.addEventListener("close", () => {
    if (!state.shouldReconnect) return;
    byId("reconnect-note").hidden = false;
    setConnection(false);
    window.clearTimeout(state.reconnectTimer);
    state.reconnectTimer = window.setTimeout(connectWebSocket, state.reconnectDelay);
    state.reconnectDelay = Math.min(state.reconnectDelay * 2, 10000);
  });
  socket.addEventListener("error", () => socket.close());
}

async function syncCurrentSession() {
  try {
    const current = await requestJson("/api/session");
    state.sessionStatus = current.status || "idle";
    setSessionState(current.status);
    if (current.session_id) {
      byId("watch-message").textContent = sessionStatusMessage(current.status);
      state.activeSessionId = current.session_id;
      if (!state.selectedSessionId) {
        state.selectedSessionId = current.session_id;
        await loadTranscript(current.session_id);
      }
      byId("stop-session").disabled = !["loading", "running", "stopping"].includes(current.status);
    }
    updateStartAvailability();
  } catch (error) {
    showError(`Could not restore session state: ${error.message}`);
  }
}

function renderAnswer(answer) {
  const box = byId("answer-box");
  byId("answer-placeholder").hidden = true;
  box.replaceChildren();
  const top = document.createElement("div");
  top.className = "answer-topline";
  const badge = document.createElement("span");
  badge.className = `answer-badge${answer.found ? "" : " not-found"}`;
  badge.textContent = answer.found ? "From transcript" : "Not said yet";
  const mode = document.createElement("span");
  mode.className = "answer-mode";
  mode.textContent = answer.mode;
  top.append(badge, mode);
  const text = document.createElement("p");
  text.className = "answer-text";
  text.textContent = answer.answer;
  box.append(top, text);
  if (answer.citations && answer.citations.length) {
    const list = document.createElement("ul");
    list.className = "citation-list";
    answer.citations.forEach((citation) => {
      const item = document.createElement("li");
      const time = document.createElement("span");
      time.className = "citation-time";
      time.textContent = citation.start_s == null ? citation.id : formatTime(citation.start_s);
      const excerpt = document.createElement("span");
      excerpt.textContent = citation.english || "";
      item.append(time, excerpt);
      list.append(item);
    });
    box.append(list);
  }
  box.hidden = false;
}

async function askQuestion(question) {
  if (!question.trim()) {
    byId("ask-feedback").textContent = "Type a question or choose an example above.";
    return;
  }
  if (!state.selectedSessionId) {
    byId("ask-feedback").textContent =
      "Your question is ready. Start a session or select one from History to ask it.";
    return;
  }
  state.isAsking = true;
  updateAskAvailability();
  byId("ask-button").disabled = true;
  byId("ask-label").textContent = "Thinking";
  byId("ask-spinner").hidden = false;
  byId("answer-box").hidden = true;
  byId("answer-placeholder").textContent =
    "Retrieving context and generating an English answer...";
  byId("answer-placeholder").hidden = false;
  try {
    const answer = await requestJson("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.selectedSessionId, question }),
    });
    renderAnswer(answer);
  } catch (error) {
    showError(`Question failed: ${error.message}`);
    byId("ask-feedback").textContent = `Question failed: ${error.message}`;
    byId("answer-placeholder").textContent =
      "The answer could not be generated. See the error message on the page.";
  } finally {
    byId("ask-label").textContent = "Ask";
    byId("ask-spinner").hidden = true;
    state.isAsking = false;
    updateStartAvailability();
  }
}

function bindEvents() {
  byId("history-modal-close").addEventListener("click", () => {
    byId("history-modal").close();
  });
  byId("history-modal").addEventListener("click", (event) => {
    if (event.target === event.currentTarget) event.currentTarget.close();
  });
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      activateTab(tab.dataset.tab);
      invalidateMatchPreview();
    });
  });
  ["home-team", "away-team", "typed-lineup", "pasted-lineup"].forEach((id) => {
    byId(id).addEventListener("input", invalidateMatchPreview);
  });
  byId("lineup-file").addEventListener("change", invalidateMatchPreview);
  byId("preview-match").addEventListener("click", previewMatch);
  byId("save-match").addEventListener("click", saveMatch);
  document.querySelectorAll('input[name="source-type"]').forEach((radio) => {
    radio.addEventListener("change", refreshSourceFields);
  });
  byId("device-select").addEventListener("change", () => {
    prefs.set("device", byId("device-select").value);
    updateStartAvailability();
  });
  byId("refresh-devices").addEventListener("click", loadDevices);
  byId("quality-profile").addEventListener("change", (event) => {
    const value = event.target.value;
    if (value === "custom") {
      byId("quality-profile").closest(".panel").querySelector(".advanced-options").open = true;
      prefs.set("profile", "custom");
      updateProfileHint();
    } else {
      applyProfile(value);
    }
  });
  ["model-size", "asr-device", "mt-device", "compute-type"].forEach((id) => {
    byId(id).addEventListener("change", () => {
      const name = matchingProfile();
      byId("quality-profile").value = name;
      prefs.set("profile", name);
      updateProfileHint();
    });
  });
  byId("language-select").addEventListener("change", (event) => {
    prefs.set("language", event.target.value);
  });
  byId("popout-captions").addEventListener("click", togglePopout);
  byId("fullscreen-stage").addEventListener("click", toggleFullscreen);
  byId("caption-size").addEventListener("change", (event) => setCaptionSize(event.target.value));
  byId("transcript-search").addEventListener("input", (event) => filterTranscript(event.target.value));
  byId("transcript-list").addEventListener("click", (event) => {
    seekToLine(event.target.closest(".transcript-line"));
  });
  byId("transcript-list").addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      const line = event.target.closest(".transcript-line");
      if (line) {
        event.preventDefault();
        seekToLine(line);
      }
    }
  });
  byId("jump-latest").addEventListener("click", () => {
    const list = byId("transcript-list");
    list.scrollTop = list.scrollHeight;
    state.autoScroll = true;
    byId("jump-latest").hidden = true;
  });
  byId("media-file").addEventListener("change", () => {
    state.uploadId = null;
    state.uploadedFile = null;
    const file = byId("media-file").files[0];
    if (file) {
      installMediaPlayer(file);
      byId("media-file-name").textContent = `${file.name} - preview ready; upload begins when you start.`;
      byId("source-feedback").textContent =
        "Ready. Press Start to subtitle it.";
    } else {
      clearMediaPlayer();
      byId("media-file-name").textContent = "Plays above; uploads to this local server when you start.";
      byId("source-feedback").textContent = "Choose an audio or video file to continue.";
    }
    updateStartAvailability();
  });
  byId("start-session").addEventListener("click", startSession);
  byId("stop-session").addEventListener("click", stopSession);
  byId("show-original").addEventListener("change", (event) => {
    byId("original-text").hidden = !event.target.checked;
  });
  byId("question-input").addEventListener("input", updateStartAvailability);
  byId("ask-form").addEventListener("submit", (event) => {
    event.preventDefault();
    askQuestion(byId("question-input").value);
  });
  document.querySelectorAll('[id^="export-"]').forEach((link) => {
    link.addEventListener("click", (event) => {
      if (!state.selectedSessionId) {
        event.preventDefault();
        byId("ask-feedback").textContent = "Start a session or select one from History before exporting.";
      }
    });
  });
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      byId("question-input").value = chip.dataset.question;
      updateStartAvailability();
      askQuestion(chip.dataset.question);
      if (!state.selectedSessionId) byId("question-input").focus();
    });
  });
  byId("transcript-list").addEventListener("scroll", (event) => {
    const list = event.currentTarget;
    state.autoScroll = list.scrollHeight - list.scrollTop - list.clientHeight < 48;
    if (state.autoScroll) byId("jump-latest").hidden = true;
  });
  window.addEventListener("beforeunload", () => {
    state.shouldReconnect = false;
    if (state.websocket) state.websocket.close();
    if (state.mediaObjectUrl) URL.revokeObjectURL(state.mediaObjectUrl);
    if (popoutDocument()) state.pipWindow.close();
  });
}

function restorePreferences() {
  setCaptionSize(prefs.get("captionSize", "m"));
  const language = prefs.get("language");
  const languageSelect = byId("language-select");
  if (language && [...languageSelect.options].some((option) => option.value === language)) {
    languageSelect.value = language;
  }
  if (prefs.get("source") === "live") {
    document.querySelector('input[name="source-type"][value="live"]').checked = true;
  }
}

async function initialize() {
  bindEvents();
  restorePreferences();
  activateTab("type");
  clearTranscript();
  refreshSourceFields();
  updateStartAvailability();
  const [, , sessions] = await Promise.all([
    loadTeamOptions(),
    loadConfig(),
    refreshHistory(),
  ]);
  const latestSession = sessions.find((session) => session.match_id);
  if (latestSession) {
    await restoreSavedMatch(latestSession.match_id);
    await restoreSessionPreferences(latestSession);
  }
  connectWebSocket();
}

initialize();
