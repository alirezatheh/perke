const TAB_LABELS = {
  highlights: "Highlights",
  graph: "Network Graph",
  scores: "Scores",
  topics: "Topic Clusters",
  positions: "Positions",
  comparison: "5-Model Compare",
};

const TAB_ORDER = [
  "highlights",
  "graph",
  "scores",
  "topics",
  "positions",
  "comparison",
];

const urlTheme = new URLSearchParams(window.location.search).get("__theme");
const prefersDark =
  urlTheme === "dark" ||
  (urlTheme !== "light" &&
    window.matchMedia &&
    window.matchMedia("(prefers-color-scheme: dark)").matches);

const state = {
  data: null,
  example: "nlp",
  model: "multipartite_rank",
  tab: "highlights",
  pageTheme: prefersDark ? "dark" : "light",
  plotTheme: prefersDark ? "dark" : "light",
};

const els = {
  versionPill: document.getElementById("version-pill"),
  pageThemeBtn: document.getElementById("page-theme-btn"),
  pageThemeLabel: document.getElementById("page-theme-label"),
  copyInstallBtn: document.getElementById("copy-install-btn"),
  copyInstallVal: document.getElementById("copy-install-val"),
  copyInstallLbl: document.getElementById("copy-install-lbl"),
  examplesGrid: document.getElementById("examples-grid"),
  passageMeta: document.getElementById("passage-meta"),
  passageText: document.getElementById("passage-text"),
  modelPills: document.getElementById("model-pills"),
  modelFamilyHint: document.getElementById("model-family-hint"),
  plotThemeBtns: Array.from(document.querySelectorAll("[data-plot-theme]")),
  summaryStrip: document.getElementById("summary-strip"),
  chartTabs: Array.from(document.querySelectorAll(".chart-tab")),
  topicNote: document.getElementById("topic-note"),
  chartImg: document.getElementById("chart-img"),
  chartCaption: document.getElementById("chart-caption"),
  downloadBtn: document.getElementById("download-btn"),
  zoomTrigger: document.getElementById("zoom-trigger"),
  zoomBtn: document.getElementById("zoom-btn"),
  kpTbody: document.getElementById("kp-tbody"),
  codeSnippet: document.getElementById("code-snippet"),
  copyCodeBtn: document.getElementById("copy-code-btn"),
  lightbox: document.getElementById("lightbox"),
  lightboxImg: document.getElementById("lightbox-img"),
  lightboxCaption: document.getElementById("lightbox-caption"),
  lightboxClose: document.getElementById("lightbox-close"),
};

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  document.execCommand("copy");
  ta.remove();
}

function applyPageTheme(theme) {
  state.pageTheme = theme;
  document.documentElement.setAttribute("data-theme", theme);
  els.pageThemeLabel.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
}

function renderExamples() {
  const fragment = document.createDocumentFragment();
  for (const ex of state.data.examples) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `example-btn${ex.key === state.example ? " active" : ""}`;
    btn.setAttribute("aria-pressed", String(ex.key === state.example));
    btn.innerHTML =
      `<span class="example-fa" lang="fa" dir="rtl">${escapeHtml(ex.short_label)}</span>` +
      `<span class="example-tag">${escapeHtml(ex.tag)}</span>`;
    btn.addEventListener("click", () => {
      state.example = ex.key;
      state.model = ex.default_model;
      renderAll();
    });
    fragment.appendChild(btn);
  }
  els.examplesGrid.replaceChildren(fragment);
}

function renderModels() {
  const fragment = document.createDocumentFragment();
  for (const m of state.data.models) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `model-pill${m.key === state.model ? " active" : ""}`;
    btn.setAttribute("aria-pressed", String(m.key === state.model));
    btn.textContent = m.label;
    btn.addEventListener("click", () => {
      state.model = m.key;
      renderAll();
    });
    fragment.appendChild(btn);
  }
  els.modelPills.replaceChildren(fragment);

  const activeModel = state.data.models.find((m) => m.key === state.model);
  els.modelFamilyHint.textContent = activeModel
    ? `${activeModel.label} · ${activeModel.family}`
    : "";
}

function renderPlotThemeControls() {
  for (const btn of els.plotThemeBtns) {
    const active = btn.dataset.plotTheme === state.plotTheme;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  }
}

function renderChartTabs() {
  for (const tabBtn of els.chartTabs) {
    const active = tabBtn.dataset.tab === state.tab;
    tabBtn.setAttribute("aria-selected", String(active));
    tabBtn.tabIndex = active ? 0 : -1;
  }
}

function renderTable(rows) {
  const maxScore = Math.max(...rows.map((r) => r.score), 1e-6);
  const fragment = document.createDocumentFragment();

  for (const row of rows) {
    const pct = Math.max(6, Math.min(100, (row.score / maxScore) * 100));
    const tr = document.createElement("tr");
    tr.innerHTML =
      `<td><span class="rank-badge">${row.rank}</span></td>` +
      `<td class="phrase-cell" lang="fa" dir="rtl">${escapeHtml(row.phrase)}</td>` +
      `<td class="score-cell">` +
      `<div class="score-row">` +
      `<div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>` +
      `<span class="mono-num">${row.score.toFixed(4)}</span>` +
      `</div>` +
      `</td>` +
      `<td class="mono-num">${row.mentions}</td>`;
    fragment.appendChild(tr);
  }
  els.kpTbody.replaceChildren(fragment);
}

function preloadSiblingTabs(plots) {
  for (const tabKey of TAB_ORDER) {
    if (tabKey !== state.tab && plots[tabKey]) {
      const img = new Image();
      img.src = `./${plots[tabKey]}`;
    }
  }
}

function renderAll() {
  const exMeta = state.data.examples.find((e) => e.key === state.example);
  const entry = state.data.results[state.example][state.model];
  const plots = entry.plots[state.plotTheme];
  const plotSrc = `./${plots[state.tab]}`;
  const filename =
    state.tab === "comparison"
      ? `perke-${state.example}-model-comparison-${state.plotTheme}.png`
      : `perke-${state.example}-${state.model}-${state.tab}-${state.plotTheme}.png`;

  renderExamples();
  renderModels();
  renderPlotThemeControls();
  renderChartTabs();

  els.passageText.textContent = exMeta.text;
  els.passageMeta.textContent =
    `${exMeta.tag} · ${entry.sentence_count} sentences · ${exMeta.text.length.toLocaleString()} chars`;

  els.summaryStrip.innerHTML =
    `Extracted <strong>${entry.keyphrase_count}</strong> keyphrases with ` +
    `<code>${escapeHtml(entry.display_name)}</code> from ` +
    `<strong>${entry.sentence_count}</strong> sentences and ` +
    `<strong>${entry.candidate_count}</strong> candidates.`;

  if (state.tab === "topics" && entry.topic_note) {
    els.topicNote.innerHTML = entry.topic_note;
    els.topicNote.classList.remove("hidden");
  } else {
    els.topicNote.classList.add("hidden");
  }

  els.chartImg.src = plotSrc;
  els.chartImg.alt = `${entry.display_name} — ${TAB_LABELS[state.tab]} (${exMeta.tag}, ${state.plotTheme} theme)`;
  els.chartCaption.textContent =
    `${entry.display_name} · ${TAB_LABELS[state.tab]} · ${state.plotTheme === "dark" ? "Dark" : "Light"} Theme`;

  els.downloadBtn.href = plotSrc;
  els.downloadBtn.download = filename;

  renderTable(entry.rows);
  els.codeSnippet.textContent = entry.snippets[state.plotTheme];

  if ("requestIdleCallback" in window) {
    window.requestIdleCallback(() => preloadSiblingTabs(plots));
  }
}

function openLightbox() {
  els.lightboxImg.src = els.chartImg.src;
  els.lightboxImg.alt = els.chartImg.alt;
  els.lightboxCaption.textContent = els.chartCaption.textContent;
  els.lightbox.showModal();
}

function bindEvents() {
  els.pageThemeBtn.addEventListener("click", () => {
    const next = state.pageTheme === "dark" ? "light" : "dark";
    applyPageTheme(next);
    state.plotTheme = next;
    renderAll();
  });

  for (const btn of els.plotThemeBtns) {
    btn.addEventListener("click", () => {
      state.plotTheme = btn.dataset.plotTheme;
      renderAll();
    });
  }

  for (const tabBtn of els.chartTabs) {
    tabBtn.addEventListener("click", () => {
      state.tab = tabBtn.dataset.tab;
      renderAll();
    });
    tabBtn.addEventListener("keydown", (event) => {
      const idx = TAB_ORDER.indexOf(state.tab);
      let nextIdx = -1;
      if (event.key === "ArrowRight") nextIdx = (idx + 1) % TAB_ORDER.length;
      else if (event.key === "ArrowLeft")
        nextIdx = (idx - 1 + TAB_ORDER.length) % TAB_ORDER.length;
      else if (event.key === "Home") nextIdx = 0;
      else if (event.key === "End") nextIdx = TAB_ORDER.length - 1;
      if (nextIdx >= 0) {
        event.preventDefault();
        state.tab = TAB_ORDER[nextIdx];
        renderAll();
        els.chartTabs[nextIdx].focus();
      }
    });
  }

  els.copyInstallBtn.addEventListener("click", async () => {
    try {
      await copyText("pip install perke");
      els.copyInstallLbl.textContent = "Copied to clipboard";
      setTimeout(() => {
        els.copyInstallLbl.textContent = "Click to copy · CLI";
      }, 1800);
    } catch {
      els.copyInstallLbl.textContent = "pip install perke";
    }
  });

  els.copyCodeBtn.addEventListener("click", async () => {
    try {
      await copyText(els.codeSnippet.textContent || "");
      els.copyCodeBtn.textContent = "Copied";
      setTimeout(() => {
        els.copyCodeBtn.textContent = "Copy";
      }, 1800);
    } catch {
      els.copyCodeBtn.textContent = "Copy";
    }
  });

  els.zoomTrigger.addEventListener("click", openLightbox);
  els.zoomBtn.addEventListener("click", openLightbox);
  els.lightboxClose.addEventListener("click", () => els.lightbox.close());
  els.lightbox.addEventListener("click", (event) => {
    if (event.target === els.lightbox) {
      els.lightbox.close();
    }
  });
}

async function init() {
  applyPageTheme(state.pageTheme);
  bindEvents();
  const res = await fetch("./data/results.json");
  if (!res.ok) {
    throw new Error(`Failed to load precomputed results (${res.status})`);
  }
  state.data = await res.json();
  els.versionPill.textContent = `v${state.data.version} · Python 3.12–3.13 · MIT`;
  renderAll();
}

init().catch((err) => {
  els.summaryStrip.textContent = `Could not initialize explorer: ${err.message}`;
});
