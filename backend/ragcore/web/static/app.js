// app.js — vanilla JS chat client for the RAGCORE RAG server.py backend.
// No build step / framework: fetch() + DOM, kept intentionally simple.

const chatLog = document.getElementById("chatLog");
const composer = document.getElementById("composer");
const queryInput = document.getElementById("queryInput");
const sendBtn = document.getElementById("sendBtn");
const modeBadge = document.getElementById("modeBadge");
const themeToggle = document.getElementById("themeToggle");
const themeToggleIcon = document.getElementById("themeToggleIcon");
const sidebar = document.getElementById("sidebar");
const sidebarToggle = document.getElementById("sidebarToggle");
const sidebarSlideToggle = document.getElementById("sidebarSlideToggle");
const sidebarResizeHandle = document.getElementById("sidebarResizeHandle");
const newChatBtn = document.getElementById("newChatBtn");
const sessionList = document.getElementById("sessionList");
const docViewer = document.getElementById("docViewer");
const docViewerScrim = document.getElementById("docViewerScrim");
const docViewerTitle = document.getElementById("docViewerTitle");
const docViewerFrame = document.getElementById("docViewerFrame");
const docViewerOpenTab = document.getElementById("docViewerOpenTab");
const docViewerClose = document.getElementById("docViewerClose");
const userBadge = document.getElementById("userBadge");
const userAvatar = document.getElementById("userAvatar");
const userMenuToggle = document.getElementById("userMenuToggle");
const userMenuPanel = document.getElementById("userMenuPanel");
const adminLink = document.getElementById("adminLink");
const logoutBtn = document.getElementById("logoutBtn");

// ── Query/Upload view switcher ────────────────────────────────────────────
const viewTabQuery = document.getElementById("viewTabQuery");
const viewTabUpload = document.getElementById("viewTabUpload");
const chatShell = document.getElementById("chatShell");
const uploadShell = document.getElementById("uploadShell");
const uploadDropzone = document.getElementById("uploadDropzone");
const uploadDropzoneInput = document.getElementById("uploadDropzoneInput");
const uploadDocList = document.getElementById("uploadDocList");
const uploadComposer = document.getElementById("uploadComposer");
const uploadQueryInput = document.getElementById("uploadQueryInput");

// ── Live document upload/viewer elements ──────────────────────────────────
const liveDocChips = document.getElementById("liveDocChips");
const docViewerModeToggle = document.getElementById("docViewerModeToggle");
const docViewerImageBtn = document.getElementById("docViewerImageBtn");
const docViewerTextBtn = document.getElementById("docViewerTextBtn");
const liveDocBody = document.getElementById("liveDocBody");
const liveDocImagePane = document.getElementById("liveDocImagePane");
const liveDocTextPane = document.getElementById("liveDocTextPane");
const liveDocImage = document.getElementById("liveDocImage");
const liveDocText = document.getElementById("liveDocText");
const liveDocAssets = document.getElementById("liveDocAssets");
const liveDocPrevPage = document.getElementById("liveDocPrevPage");
const liveDocNextPage = document.getElementById("liveDocNextPage");
const liveDocPageLabel = document.getElementById("liveDocPageLabel");
const admPanel = document.getElementById("admPanel");
const admPanelScrim = document.getElementById("admPanelScrim");
const admPanelTitle = document.getElementById("admPanelTitle");
const admPanelBody = document.getElementById("admPanelBody");
const admPanelClose = document.getElementById("admPanelClose");

// currentSessionId is null until the first message of a fresh chat gets a
// session_id back from /api/chat (server.py creates it lazily on first
// save) -- every subsequent message in this browser tab reuses it so the
// whole conversation lands under one chat_sessions row.
let currentSessionId = null;

// Varied phrasings for the empty-chat greeting -- picked once per render
// (New Chat click, or landing on a session with no messages yet) rather
// than always showing the exact same line every single time.
const EMPTY_STATE_GREETINGS = [
  "Ask a question about the audit-report corpus.",
  "What would you like to know about the audit reports?",
  "Search across SAI audit reports and STANDARDS standards.",
  "Ask about an audit finding, a standard, or a specific report.",
];

function emptyStateHtml() {
  const greeting = EMPTY_STATE_GREETINGS[Math.floor(Math.random() * EMPTY_STATE_GREETINGS.length)];
  return `
    <div class="empty-state">
      <p>${greeting}</p>
    </div>
  `;
}

// ── Theme toggle (persisted in localStorage) ─────────────────────────────
const THEME_KEY = "ragcore-theme";

function applyTheme(theme) {
  if (theme === "light") {
    document.documentElement.setAttribute("data-theme", "light");
    themeToggleIcon.textContent = "☀"; // sun
  } else {
    document.documentElement.removeAttribute("data-theme");
    themeToggleIcon.textContent = "☽"; // moon
  }
}

const savedTheme = localStorage.getItem(THEME_KEY) || "dark";
applyTheme(savedTheme);

themeToggle.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
  const next = current === "light" ? "dark" : "light";
  applyTheme(next);
  localStorage.setItem(THEME_KEY, next);
});

// ── Sidebar collapse toggle (persisted in localStorage) ─────────────────
// Two triggers share one function: the hamburger icon up in the topbar,
// and sidebarSlideToggle -- a small tab docked to the sidebar's edge that
// stays visible in BOTH states (unlike a close button that vanishes with
// the panel it closed) and physically rides along with the panel's own
// width transition since it's a normal flex sibling, not something
// floated on top -- so collapsing/expanding reads as one continuous slide
// instead of a panel disappearing and a separate button reappearing
// somewhere else to bring it back.
const SIDEBAR_KEY = "ragcore-sidebar-collapsed";

function setSidebarCollapsed(collapsed) {
  sidebar.classList.toggle("collapsed", collapsed);
  sidebarSlideToggle.classList.toggle("collapsed", collapsed);
  sidebarSlideToggle.textContent = collapsed ? "›" : "‹"; // › : ‹
  sidebarSlideToggle.title = collapsed ? "Open chat history" : "Close chat history";
  sidebarSlideToggle.setAttribute("aria-label", sidebarSlideToggle.title);
  localStorage.setItem(SIDEBAR_KEY, collapsed ? "1" : "0");
}

const startCollapsed = localStorage.getItem(SIDEBAR_KEY) === "1";
if (startCollapsed) setSidebarCollapsed(true);

sidebarToggle.addEventListener("click", () => {
  setSidebarCollapsed(!sidebar.classList.contains("collapsed"));
});
sidebarSlideToggle.addEventListener("click", () => {
  setSidebarCollapsed(!sidebar.classList.contains("collapsed"));
});

// ── Sidebar resize (drag the handle, persisted in localStorage) ─────────
// Width lives on a CSS custom property (--sidebar-w, read by .sidebar in
// style.css) rather than sidebar.style.width directly, so the same value
// keeps working whether or not the panel is currently collapsed -- see
// .sidebar.collapsed's !important override in style.css.
const SIDEBAR_WIDTH_KEY = "ragcore-sidebar-width";
const SIDEBAR_MIN_WIDTH = 200;
const SIDEBAR_MAX_WIDTH = 440;

function clampSidebarWidth(px) {
  return Math.min(SIDEBAR_MAX_WIDTH, Math.max(SIDEBAR_MIN_WIDTH, Math.round(px)));
}

function setSidebarWidth(px, persist) {
  const clamped = clampSidebarWidth(px);
  sidebar.style.setProperty("--sidebar-w", `${clamped}px`);
  if (persist) localStorage.setItem(SIDEBAR_WIDTH_KEY, String(clamped));
  return clamped;
}

const savedWidth = parseInt(localStorage.getItem(SIDEBAR_WIDTH_KEY), 10);
if (!Number.isNaN(savedWidth)) setSidebarWidth(savedWidth, false);

let sidebarDragging = false;

sidebarResizeHandle.addEventListener("mousedown", (e) => {
  if (sidebar.classList.contains("collapsed")) return;
  sidebarDragging = true;
  document.body.classList.add("sidebar-resizing");
  e.preventDefault(); // avoid selecting chat-log text while dragging
});

window.addEventListener("mousemove", (e) => {
  if (!sidebarDragging) return;
  setSidebarWidth(e.clientX - sidebar.getBoundingClientRect().left, false);
});

window.addEventListener("mouseup", () => {
  if (!sidebarDragging) return;
  sidebarDragging = false;
  document.body.classList.remove("sidebar-resizing");
  setSidebarWidth(sidebar.getBoundingClientRect().width, true);
});

// Keyboard equivalent (the handle is a focusable role="separator") -- 16px
// per arrow press, mirroring how a native resizable panel usually behaves.
sidebarResizeHandle.addEventListener("keydown", (e) => {
  if (sidebar.classList.contains("collapsed")) return;
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
  e.preventDefault();
  const delta = e.key === "ArrowRight" ? 16 : -16;
  const current = sidebar.getBoundingClientRect().width;
  setSidebarWidth(current + delta, true);
});

// ── Source document preview panel ─────────────────────────────────────
// Clicking a source used to navigate the whole tab to /api/document/{doc_id}
// (target="_blank"); now it opens an in-page slide-in panel with that same
// URL loaded in an iframe instead -- see buildSourcesPanel below for where
// this gets called.
function openDocViewer(docId, title, page) {
  docViewerTitle.textContent = title || docId;
  let url = `/api/document/${encodeURIComponent(docId)}`;
  // #page=N is the browser-native PDF viewer's own URL-fragment convention
  // (Chrome/Firefox both honor it on initial load) -- opens the PDF at the
  // actual page this chunk's text came from instead of always page 1. Only
  // appended when we actually have a real page number (see server.py
  // _build_sources -- backfilled from the original extraction data, not
  // available for every chunk); falls back to page 1 otherwise, same as before.
  if (Number.isInteger(page) && page > 0) {
    url += `#page=${page}`;
  }
  // Clicking a DIFFERENT source chunk from the SAME document changes only
  // the #page= fragment, not the base URL -- confirmed live as a real bug:
  // the browser's embedded PDF viewer treats a fragment-only src change as
  // a same-document navigation and doesn't reliably re-jump to the new
  // page, so a second click within one document silently stayed on
  // whatever page the first click landed on. Clearing src first forces a
  // genuine reload every time, so each click's own page always wins, even
  // when the underlying PDF (and thus the base URL) hasn't changed.
  docViewerFrame.src = "about:blank";
  requestAnimationFrame(() => {
    docViewerFrame.src = url;
  });
  docViewerOpenTab.href = url;
  docViewer.classList.add("open");
  docViewer.setAttribute("aria-hidden", "false");
  docViewerScrim.classList.add("open");
}

function closeDocViewer() {
  docViewer.classList.remove("open");
  docViewer.setAttribute("aria-hidden", "true");
  docViewerScrim.classList.remove("open");
  docViewerFrame.src = ""; // stop the PDF load / release its memory once hidden
  // Also tear down the live-doc split view, whichever path opened it --
  // closeDocViewer is the one shared close path for both (scrim click,
  // Escape, the × button), so it must reset both, not just whichever one
  // happened to open the drawer last time.
  liveDocBody.hidden = true;
  docViewerFrame.hidden = false;
  docViewerModeToggle.hidden = true;
  liveDocImage.src = "";
  liveDocState.docId = null;
}

docViewerClose.addEventListener("click", closeDocViewer);
docViewerScrim.addEventListener("click", closeDocViewer);
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && docViewer.classList.contains("open")) closeDocViewer();
});

// ── Live document split viewer (Image | Text), for an uploaded FRS ────────
// Reuses the SAME #docViewer/#docViewerScrim drawer openDocViewer already
// uses (see that function's own comment on the stacking-context fix this
// depends on) -- just swaps its body content instead of building a second
// panel, and shows the Image/Text toggle only in this path.
const liveDocState = { docId: null, page: 1, pageCount: 1, view: "image", title: "" };

function _setLiveDocView(view) {
  liveDocState.view = view;
  const showImage = view === "image";
  liveDocImagePane.hidden = !showImage;
  liveDocTextPane.hidden = showImage;
  docViewerImageBtn.classList.toggle("active", showImage);
  docViewerTextBtn.classList.toggle("active", !showImage);
  _renderLiveDocPage();
}

docViewerImageBtn.addEventListener("click", () => _setLiveDocView("image"));
docViewerTextBtn.addEventListener("click", () => _setLiveDocView("text"));

function _escapeHtmlLive(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function _renderLiveDocPage() {
  const { docId, page, pageCount, view } = liveDocState;
  if (!docId) return;
  liveDocPageLabel.textContent = `Page ${page} of ${pageCount || "?"}`;
  liveDocPrevPage.disabled = page <= 1;
  liveDocNextPage.disabled = pageCount ? page >= pageCount : false;

  if (view === "image") {
    liveDocImage.src = `/api/live/${encodeURIComponent(docId)}/page/${page}.webp`;
    return;
  }

  liveDocText.textContent = "Loading…";
  liveDocAssets.innerHTML = "";
  try {
    const resp = await fetch(`/api/live/${encodeURIComponent(docId)}/page/${page}/text`);
    const data = await resp.json();
    if (!data.ok) {
      liveDocText.textContent = "Could not load this page's text.";
      return;
    }
    liveDocText.textContent = data.text || "(no text extracted for this page)";
    (data.assets || []).forEach((a) => {
      const card = el("div", "live-doc-asset");
      if (a.minio_image_key) {
        const img = document.createElement("img");
        img.alt = a.caption || a.asset_type || "figure";
        img.src = `/api/live/${encodeURIComponent(docId)}/page/${page}.webp`; // placeholder frame; real asset crop URL not separately routed in v1
        card.appendChild(img);
      }
      const narrationText = a.narration || (a.narration_status === "failed" ? "(description unavailable)" : "(description pending)");
      card.appendChild(el("div", "live-doc-asset-narration", `${a.caption ? a.caption + " — " : ""}${narrationText}`));
      liveDocAssets.appendChild(card);
    });
  } catch (err) {
    liveDocText.textContent = "Could not load this page's text.";
  }
}

liveDocPrevPage.addEventListener("click", () => {
  if (liveDocState.page > 1) {
    liveDocState.page -= 1;
    _renderLiveDocPage();
  }
});
liveDocNextPage.addEventListener("click", () => {
  if (!liveDocState.pageCount || liveDocState.page < liveDocState.pageCount) {
    liveDocState.page += 1;
    _renderLiveDocPage();
  }
});

async function openLiveDocViewer(docId, title, page) {
  docViewerTitle.textContent = title || docId;
  docViewerOpenTab.href = `/api/live/${encodeURIComponent(docId)}/page/${page || 1}.webp`;
  docViewerFrame.hidden = true;
  docViewerFrame.src = "about:blank";
  liveDocBody.hidden = false;
  docViewerModeToggle.hidden = false;

  liveDocState.docId = docId;
  liveDocState.page = Number.isInteger(page) && page > 0 ? page : 1;
  liveDocState.pageCount = 1;
  liveDocState.title = title;
  _setLiveDocView("image");

  docViewer.classList.add("open");
  docViewer.setAttribute("aria-hidden", "false");
  docViewerScrim.classList.add("open");

  try {
    const resp = await fetch(`/api/live/${encodeURIComponent(docId)}/status`);
    const data = await resp.json();
    if (data.ok && data.page_count) {
      liveDocState.pageCount = data.page_count;
      _renderLiveDocPage();
    }
  } catch (err) {
    /* page count stays unknown; pager still works, just without a known upper bound */
  }
}

// A source is openable either because it's a corpus PDF this server can
// stream (has_source_pdf, from server.py _build_sources' 4 MinIO
// resolvers) or because it's one of THIS session's own live-uploaded
// documents (liveDocs, populated by loadLiveDocs). has_source_pdf only
// ever checks the corpus resolvers -- it has no idea live docs exist --
// so a citation pointing at an uploaded document always came back
// has_source_pdf:false and silently failed to open (confirmed live: most
// turns citing an uploaded document had EVERY source unopenable this
// way, not just a few). _admSourceLink already got this right for the
// ADM panel; this is the same logic shared with chat citation chips and
// the Sources panel. Also prefers the real document name over a raw
// doc_id, same reasoning as _admSourceLink's own label.
function _sourceIsOpenable(source) {
  return !!source && (!!source.has_source_pdf || !!liveDocs[source.doc_id]);
}
function _sourceDisplayName(source) {
  if (liveDocs[source.doc_id]) return liveDocs[source.doc_id].filename || "this document";
  return !_isEmptyVal(source.doc_title) ? source.doc_title : (source.doc_id || "source");
}
function _openSource(source) {
  if (liveDocs[source.doc_id]) openLiveDocViewer(source.doc_id, _sourceDisplayName(source), source.page);
  else openDocViewer(source.doc_id, _sourceDisplayName(source), source.page);
}

function _admSourceLink(ref, liveDocId) {
  const page = Number(ref.page) || 1;
  const isLiveDoc = String(ref.doc_id) === String(liveDocId);
  // A raw doc_id (a corpus code or a live-document UUID) is meaningless to
  // a reader -- prefer the actual document name wherever one is known
  // (ref.doc_title for corpus refs, now stamped by adm.generate._verify_refs
  // / adm.coverage.find_absent_control_domains; the live document's own
  // filename for a self-reference), and fall back to the doc_id only when
  // genuinely nothing better is available.
  const docName = isLiveDoc
    ? (liveDocs[liveDocId]?.filename || "this document")
    : (!_isEmptyVal(ref.doc_title) ? ref.doc_title : (ref.doc_id || "source"));
  const label = `${docName} · p.${page}`;
  const a = el("button", "adm-source-link", label);
  a.type = "button";
  a.addEventListener("click", () => {
    if (isLiveDoc) openLiveDocViewer(liveDocId, liveDocs[liveDocId]?.filename || "Live document", page);
    else openDocViewer(ref.doc_id, docName, page);
  });
  return a;
}

function _renderAdmPanel(docId, adm, requirements = []) {
  admPanelBody.innerHTML = "";
  const toolbar = el("div", "adm-toolbar");
  const xlsx = el("a", null, "Download Excel"); xlsx.href = `/api/live/${encodeURIComponent(docId)}/adm.xlsx`;
  const docx = el("a", null, "Download Word"); docx.href = `/api/live/${encodeURIComponent(docId)}/adm.docx`;
  const changes = el("button", null, "Version changes");
  changes.type = "button"; changes.addEventListener("click", () => _showAdmVersionDiff(docId));
  const interfaces = el("button", null, "Interface findings");
  interfaces.type = "button"; interfaces.addEventListener("click", () => _showInterfaceFindings(docId));
  const summaryBtn = el("button", "primary", "Executive summary");
  summaryBtn.type = "button"; summaryBtn.addEventListener("click", () => _showExecutiveSummary(docId));
  const traceBtn = el("button", null, "Traceability");
  traceBtn.type = "button"; traceBtn.addEventListener("click", () => _showTraceability(docId));
  toolbar.append(summaryBtn, traceBtn, xlsx, docx, changes, interfaces);
  admPanelBody.appendChild(toolbar);

  const coverage = adm.coverage || { total: 0, covered: 0, uncovered: 0 };
  const pct = coverage.total ? Math.round(coverage.covered / coverage.total * 100) : 0;
  // A ring/gauge instead of the old horizontal fill bar -- a left-to-right
  // filling bar is the universal visual convention for "this is still
  // loading", which is exactly the wrong read for a static coverage METRIC
  // (confirmed as real user confusion: it was mistaken for a stuck/loading
  // progress indicator, not a completed measurement). A ring reads as a
  // gauge/stat, the dashboard convention for "X% of a fixed total", with
  // no implication that it's still moving.
  const r = 18;
  const circumference = 2 * Math.PI * r;
  const offset = circumference * (1 - pct / 100);
  const meter = el("div", "adm-coverage");
  meter.innerHTML = `
    <div class="adm-coverage-ring-wrap">
      <svg class="adm-coverage-ring" viewBox="0 0 44 44" aria-hidden="true">
        <circle class="adm-coverage-ring-track" cx="22" cy="22" r="${r}" />
        <circle class="adm-coverage-ring-fill" cx="22" cy="22" r="${r}"
          style="stroke-dasharray:${circumference};stroke-dashoffset:${offset}" />
      </svg>
      <div class="adm-coverage-ring-pct">${pct}%</div>
    </div>
    <div class="adm-coverage-text">
      <div class="adm-label">Requirement coverage</div>
      <strong>${coverage.covered} of ${coverage.total} requirements</strong>
    </div>`;
  admPanelBody.appendChild(meter);

  if (requirements.length) {
    const reqSection = el("section", "adm-area");
    reqSection.appendChild(el("h3", null, "Requirement inventory"));
    requirements.forEach((req) => {
      const line = el("div", "adm-test");
      line.appendChild(el("strong", null, req.requirement_id));
      line.appendChild(el("p", null, req.text || ""));
      if (req.source_page) line.appendChild(_admSourceLink({ doc_id: docId, page: req.source_page }, docId));
      reqSection.appendChild(line);
    });
    admPanelBody.appendChild(reqSection);
  }

  if ((adm.gaps || []).length) {
    admPanelBody.appendChild(el("h3", null, "Coverage and silence findings"));
    (adm.gaps || []).forEach((gap) => {
      const finding = el("div", "adm-gap");
      finding.appendChild(el("strong", null, `${gap.gap_type}: ${gap.subject}`));
      finding.appendChild(el("p", null, gap.expectation || ""));
      (gap.corpus_refs || []).forEach((ref) => finding.appendChild(_admSourceLink(ref, docId)));
      admPanelBody.appendChild(finding);
    });
  }

  // The full ADM Matrix / Test Cases tables are wide (mirroring the
  // XLSX/DOCX export's own column shape) and were previously rendered
  // inline in this side panel, where the panel's own width forced long
  // free-text columns to wrap/collide into each other -- reported as the
  // tables "merging text" and looking chaotic. They now render on demand
  // in the full-width insight modal (see _showAdmMatrixPreview), and the
  // trigger for that -- along with Regenerate, also a power-user/mutating
  // action -- lives at the bottom of the panel rather than the top
  // toolbar, since both are "go deeper" actions taken after skimming the
  // summary/coverage/requirements above, not the first thing offered.
  const bottomToolbar = el("div", "adm-toolbar adm-toolbar-bottom");
  const previewBtn = el("button", "primary", "Preview ADM matrix");
  previewBtn.type = "button";
  previewBtn.addEventListener("click", () => _showAdmMatrixPreview(docId, adm));
  bottomToolbar.appendChild(previewBtn);
  if (isAdmin) {
    const regen = el("button", null, "Regenerate full ADM");
    regen.type = "button";
    regen.addEventListener("click", () => _generateAdm(docId));
    bottomToolbar.appendChild(regen);
  }
  admPanelBody.appendChild(bottomToolbar);
}

// Builds the ADM Matrix + Test Cases tables (mirroring the XLSX/DOCX
// export's own two main sheets) into `container`. Shared by the on-demand
// preview modal; kept out of the side panel itself so the panel doesn't
// have to be wide enough for a table with this many columns.
function _buildAdmTables(container, docId, adm) {
  const rows = adm.rows || [];
  if (rows.length) {
    container.appendChild(el("h3", null, "ADM Matrix"));
    const matrixWrap = el("div", "adm-table-wrap");
    const matrixTable = el("table", "adm-table");
    const mHead = el("tr", null);
    ["Area", "Objective", "Audit Question", "Criteria", "Risk", "Limitations", "Sources", "More"]
      .concat(isAdmin ? ["Actions"] : [])
      .forEach((h) => mHead.appendChild(el("th", null, h)));
    const mThead = el("thead", null); mThead.appendChild(mHead);
    matrixTable.appendChild(mThead);
    const mBody = el("tbody", null);

    rows.forEach((row) => {
      const risk = (row.risk_score >= 6 ? "high" : row.risk_score >= 3 ? "medium" : "low");
      const tr = el("tr", null);
      tr.appendChild(el("td", null, row.area));
      tr.appendChild(el("td", "adm-td-wrap", row.objective || ""));
      tr.appendChild(el("td", "adm-td-wrap", row.question || ""));
      tr.appendChild(el("td", "adm-td-wrap", row.criteria || ""));
      const riskTd = el("td", null); riskTd.appendChild(el("span", `adm-risk adm-risk-${risk}`, risk));
      tr.appendChild(riskTd);
      tr.appendChild(el("td", "adm-td-wrap", row.limitations || ""));
      const srcTd = el("td", null);
      (row.criteria_refs || []).forEach((ref) => srcTd.appendChild(_admSourceLink(ref, docId)));
      tr.appendChild(srcTd);

      const moreTd = el("td", null);
      const hasMore = row.info_required || row.risk_rationale || (row.frs_evidence || []).length;
      if (hasMore) {
        const details = el("details", null);
        details.appendChild(el("summary", null, "More"));
        const body = el("div", "detail-body");
        if (row.info_required) { body.appendChild(el("div", "adm-label", "Info required")); body.appendChild(el("p", null, row.info_required)); }
        if (row.risk_rationale) { body.appendChild(el("div", "adm-label", "Risk rationale")); body.appendChild(el("p", null, row.risk_rationale)); }
        if ((row.frs_evidence || []).length) {
          body.appendChild(el("div", "adm-label", "Source evidence (quoted from the uploaded document)"));
          row.frs_evidence.forEach((e) => body.appendChild(el("blockquote", "adm-quote", `p.${e.page ?? "?"} — “${e.quote}”`)));
        }
        details.appendChild(body);
        moreTd.appendChild(details);
      }
      tr.appendChild(moreTd);

      if (isAdmin) {
        const actionsTd = el("td", null);
        const areaRegen = el("button", "adm-area-regenerate", "Regenerate");
        areaRegen.type = "button";
        areaRegen.addEventListener("click", () => _generateAdm(docId, row.area));
        actionsTd.appendChild(areaRegen);
        const edit = el("button", "adm-area-regenerate", "Edit");
        edit.type = "button";
        edit.addEventListener("click", async () => {
          const value = window.prompt("Edit objective", row.objective || "");
          if (value === null) return;
          const resp = await fetch(`/api/live/${encodeURIComponent(docId)}/adm/rows/${row.id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ objective: value }) });
          if (resp.ok) openAdmPanel(docId, liveDocs[docId]?.filename || "Live document");
        });
        actionsTd.appendChild(edit);
        tr.appendChild(actionsTd);
      }
      mBody.appendChild(tr);
    });
    matrixTable.appendChild(mBody);
    matrixWrap.appendChild(matrixTable);
    container.appendChild(matrixWrap);
  }

  const allTestCases = rows.flatMap((row) => (row.test_cases || []).map((tc) => ({ ...tc, _area: row.area })));
  if (allTestCases.length) {
    container.appendChild(el("h3", null, "Test Cases"));
    const testWrap = el("div", "adm-table-wrap");
    const testTable = el("table", "adm-table");
    const tHead = el("tr", null);
    ["Test ID", "Area", "Objective", "Requirements", "Technique", "Expected Result", "Grounding", "Sources", "More"]
      .concat(isAdmin ? ["Actions"] : [])
      .forEach((h) => tHead.appendChild(el("th", null, h)));
    const tThead = el("thead", null); tThead.appendChild(tHead);
    testTable.appendChild(tThead);
    const tBody = el("tbody", null);

    allTestCases.forEach((tc) => {
      const tr = el("tr", null);
      tr.appendChild(el("td", null, tc.test_id || ""));
      tr.appendChild(el("td", null, tc._area || ""));
      tr.appendChild(el("td", "adm-td-wrap", tc.objective || ""));
      tr.appendChild(el("td", null, (tc.requirement_ids || []).join(", ") || "none"));
      tr.appendChild(el("td", null, tc.technique || "unspecified"));
      tr.appendChild(el("td", "adm-td-wrap", tc.expected_result || ""));
      const ev = tc.evidence || [];
      tr.appendChild(el("td", ev.length ? "adm-evidence-ok" : "adm-evidence-inferred", ev.length ? "Source-backed" : "Model-inferred"));
      const srcTd = el("td", null);
      (tc.criteria_refs || []).forEach((ref) => srcTd.appendChild(_admSourceLink(ref, docId)));
      tr.appendChild(srcTd);

      const moreTd = el("td", null);
      if (tc.precondition || tc.test_data || (tc.steps || []).length || tc.evidence_to_collect || ev.length) {
        const details = el("details", null);
        details.appendChild(el("summary", null, "More"));
        const body = el("div", "detail-body");
        if (tc.precondition) { body.appendChild(el("div", "adm-label", "Precondition")); body.appendChild(el("p", null, tc.precondition)); }
        if (tc.test_data) { body.appendChild(el("div", "adm-label", "Test data")); body.appendChild(el("p", null, tc.test_data)); }
        if ((tc.steps || []).length) {
          body.appendChild(el("div", "adm-label", "Steps"));
          const ol = el("ol", null); tc.steps.forEach((s) => ol.appendChild(el("li", null, s))); body.appendChild(ol);
        }
        if (tc.evidence_to_collect) { body.appendChild(el("div", "adm-label", "Evidence to collect")); body.appendChild(el("p", null, tc.evidence_to_collect)); }
        if (ev.length) {
          body.appendChild(el("div", "adm-label", "Quoted from the uploaded document"));
          ev.forEach((e) => body.appendChild(el("blockquote", "adm-quote", `p.${e.page ?? "?"} — “${e.quote}”`)));
        }
        details.appendChild(body);
        moreTd.appendChild(details);
      }
      tr.appendChild(moreTd);

      if (isAdmin) {
        const actionsTd = el("td", null);
        const editTest = el("button", "adm-area-regenerate", "Edit");
        editTest.type = "button";
        editTest.addEventListener("click", async () => {
          const value = window.prompt("Edit expected result", tc.expected_result || "");
          if (value === null) return;
          const resp = await fetch(`/api/live/${encodeURIComponent(docId)}/adm/test-cases/${tc.id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ expected_result: value }) });
          if (resp.ok) openAdmPanel(docId, liveDocs[docId]?.filename || "Live document");
        });
        actionsTd.appendChild(editTest);
        tr.appendChild(actionsTd);
      }
      tBody.appendChild(tr);
    });
    testTable.appendChild(tBody);
    testWrap.appendChild(testTable);
    container.appendChild(testWrap);
  }

  if (!rows.length && !allTestCases.length) {
    container.appendChild(el("p", null, "No ADM rows generated yet."));
  }
}

function _showAdmMatrixPreview(docId, adm) {
  const body = _openInsightModal("ADM matrix preview");
  body.innerHTML = "";
  _buildAdmTables(body, docId, adm);
}

async function _showAdmVersionDiff(docId) {
  const resp = await fetch(`/api/live/${encodeURIComponent(docId)}/requirement-diff`);
  const data = await resp.json();
  const section = el("section", "adm-area");
  section.appendChild(el("h3", null, "Requirement changes"));
  (data.diffs || []).forEach((d) => {
    const item = el("div", "adm-gap");
    item.appendChild(el("strong", null, `${d.change_type}: ${d.requirement_id}`));
    item.appendChild(el("p", null, d.current_text || d.previous_text || ""));
    section.appendChild(item);
  });
  if (!(data.diffs || []).length) section.appendChild(el("p", null, "No prior-version differences recorded."));
  admPanelBody.prepend(section);
}

async function _showInterfaceFindings(docId) {
  const resp = await fetch(`/api/live/${encodeURIComponent(docId)}/interfaces`);
  const data = await resp.json();
  const section = el("section", "adm-area");
  section.appendChild(el("h3", null, "Diagram-derived interfaces"));
  (data.findings || []).forEach((f) => {
    section.appendChild(el("strong", null, f.interface_name));
    section.appendChild(el("p", null, `${f.data_flow || ""} ${f.trust_boundary ? `Boundary: ${f.trust_boundary}` : ""}`));
    if (f.source_page) section.appendChild(_admSourceLink({ doc_id: docId, page: f.source_page }, docId));
  });
  if (!(data.findings || []).length) section.appendChild(el("p", null, "No diagram-derived interfaces were found."));
  admPanelBody.prepend(section);
}

// ── Executive summary + traceability views (read-only, from /summary and /trace) ──
function _openInsightModal(title) {
  let modal = document.getElementById("insightModal");
  if (!modal) {
    modal = el("div", "insight-modal");
    modal.id = "insightModal";
    document.body.appendChild(modal);
  }
  modal.innerHTML = "";
  const bar = el("div", "insight-bar");
  bar.appendChild(el("h2", null, title));
  const actions = el("div", "insight-actions");
  const print = el("button", null, "Print / Save as PDF"); print.type = "button";
  print.addEventListener("click", () => window.print());
  const close = el("button", null, "Close"); close.type = "button";
  close.addEventListener("click", () => modal.classList.remove("open"));
  actions.append(print, close);
  bar.appendChild(actions);
  const body = el("div", "insight-body");
  body.appendChild(el("div", "adm-loading", "Loading…"));
  modal.append(bar, body);
  modal.classList.add("open");
  return body;
}

async function _fetchInsight(docId, kind) {
  const resp = await fetch(`/api/live/${encodeURIComponent(docId)}/${kind}`);
  const data = await resp.json();
  if (!resp.ok || !data.ok) throw new Error(data.error || `could not load ${kind}`);
  return data;
}

function _kpi(label, value, sub) {
  const card = el("div", "insight-kpi");
  card.appendChild(el("div", "insight-kpi-label", label));
  card.appendChild(el("div", "insight-kpi-value", value));
  if (sub) card.appendChild(el("div", "insight-kpi-sub", sub));
  return card;
}

async function _showExecutiveSummary(docId) {
  const body = _openInsightModal("Executive summary");
  try {
    const s = await _fetchInsight(docId, "summary");
    body.innerHTML = "";
    const d = s.document, h = s.headline;
    const head = el("section", "insight-section");
    head.appendChild(el("h3", null, `${d.system || d.filename}${d.version ? ` v${d.version}` : ""}`));
    head.appendChild(el("p", "insight-muted", `${d.type || "Document"} · ${d.filename} · ${d.pages || "?"} pages · generated ${new Date(s.generated_at).toLocaleString()}`));
    if (d.summary) head.appendChild(el("p", null, d.summary));
    body.appendChild(head);

    const kpis = el("div", "insight-kpis");
    kpis.append(
      _kpi("Audit areas", String(h.audit_areas)),
      _kpi("Requirements covered by tests", h.coverage_pct === null ? "n/a" : `${h.coverage_pct}%`, `${h.requirements_covered} of ${h.requirements_total}`),
      _kpi("Tests quoted from the document", h.source_backed_pct === null ? "n/a" : `${h.source_backed_pct}%`, `${h.tests_source_backed} of ${h.tests_total}`),
      _kpi("Control domains the spec is silent on", String(h.silent_domains)),
    );
    body.appendChild(kpis);

    const pri = el("section", "insight-section");
    pri.appendChild(el("h3", null, "Where to focus first"));
    pri.appendChild(el("p", "insight-muted", "Ranked by evidence: silence, untested requirements, tests without a quote from the document, and missing standards citations."));
    s.priorities.forEach((p) => {
      const row = el("div", "insight-pri");
      const top = el("div", "insight-pri-top");
      top.appendChild(el("strong", null, p.area));
      top.appendChild(el("span", `insight-band insight-band-${p.band}`, `${p.band} · ${p.priority}`));
      row.appendChild(top);
      const track = el("div", "insight-bar-track");
      const fill = el("div", `insight-bar-fill insight-band-${p.band}`);
      fill.style.width = `${Math.max(p.priority, 2)}%`;
      track.appendChild(fill);
      row.appendChild(track);
      const ul = el("ul", "insight-drivers");
      p.drivers.forEach((t) => ul.appendChild(el("li", null, t)));
      row.appendChild(ul);
      pri.appendChild(row);
    });
    body.appendChild(pri);

    if (s.silent_domains.length) {
      const sil = el("section", "insight-section");
      sil.appendChild(el("h3", null, "What the spec does not say"));
      s.silent_domains.forEach((x) => {
        const card = el("div", "insight-card");
        card.appendChild(el("strong", null, x.domain));
        card.appendChild(el("p", null, x.expectation || ""));
        if (x.citations.length) card.appendChild(el("p", "insight-muted", `Standards on this topic: ${x.citations.map((c) => c.title).join("; ")}`));
        sil.appendChild(card);
      });
      body.appendChild(sil);
    }

    const unc = s.uncovered_requirements;
    if (unc.total) {
      const sec = el("section", "insight-section");
      sec.appendChild(el("h3", null, `Requirements with no test (${unc.total})`));
      unc.examples.forEach((r) => sec.appendChild(el("p", "insight-req", `${r.id}${r.page ? ` (p.${r.page})` : ""} — ${r.text}`)));
      if (unc.total > unc.examples.length) sec.appendChild(el("p", "insight-muted", `…and ${unc.total - unc.examples.length} more (see the Traceability view).`));
      body.appendChild(sec);
    }

    const q = s.data_quality;
    const flagged = Object.keys(q.flagged_pages);
    const qs = el("section", "insight-section");
    qs.appendChild(el("h3", null, "Data quality"));
    qs.appendChild(el("p", null, `${q.pages || "?"} pages read · ${q.tables} tables captured with structure · ${q.figures_described} of ${q.figures} figures described` +
      (flagged.length ? ` · ${flagged.length} pages flagged for scan quality (${flagged.slice(0, 8).join(", ")}${flagged.length > 8 ? "…" : ""})` : "")));
    body.appendChild(qs);

    const cav = el("section", "insight-section insight-caveats");
    cav.appendChild(el("h3", null, "How to read this"));
    const ul = el("ul");
    s.caveats.forEach((c) => ul.appendChild(el("li", null, c)));
    cav.appendChild(ul);
    body.appendChild(cav);
  } catch (err) {
    body.innerHTML = "";
    body.appendChild(el("div", "adm-loading", err.message));
  }
}

const _SVG = "http://www.w3.org/2000/svg";
function _svg(tag, attrs = {}, text) {
  const node = document.createElementNS(_SVG, tag);
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  if (text !== undefined) node.textContent = text;
  return node;
}

async function _showTraceability(docId) {
  const body = _openInsightModal("Traceability: requirement → test → standard");
  try {
    const t = await _fetchInsight(docId, "trace");
    body.innerHTML = "";
    const firstTest = new Map();
    t.tests.forEach((x, i) => firstTest.set(x.id, i));
    const reqFirst = new Map();
    t.edges.filter((e) => e.kind === "req-test").forEach((e) => {
      const i = firstTest.get(e.to);
      if (!reqFirst.has(e.from) || i < reqFirst.get(e.from)) reqFirst.set(e.from, i);
    });
    const stdFirst = new Map();
    t.edges.filter((e) => e.kind === "test-standard").forEach((e) => {
      const i = firstTest.get(e.from);
      if (!stdFirst.has(e.to) || i < stdFirst.get(e.to)) stdFirst.set(e.to, i);
    });
    const reqs = [...t.requirements].sort((a, b) => (reqFirst.get(a.id) ?? 999) - (reqFirst.get(b.id) ?? 999));
    const stds = [...t.standards].sort((a, b) => (stdFirst.get(a.id) ?? 999) - (stdFirst.get(b.id) ?? 999));

    const ROW = 24, W = 1100, PAD = 30;
    const X = { req: 10, test: 400, std: 790 }, NW = 300;
    const H = Math.max(reqs.length, t.tests.length, stds.length) * ROW + PAD * 2;
    const svg = _svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "trace-svg" });
    [["Requirements", X.req], ["Test cases", X.test], ["Standards cited", X.std]].forEach(([label, x]) => svg.appendChild(_svg("text", { x, y: 16, class: "trace-col" }, label)));

    const pos = new Map();
    const nodes = [];
    const place = (items, kind, x) => items.forEach((item, i) => {
      const y = PAD + i * ROW;
      pos.set(item.id, { x, y: y + ROW / 2 - 2 });
      nodes.push({ item, kind, x, y });
    });
    place(reqs, "req", X.req); place(t.tests, "test", X.test); place(stds, "std", X.std);

    const edgeEls = [];
    t.edges.forEach((e) => {
      const a = pos.get(e.from), b = pos.get(e.to);
      if (!a || !b) return;
      const x1 = a.x + NW, x2 = b.x, mid = (x1 + x2) / 2;
      const path = _svg("path", { d: `M${x1},${a.y} C${mid},${a.y} ${mid},${b.y} ${x2},${b.y}`, class: "trace-edge" });
      svg.appendChild(path);
      edgeEls.push({ path, e });
    });

    const detail = el("div", "insight-card trace-detail");
    detail.appendChild(el("p", "insight-muted", "Hover a node to see its links. Click for details."));
    const clip = (s, n) => (s && s.length > n ? `${s.slice(0, n - 1)}…` : s || "");

    // Adjacency by id, built once -- lets hovering a node highlight BOTH
    // its connecting lines (edgeEls, as before) AND the boxes at the other
    // end of each line (nodeEls, new). Previously only the thin connector
    // lines recolored on hover; the boxes themselves never changed, so the
    // "highlight" was barely visible against --accent/--accent-2 (both
    // muted warm hues close to each other) on a 1px line.
    const adj = new Map();
    t.edges.forEach((e) => {
      if (!adj.has(e.from)) adj.set(e.from, new Set());
      if (!adj.has(e.to)) adj.set(e.to, new Set());
      adj.get(e.from).add(e.to);
      adj.get(e.to).add(e.from);
    });
    const nodeEls = new Map();
    const highlight = (id) => {
      edgeEls.forEach(({ path, e }) => path.classList.toggle("on", id !== null && (e.from === id || e.to === id)));
      const connected = id !== null ? (adj.get(id) || new Set()) : null;
      nodeEls.forEach((g, nid) => g.classList.toggle("on", id !== null && (nid === id || connected.has(nid))));
    };

    nodes.forEach(({ item, kind, x, y }) => {
      const g = _svg("g", { class: `trace-node trace-${kind}` });
      const bad = kind === "req" ? !item.covered : kind === "test" ? item.grounding !== "source-backed" : false;
      g.appendChild(_svg("rect", { x, y, width: NW, height: ROW - 4, rx: 4, class: `trace-box${bad ? " trace-bad" : ""}${kind === "test" && bad ? " trace-dashed" : ""}` }));
      const label = kind === "std" ? item.title : kind === "req" ? `${item.id}  ${item.text}` : `${item.id}  ${item.objective || ""}`;
      g.appendChild(_svg("text", { x: x + 8, y: y + 14, class: "trace-label" }, clip(label, 46)));
      nodeEls.set(item.id, g);
      g.addEventListener("mouseenter", () => highlight(item.id));
      g.addEventListener("mouseleave", () => highlight(null));
      g.addEventListener("click", () => {
        detail.innerHTML = "";
        if (kind === "req") {
          detail.appendChild(el("strong", null, `${item.id}${item.module ? ` · ${item.module}` : ""}`));
          detail.appendChild(el("p", null, item.text));
          detail.appendChild(el("p", "insight-muted", item.covered ? "Covered by at least one test." : "No test covers this requirement."));
          if (item.page) detail.appendChild(_admSourceLink({ doc_id: docId, page: item.page }, docId));
        } else if (kind === "test") {
          detail.appendChild(el("strong", null, `${item.id} · ${item.area}`));
          detail.appendChild(el("p", null, item.objective || ""));
          detail.appendChild(el("p", `adm-evidence ${item.grounding === "source-backed" ? "adm-evidence-ok" : "adm-evidence-inferred"}`, item.grounding === "source-backed" ? "Source-backed" : "Model-inferred: no matching quote in the uploaded document"));
          item.evidence.forEach((ev) => detail.appendChild(el("blockquote", "adm-quote", `p.${ev.page ?? "?"} — “${ev.quote}”`)));
        } else {
          detail.appendChild(el("strong", null, item.title));
          detail.appendChild(_admSourceLink({ doc_id: item.doc_id, doc_title: item.title, page: item.page }, docId));
        }
      });
      svg.appendChild(g);
    });

    const legend = el("p", "insight-muted", "Red = requirement with no test, or a test with no quote from the document (dashed). Lines show verified links only.");
    body.append(legend, svg, detail);
  } catch (err) {
    body.innerHTML = "";
    body.appendChild(el("div", "adm-loading", err.message));
  }
}

async function _generateAdm(docId, area = null) {
  admPanelBody.innerHTML = `<div class="adm-loading">Generating ${area ? `the ${area} area` : "the ADM"}…</div>`;
  try {
    const resp = await fetch(`/api/live/${encodeURIComponent(docId)}/adm/generate`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: currentSessionId, ...(area ? { area } : {}) }),
    });
    const data = await resp.json();
    if (!data.ok) throw new Error(data.error || "ADM generation failed");
    _renderAdmPanel(docId, data, data.requirements || []);
  } catch (err) {
    admPanelBody.innerHTML = `<div class="adm-loading">${_escapeHtmlLive(err.message || "ADM generation failed")}</div>`;
  }
}

async function openAdmPanel(docId, title, generate = false) {
  admPanelTitle.textContent = `ADM · ${title || "Live document"}`;
  admPanel.classList.add("open");
  admPanelScrim.classList.add("open");
  admPanel.setAttribute("aria-hidden", "false");
  admPanelBody.innerHTML = `<div class="adm-loading">Loading persisted ADM…</div>`;
  try {
    const [admResp, reqResp] = await Promise.all([
      fetch(`/api/live/${encodeURIComponent(docId)}/adm`),
      fetch(`/api/live/${encodeURIComponent(docId)}/requirements`),
    ]);
    const data = await admResp.json();
    const reqData = await reqResp.json();
    if (!data.ok) throw new Error(data.error || "Could not load ADM");
    if (generate || !(data.rows || []).length) return _generateAdm(docId);
    _renderAdmPanel(docId, data, reqData.requirements || []);
  } catch (err) {
    admPanelBody.innerHTML = `<div class="adm-loading">${_escapeHtmlLive(err.message || "Could not load ADM")}</div>`;
  }
}

function closeAdmPanel() {
  admPanel.classList.remove("open"); admPanelScrim.classList.remove("open"); admPanel.setAttribute("aria-hidden", "true");
}
admPanelClose.addEventListener("click", closeAdmPanel);
admPanelScrim.addEventListener("click", closeAdmPanel);

// ── Upload + document chip row ─────────────────────────────────────────
// liveDocs: docId -> {filename, status, page_count} for the CURRENT chat.
// Cleared on New Chat / repopulated on selecting a past session (see
// startNewChat/selectSession below) -- a live document belongs to the
// conversation it was uploaded into, same scope chat_sessions itself has.
let liveDocs = {};
let liveDocPollTimer = null;

// Pipeline stage order exactly as ingestion/worker.py emits them via
// live_db.set_status -- see that module's STATUSES tuple. "queued" is the
// only one not driven by a set_status call from inside process_document
// (claim_next_queued sets it to "rendering" the instant a worker claims
// the row), so it's shown as the initial pending state, never "active".
const DOC_PROCESS_STEPS = [
  { key: "rendering", label: "Rendering pages" },
  { key: "converting", label: "Reading & extracting content" },
  { key: "describing", label: "Describing figures & diagrams" },
  { key: "embedding", label: "Indexing for search" },
  { key: "ready", label: "Ready" },
];

const LIVE_DOC_STATUS_LABEL = {
  queued: "queued…", rendering: "rendering…", converting: "reading…",
  describing: "describing figures…", embedding: "indexing…",
  ready: "ready", failed: "failed",
};

// Shared by both the chip's "×" and the Upload-tab card's "Remove" button.
async function deleteLiveDoc(docId) {
  try {
    await fetch(`/api/live/${encodeURIComponent(docId)}`, { method: "DELETE" });
  } catch (err) {
    /* best-effort */
  }
  delete liveDocs[docId];
  renderDocChips(); // also re-renders the Upload tab's list, see below
}

function renderDocChips() {
  liveDocChips.innerHTML = "";
  Object.entries(liveDocs).forEach(([docId, doc]) => {
    const chip = el("div", "live-doc-chip");
    chip.dataset.status = doc.status;
    chip.appendChild(el("span", "live-doc-chip-status"));
    chip.appendChild(el("span", "live-doc-chip-name", doc.filename));
    if (doc.status !== "ready") chip.title = LIVE_DOC_STATUS_LABEL[doc.status] || doc.status;
    chip.addEventListener("click", () => {
      if (doc.status === "ready") openLiveDocViewer(docId, doc.filename, 1);
    });
    if (doc.status === "ready") {
      const admBtn = el("button", "live-doc-chip-delete", "ADM");
      admBtn.type = "button";
      admBtn.title = "Open Audit Design Matrix";
      admBtn.addEventListener("click", (e) => { e.stopPropagation(); openAdmPanel(docId, doc.filename); });
      chip.appendChild(admBtn);
    }
    const del = el("button", "live-doc-chip-delete", "×");
    del.type = "button";
    del.title = "Remove this document";
    del.addEventListener("click", (e) => { e.stopPropagation(); deleteLiveDoc(docId); });
    chip.appendChild(del);
    liveDocChips.appendChild(chip);
  });
  renderUploadDocList();
}

// The Upload tab's own fuller view of the exact same liveDocs state --
// same data as renderDocChips above, richer cards (status label spelled
// out, page count, View/ADM/Remove as real labeled buttons instead of a
// tiny "×") since this view has the room for it.
function renderUploadDocList() {
  if (!uploadDocList) return;

  // Once at least one document in this session is actually ready to
  // query, the dropzone has done its job -- swap it for a composer so
  // asking a question is the obvious next action instead of competing
  // with a big "drop a file here" box for the same space.
  const hasReadyDoc = Object.values(liveDocs).some((d) => d.status === "ready");
  uploadDropzone.hidden = hasReadyDoc;
  uploadComposer.hidden = !hasReadyDoc;

  uploadDocList.innerHTML = "";
  const entries = Object.entries(liveDocs);
  if (!entries.length) {
    uploadDocList.appendChild(el("div", "upload-doc-list-empty", "No documents uploaded to this chat yet."));
    return;
  }
  entries.forEach(([docId, doc]) => {
    const card = el("div", "upload-doc-card");
    card.dataset.status = doc.status;

    const icon = el("div", "upload-doc-card-icon", "\u{1F4C4}");
    card.appendChild(icon);

    const main = el("div", "upload-doc-card-main");
    main.appendChild(el("div", "upload-doc-card-name", doc.filename));
    const meta = el("div", "upload-doc-card-meta");
    meta.appendChild(el("span", "upload-doc-card-status-dot"));
    meta.appendChild(el("span", null, LIVE_DOC_STATUS_LABEL[doc.status] || doc.status));
    if (doc.page_count) meta.appendChild(el("span", null, `· ${doc.page_count} page${doc.page_count === 1 ? "" : "s"}`));
    main.appendChild(meta);

    // Mid-pipeline only (not ready/failed/queued-with-nothing-started
    // yet) -- a compact horizontal version of the chat-log upload card's
    // own step icons (spinning active step, a checkmark that pops in on
    // completion, a connector that fills as it goes), not just a flat
    // progress bar with none of that personality. "ready" itself is
    // excluded from the row -- it's the terminal state the whole card
    // already communicates once reached, not a step to watch happen.
    const pipelineStages = DOC_PROCESS_STEPS.filter((s) => s.key !== "ready");
    if (doc.status !== "ready" && doc.status !== "failed") {
      const stageIdx = pipelineStages.findIndex((s) => s.key === doc.status);
      const stepsRow = el("div", "upload-doc-card-steps");
      pipelineStages.forEach((stage, i) => {
        if (i > 0) stepsRow.appendChild(el("span", "upload-step-line"));
        const cls = i < stageIdx ? "done" : i === stageIdx ? "active" : "";
        const icon = el("span", `upload-step-icon${cls ? " " + cls : ""}`);
        icon.title = stage.label;
        stepsRow.appendChild(icon);
      });
      main.appendChild(stepsRow);
    }

    card.appendChild(main);

    const actions = el("div", "upload-doc-card-actions");
    if (doc.status === "ready") {
      const viewBtn = el("button", null, "View");
      viewBtn.type = "button";
      viewBtn.addEventListener("click", () => openLiveDocViewer(docId, doc.filename, 1));
      actions.appendChild(viewBtn);

      const admBtn = el("button", null, "ADM");
      admBtn.type = "button";
      admBtn.title = "Open Audit Design Matrix";
      admBtn.addEventListener("click", () => openAdmPanel(docId, doc.filename));
      actions.appendChild(admBtn);
    }
    const delBtn = el("button", "danger", "Remove");
    delBtn.type = "button";
    delBtn.addEventListener("click", () => deleteLiveDoc(docId));
    actions.appendChild(delBtn);
    card.appendChild(actions);

    uploadDocList.appendChild(card);
  });
}

function _startLiveDocPolling() {
  if (liveDocPollTimer) return;
  liveDocPollTimer = setInterval(async () => {
    const pending = Object.entries(liveDocs).filter(([, d]) => d.status !== "ready" && d.status !== "failed");
    if (!pending.length) {
      clearInterval(liveDocPollTimer);
      liveDocPollTimer = null;
      return;
    }
    await Promise.all(pending.map(async ([docId]) => {
      try {
        const resp = await fetch(`/api/live/${encodeURIComponent(docId)}/status`);
        const data = await resp.json();
        if (data.ok && liveDocs[docId]) {
          liveDocs[docId].status = data.status;
          liveDocs[docId].status_detail = data.status_detail;
          liveDocs[docId].page_count = data.page_count;
          liveDocs[docId].quality = data.quality;
        }
      } catch (err) {
        /* leave last-known status, retry next tick */
      }
    }));
    renderDocChips();
  }, 3000);
}

async function loadLiveDocs(sessionId) {
  liveDocs = {};
  if (!sessionId) {
    renderDocChips();
    return;
  }
  try {
    const resp = await fetch(`/api/live/documents?session_id=${encodeURIComponent(sessionId)}`);
    const data = await resp.json();
    (data.documents || []).forEach((d) => {
      liveDocs[d.doc_id] = { filename: d.filename, status: d.status, page_count: d.page_count };
    });
  } catch (err) {
    /* live docs are a nice-to-have; a failed fetch just shows none */
  }
  renderDocChips();
  _startLiveDocPolling();
}

// Upload entry point -- the Upload tab's own dropzone (#uploadDropzoneInput
// / drag-and-drop) is the only place a file is picked now (the Query
// composer's own upload button was removed -- uploading always happens via
// the dedicated Upload tab). busyEl is whichever element should show the
// "uploading" visual feedback while this runs.
async function uploadFile(file, busyEl) {
  if (busyEl) busyEl.classList.add("uploading");
  const formData = new FormData();
  formData.append("file", file);
  if (currentSessionId) formData.append("session_id", String(currentSessionId));

  // If this is the very first thing in a brand-new chat (no message sent
  // yet), currentSessionId is still null here -- the server now creates a
  // real chat_sessions row for the upload itself in that case (mirrors
  // api_chat's own lazy session creation) and returns its id as
  // data.session_id, adopted below. This used to be a real, confirmed
  // gap: a document ingested with session_id=NULL became permanently
  // unreachable by search_live_chunks for any session, since every
  // live_* row (across TWO databases) is stamped with whatever
  // session_id existed at ingestion time and there was no single
  // "re-scope this document" operation to fix it after the fact.
  try {
    const resp = await fetch("/api/live/upload", { method: "POST", body: formData });
    const data = await resp.json();
    if (!data.ok) {
      alert(data.error || "Upload failed.");
      return;
    }
    if (!currentSessionId && data.session_id) {
      currentSessionId = data.session_id;
      markActiveSession(currentSessionId);
      loadSessions(); // so the new session shows up in the sidebar right away
    }
    liveDocs[data.doc_id] = { filename: file.name, status: data.status || "queued", page_count: null };
    renderDocChips();
    // Upload only ever happens from the Upload tab's own dropzone (see
    // below) -- its status belongs in that tab's own document list
    // (renderUploadDocList, kept live by the same polling loop via
    // renderDocChips), not injected into the separate Query chat log as a
    // fake assistant message. That injection used to happen here
    // unconditionally regardless of which tab triggered the upload --
    // confirmed live as a real leak: a document's ingestion status card
    // showed up inside an ordinary query conversation that never touched
    // it, a leftover from before the composer's own inline-upload button
    // was removed (see uploadDropzoneInput below -- the dropzone is the
    // only upload entry point left).
    _startLiveDocPolling();
  } catch (err) {
    alert("Upload failed — check your connection and try again.");
  } finally {
    if (busyEl) busyEl.classList.remove("uploading");
  }
}

// ── Upload tab: dropzone (click-to-browse + drag-and-drop) ────────────────
uploadDropzone.addEventListener("click", () => uploadDropzoneInput.click());
uploadDropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    uploadDropzoneInput.click();
  }
});
uploadDropzoneInput.addEventListener("change", () => {
  const file = uploadDropzoneInput.files[0];
  uploadDropzoneInput.value = "";
  if (file) uploadFile(file, uploadDropzone);
});
["dragenter", "dragover"].forEach((evt) => {
  uploadDropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    uploadDropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((evt) => {
  uploadDropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    uploadDropzone.classList.remove("dragover");
  });
});
uploadDropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) uploadFile(file, uploadDropzone);
});

// ── Query/Upload view switcher (sidebar nav rows, see index.html) ────────
// Both views share currentSessionId/liveDocs entirely -- this only toggles
// which DOM is visible, nothing about the underlying chat/session state.
function setActiveView(view) {
  const showUpload = view === "upload";
  chatShell.hidden = showUpload;
  uploadShell.hidden = !showUpload;
  viewTabQuery.classList.toggle("active", !showUpload);
  viewTabQuery.setAttribute("aria-selected", String(!showUpload));
  viewTabUpload.classList.toggle("active", showUpload);
  viewTabUpload.setAttribute("aria-selected", String(showUpload));
  if (showUpload) renderUploadDocList(); // pick up anything uploaded via the composer's own button while this view wasn't open
}

viewTabQuery.addEventListener("click", () => setActiveView("query"));
viewTabUpload.addEventListener("click", () => setActiveView("upload"));

// ── Health check (retrieval mode badge) ──────────────────────────────────
fetch("/api/health")
  .then((r) => r.json())
  .then((h) => {
    modeBadge.textContent = `mode: ${h.retrieval_mode}`;
  })
  .catch(() => {
    modeBadge.textContent = "mode: unknown";
  });

// ── Who's signed in (AuthMiddleware already guarantees a valid session by
// the time this page renders at all -- a stale/missing cookie gets 302'd
// to /login server-side before index.html is even served -- so this call
// is just for display, not itself a gate). Shows the admin link only for
// an actual admin, same rule server.py's AuthMiddleware/admin_page enforce
// server-side (this is a convenience hide, not the real access control). ──
// Gates the Decision log/Sources/Token & timing panels in
// renderAssistantMessage below -- ordinary users just see the answer;
// admins keep the full technical breakdown. Same role check adminLink's
// own visibility already uses.
let isAdmin = false;

fetch("/api/me")
  .then((r) => r.json())
  .then((d) => {
    if (!d.ok) return;
    userBadge.textContent = d.user.username;
    userAvatar.textContent = d.user.username.slice(0, 1);
    if (d.user.role === "admin") {
      adminLink.hidden = false;
      isAdmin = true;
    }
  })
  .catch(() => {});

// ── Account menu (mode/admin/logout dropdown, see index.html/style.css) ──
function closeUserMenu() {
  userMenuPanel.hidden = true;
  userMenuToggle.setAttribute("aria-expanded", "false");
}

userMenuToggle.addEventListener("click", (e) => {
  e.stopPropagation();
  const isOpen = !userMenuPanel.hidden;
  if (isOpen) {
    closeUserMenu();
  } else {
    userMenuPanel.hidden = false;
    userMenuToggle.setAttribute("aria-expanded", "true");
  }
});

// Closing on any outside click (rather than only an explicit close
// button) is what makes this read as a real dropdown menu instead of a
// panel that has to be dismissed deliberately -- the same behavior every
// native OS/app account menu has.
document.addEventListener("click", (e) => {
  if (!userMenuPanel.hidden && !e.target.closest(".user-menu")) closeUserMenu();
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !userMenuPanel.hidden) closeUserMenu();
});

logoutBtn.addEventListener("click", async () => {
  try {
    await fetch("/api/logout", { method: "POST" });
  } finally {
    window.location.href = "/login";
  }
});

// ── Retrieval mode switch: key_summary <-> full_content, live, no restart ──
// (see config.RAGCORE_RETRIEVAL_MODE / server.py's api_set_mode -- mutates the
// shared config module attribute ragcore_tools.search_chunks reads per call)
modeBadge.addEventListener("click", async () => {
  const current = modeBadge.textContent.replace("mode: ", "").trim();
  const next = current === "key_summary" ? "full_content" : "key_summary";
  modeBadge.disabled = true;
  modeBadge.textContent = "mode: switching…";
  try {
    const resp = await fetch("/api/mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: next }),
    });
    const data = await resp.json();
    modeBadge.textContent = `mode: ${data.ok ? data.mode : current}`;
  } catch (err) {
    modeBadge.textContent = `mode: ${current}`;
  } finally {
    modeBadge.disabled = false;
  }
});

// ── Auto-grow textarea ───────────────────────────────────────────────────
// scrollHeight never includes the element's own border, but this textarea
// is box-sizing: border-box (global reset, style.css) -- so setting
// style.height straight to scrollHeight undershoots the real content
// height by the border width and forces a permanent 1-2px scrollbar even
// when the text visibly fits. Add the border back in.
function _autoGrowQueryInput() {
  queryInput.style.height = "auto";
  const cs = getComputedStyle(queryInput);
  const border = parseFloat(cs.borderTopWidth) + parseFloat(cs.borderBottomWidth);
  queryInput.style.height = Math.min(queryInput.scrollHeight + border, 160) + "px";
}

queryInput.addEventListener("input", _autoGrowQueryInput);

queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    composer.requestSubmit();
  }
});

function clearEmptyState() {
  const empty = chatLog.querySelector(".empty-state");
  if (empty) empty.remove();
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// ── Minimal markdown rendering for the assistant's answer ────────────────
// The synthesizer writes plain-ish text but LLMs reliably reach for
// **bold**, "* "/"- " bullet lists, and GitHub-flavored pipe tables
// regardless of prompt instructions -- confirmed live (both the
// "*   **Functionality Gaps:**" bullet case and a real
// "| Country | ... |\n|:---|...|\n| Sweden | ... |" table, asked for
// explicitly and returned as literal text instead of a real table before
// this). Answer text used to go through el()'s textContent, so all of that
// rendered as literal characters instead of formatting. This renders ONLY
// bold, lists, and pipe tables (nothing that opens up arbitrary HTML) and
// escapes everything else first, so LLM output can never inject markup even
// though it ends up as innerHTML.
function _escapeHtml(s) {
  return (s || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function _isTableRow(line) {
  return /^\|.*\|$/.test(line);
}

// A GFM separator row looks like |:---|:---:|---:| -- pipes, dashes,
// colons, whitespace only, and at least one dash so a row of just "| |"
// (a legitimately empty data row) doesn't get mistaken for one.
function _isTableSeparatorRow(line) {
  return /^\|[\s:|-]+\|$/.test(line) && line.includes("-");
}

function _splitTableRow(line) {
  return line.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
}

// Turns a bare numeric citation the synthesizer writes ("[3]", referencing
// that source's own citation_index -- see _SYNTHESIZER_PROMPT's CITATIONS
// section and ragcore_pipeline._assign_citation_indices) into a small
// clickable chip instead of leaving it as plain bracketed text. The chip
// itself does nothing on its own -- renderAssistantMessage wires one
// delegated click listener per bubble (see below) that resolves data-cite
// against that turn's own data.sources by citation_index and opens the
// existing source-preview panel, the same one a Sources-panel row already
// opens (see buildSourcesPanel/openDocViewer) -- this is a second entry
// point into that same panel, not a separate feature.
// sources (that turn's data.sources) is optional -- when given, each chip
// gets a title attribute naming its actual source document, so hovering a
// bare "[3]" tells you what it's citing without having to click through.
function _escapeAttr(s) {
  return String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// The model still writes a bare [N] (see _SYNTHESIZER_PROMPT's CITATIONS
// section) -- kept deliberately unchanged, since asking it to write the
// document name/metadata itself directly into the answer text is exactly
// what the OLD citation format did and it kept coming out garbled (null
// fields, malformed brackets) -- the number is what resolves reliably.
// This only changes what that number is DISPLAYED as: the actual document
// name (+ page, where known) instead of a bare digit, pulled from that
// turn's own data.sources by citation_index, same trusted source the
// click-through already uses. Full name + page still shown on hover, in
// case the visible label got truncated for length.
function _citationChipLabel(source) {
  const name = _sourceDisplayName(source);
  const short = name.length > 28 ? `${name.slice(0, 27)}…` : name;
  return source.page ? `${short} · p.${source.page}` : short;
}
function _citationChipTitle(source) {
  const name = _sourceDisplayName(source);
  return source.page ? `${name} — p.${source.page}` : name;
}

function _linkifyCitations(html, sources) {
  const byIndex = new Map((sources || []).map((s) => [s.citation_index, s]));
  return html.replace(/\[(\d{1,3})\]/g, (_m, n) => {
    const source = byIndex.get(Number(n));
    const label = source ? _citationChipLabel(source) : n;
    const titleAttr = source ? ` title="${_escapeAttr(_citationChipTitle(source))}"` : "";
    return `<button type="button" class="citation-chip" data-cite="${n}"${titleAttr}>${_escapeAttr(label)}</button>`;
  });
}

// Pulls $$...$$ (display) and $...$ (inline) LaTeX out of the raw answer
// text, renders each with KaTeX, and swaps it for a placeholder token that
// survives the rest of the markdown pipeline untouched (no &, <, >, |, or
// whitespace in it, so escaping/table-splitting/line-trimming below never
// touch it) -- the real rendered HTML is spliced back in as the very last
// step, after everything else has already been built. Doing this BEFORE
// _escapeHtml, not after, is what lets math source containing < / > / &
// (e.g. "$a < b$", "$x \\& y$") render correctly instead of being escaped
// into literal entities first.
//
// Inline math requires an actual math signal (\command, ^, or _) inside
// the delimiters, not just "starts and ends with $" -- plain currency
// amounts ("$10,000 and $20,000 respectively"), routine in audit-report
// text, would otherwise be swallowed as bogus inline math constantly.
let _katexTokenSeq = 0;
function _extractLatex(text) {
  const blocks = new Map();
  if (typeof window === "undefined" || !window.katex) return { text, blocks };
  const stash = (html) => {
    const token = `\u0000KATEX${_katexTokenSeq++}\u0000`;
    blocks.set(token, html);
    return token;
  };
  const renderSafe = (src, displayMode) => {
    try {
      return window.katex.renderToString(src, { throwOnError: false, displayMode });
    } catch (e) {
      return null;
    }
  };

  let out = text.replace(/\$\$([\s\S]+?)\$\$/g, (m, src) => {
    const html = renderSafe(src.trim(), true);
    return html ? stash(html) : m;
  });
  out = out.replace(/\$([^\s$][^$\n]*?[^\s$]|[^\s$])\$/g, (m, src) => {
    if (!/[\\^_]/.test(src)) return m; // no real math signal -- almost certainly currency, leave as plain text
    const html = renderSafe(src.trim(), false);
    return html ? stash(html) : m;
  });
  return { text: out, blocks };
}

function renderAnswerMarkdown(text, sources) {
  const { text: withLatex, blocks: katexBlocks } = _extractLatex(text);
  text = withLatex;
  // The model routinely writes a literal "<br>" INSIDE a markdown table
  // cell to force a line break there (there's no other way to do that in
  // GFM-style tables, and it's a common, reasonable habit) -- _escapeHtml
  // above turns that into the harmless-looking text "&lt;br&gt;", which
  // then rendered as literal visible text "<br>" instead of an actual line
  // break, since nothing downstream ever re-interpreted it. This
  // re-converts ONLY that exact escaped sequence back into a real <br> tag
  // -- safe (not a reopened injection hole) because it's a fixed match
  // against already-escaped output, not raw model text: there is no way
  // for a real "<script>" or event-handler attribute to survive
  // _escapeHtml and then match this narrow pattern.
  const withBreaks = _escapeHtml(text).replace(/&lt;br\s*\/?&gt;/gi, "<br>");
  const withBold = _linkifyCitations(withBreaks.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>"), sources);
  const lines = withBold.split("\n").map((l) => l.trim());
  const parts = [];
  let listItems = [];
  let listTag = null; // "ul" | "ol"

  // A list item whose own text is JUST a bare year label ("2016", "2016:",
  // "**2016:**"->"2016:" once bold tags are stripped) is a group header the
  // model chose to express as a bullet, not a real peer item alongside the
  // dated entries that follow it. Splitting flushList's output on these
  // (instead of rendering every item as an equal flat <li>, which is what
  // produced a "2016:" bullet sitting at the exact same indentation as the
  // "27 January 2015: ..." bullet right under it -- misleadingly implying
  // that entry was also 2016) is what actually reconnects each item with
  // its real year instead of whichever heading happens to precede it.
  function _isYearLabel(itemHtml) {
    return /^(<strong>)?\d{4}:?(<\/strong>)?:?$/.test(itemHtml.trim());
  }

  // Groups a flat run of bullets that each self-report their own leading
  // year (e.g. "**2015 (June):** cancels a pilot...") into per-year
  // sections, entirely from text the model already wrote -- no LLM
  // involved in the grouping decision, so this can never reassign a date
  // to the wrong year the way asking the model to restructure its own
  // output did (see the synthesizer prompt's explicit note on that). Only
  // fires when EVERY item in the list has an extractable leading year --
  // a partial match means this isn't really a uniform dated list, so it's
  // left untouched rather than guessing.
  function _extractLeadingYear(itemHtml) {
    const m = itemHtml.match(/^<strong>\s*(\d{4})\s*(\([^)]*\))?\s*:?\s*<\/strong>\s*/);
    if (!m) return null;
    const rest = itemHtml.slice(m[0].length);
    const paren = m[2] ? `<strong>${m[2]}:</strong> ` : "";
    return { year: m[1], rest: paren + rest };
  }

  function _groupByLeadingYear(items) {
    const extracted = items.map(_extractLeadingYear);
    if (extracted.some((e) => !e)) return null; // not uniformly dated -- leave flat
    const groups = [];
    extracted.forEach((e) => {
      const last = groups[groups.length - 1];
      if (last && last.year === e.year) {
        last.items.push(e.rest);
      } else {
        groups.push({ year: e.year, items: [e.rest] });
      }
    });
    return groups;
  }

  function flushList() {
    if (!listItems.length) return;
    const yearGroups = listTag === "ul" ? _groupByLeadingYear(listItems) : null;
    if (yearGroups) {
      let html = "";
      yearGroups.forEach((g) => {
        html += `<div class="msg-group"><p class="msg-group-label">${g.year}</p>`;
        html += `<ul>${g.items.map((li) => `<li>${li}</li>`).join("")}</ul></div>`;
      });
      parts.push(html);
      listItems = [];
      listTag = null;
      return;
    }
    const hasYearLabels = listTag === "ul" && listItems.some(_isYearLabel);
    if (hasYearLabels) {
      let html = "";
      let current = null; // {label, items}
      const groups = [];
      let preamble = [];
      listItems.forEach((item) => {
        if (_isYearLabel(item)) {
          if (current) groups.push(current);
          current = { label: item.replace(/<\/?strong>/g, "").replace(/:$/, ""), items: [] };
        } else if (current) {
          current.items.push(item);
        } else {
          preamble.push(item); // items before any year label -- keep flat
        }
      });
      if (current) groups.push(current);
      if (preamble.length) html += `<ul>${preamble.map((li) => `<li>${li}</li>`).join("")}</ul>`;
      groups.forEach((g) => {
        html += `<div class="msg-group"><p class="msg-group-label">${g.label}</p>`;
        html += `<ul>${g.items.map((li) => `<li>${li}</li>`).join("")}</ul></div>`;
      });
      parts.push(html);
    } else {
      parts.push(`<${listTag}>${listItems.map((li) => `<li>${li}</li>`).join("")}</${listTag}>`);
    }
    listItems = [];
    listTag = null;
  }

  let i = 0;
  while (i < lines.length) {
    const line = lines[i];

    if (_isTableRow(line) && i + 1 < lines.length && _isTableSeparatorRow(lines[i + 1])) {
      flushList();
      const headerCells = _splitTableRow(line);
      const bodyRows = [];
      i += 2; // past the header row and the separator row
      while (i < lines.length && _isTableRow(lines[i])) {
        bodyRows.push(_splitTableRow(lines[i]));
        i += 1;
      }
      const thead = `<thead><tr>${headerCells.map((c) => `<th>${c}</th>`).join("")}</tr></thead>`;
      const tbody = `<tbody>${bodyRows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody>`;
      parts.push(`<div class="msg-table-wrap"><table>${thead}${tbody}</table></div>`);
      continue;
    }

    const bullet = line.match(/^[*-]\s+(.*)$/);
    const numbered = line.match(/^\d+[.)]\s+(.*)$/);
    // A bare year line (no bullet marker -- e.g. a lone "2016" or "2016:"
    // paragraph, seen just as often from this model as a bulleted
    // "- 2016:" -- see _isYearLabel/flushList above for that other form)
    // directly followed by bullet items reads as a group label for those
    // items. Wrapping label+list together (instead of letting them fall
    // through as an unrelated <p> then a same-indent <ul>, which is what
    // produced a flat, misleading list with no visual link to its own
    // heading) is what actually connects them on screen.
    const isGroupLabel = !bullet && !numbered && /^\d{4}:?$/.test(line)
      && i + 1 < lines.length && /^[*-]\s+/.test(lines[i + 1]);
    if (isGroupLabel) {
      flushList();
      parts.push(`<div class="msg-group"><p class="msg-group-label">${line}</p>`);
      let groupItems = [];
      i += 1;
      let nextBullet;
      while (i < lines.length && (nextBullet = lines[i].match(/^[*-]\s+(.*)$/))) {
        groupItems.push(nextBullet[1]);
        i += 1;
      }
      parts.push(`<ul>${groupItems.map((li) => `<li>${li}</li>`).join("")}</ul></div>`);
      continue;
    }
    if (bullet) {
      if (listTag !== "ul") flushList();
      listTag = "ul";
      listItems.push(bullet[1]);
    } else if (numbered) {
      if (listTag !== "ol") flushList();
      listTag = "ol";
      listItems.push(numbered[1]);
    } else {
      flushList();
      if (line) parts.push(`<p>${line}</p>`);
    }
    i += 1;
  }
  flushList();
  let html = parts.join("");
  if (katexBlocks.size) {
    katexBlocks.forEach((blockHtml, token) => { html = html.split(token).join(blockHtml); });
  }
  return html;
}

function addUserMessage(text) {
  clearEmptyState();
  const wrap = el("div", "msg msg-user");
  const bubble = el("div", "msg-bubble", text);
  wrap.appendChild(bubble);
  chatLog.appendChild(wrap);
  chatLog.scrollTop = chatLog.scrollHeight;
  return wrap;
}

// ── Live process trace (collapsed-by-default status accordion) ─────────
// Renders /api/chat/stream's SSE events into a live-updating summary as
// the pipeline actually runs, instead of one static spinner the whole
// 1-3 minutes a turn can take (see server.py's api_chat_stream docstring).
// By design this only ever surfaces the three high-level stages
// (understand/execute/synthesize) -- individual tool_start/tool_end
// events still arrive over the stream (a hook for later, and for anyone
// debugging via the browser console) but are deliberately NOT rendered
// here; that level of raw detail already lives in the post-answer
// "Decision log" panel (buildDecisionLog) for anyone who wants it.
// Replaced wholesale by renderAssistantMessage once the "done" event with
// the final answer arrives -- this is only ever the IN-PROGRESS view.

// Checklist rows (inside "Show details") use short, fixed, audit-process
// labels -- deliberately NOT the same wording as the live status line
// below (see TRACE_STAGE_SYNONYMS), so expanding the details never just
// repeats the headline text back at you.
const TRACE_STAGES = [
  { stage: "understand", label: "Scope the inquiry" },
  { stage: "execute", label: "Gather evidence" },
  { stage: "synthesize", label: "Report findings" },
];

// Live status line (always visible, not inside the dropdown) -- one
// phrase picked at random per stage transition, in audit-process
// vocabulary (STANDARDS's own planning / fieldwork / reporting phases)
// rather than generic "Understanding.../Searching.../Writing..." labels,
// so it reads like this tool's own domain instead of a generic chatbot.
const TRACE_STAGE_SYNONYMS = {
  understand: [
    "Scoping the inquiry…",
    "Defining audit objectives…",
    "Assessing the request…",
    "Planning the approach…",
  ],
  execute: [
    "Gathering evidence…",
    "Examining the corpus…",
    "Reviewing the audit trail…",
    "Collecting supporting documentation…",
  ],
  synthesize: [
    "Drafting the findings…",
    "Preparing the report…",
    "Compiling the conclusion…",
    "Finalizing the response…",
  ],
};

function pickTraceSynonym(stage, fallback) {
  const pool = TRACE_STAGE_SYNONYMS[stage];
  if (!pool || !pool.length) return fallback || stage;
  return pool[Math.floor(Math.random() * pool.length)];
}

function addLiveTraceMessage() {
  clearEmptyState();
  const wrap = el("div", "msg msg-assistant");
  const trace = el("div", "card live-trace");

  // Plain, always-visible status line -- NOT the <details> summary/toggle.
  // Updates live as each stage event arrives (see appendTraceStep). This
  // is the part that's always on screen; the breakdown below is opt-in.
  const status = el("div", "live-trace-status");
  status.appendChild(el("span", "spinner"));
  status.appendChild(el("span", "live-trace-summary-label", "Starting…"));
  trace.appendChild(status);

  // Separate, genuinely collapsed-by-default toggle for the 3-stage
  // breakdown -- its own <summary> says "Show details", not the live
  // status text, so expanding/collapsing it never depends on where the
  // status line happens to be in its own update cycle.
  const details = el("details", "live-trace-details");
  details.appendChild(el("summary", null, "Show details"));
  const body = el("div", "live-trace-stages");
  TRACE_STAGES.forEach(({ stage, label }) => {
    const row = el("div", "trace-stage trace-stage-pending");
    row.dataset.stage = stage;
    row.appendChild(el("span", "trace-stage-icon", "○"));
    row.appendChild(el("span", null, label));
    body.appendChild(row);
  });
  details.appendChild(body);
  trace.appendChild(details);

  wrap.appendChild(trace);
  chatLog.appendChild(wrap);
  chatLog.scrollTop = chatLog.scrollHeight;
  return wrap;
}

// evt is the parsed `data:` payload of one SSE message (a "stage",
// "tool_start", "tool_end", or "error" event -- see ragcore_callbacks.py).
// Only "stage" and "error" drive any visible UI change here; tool events
// are intentionally ignored (see the block comment above).
function appendTraceStep(traceEl, evt) {
  if (evt.type === "stage") {
    const summaryLabel = traceEl.querySelector(".live-trace-summary-label");
    if (summaryLabel) summaryLabel.textContent = pickTraceSynonym(evt.stage, evt.label);

    const idx = TRACE_STAGES.findIndex((s) => s.stage === evt.stage);
    traceEl.querySelectorAll(".trace-stage").forEach((row) => {
      const rowIdx = TRACE_STAGES.findIndex((s) => s.stage === row.dataset.stage);
      const icon = row.querySelector(".trace-stage-icon");
      if (rowIdx < idx) {
        row.className = "trace-stage trace-stage-done";
        icon.textContent = "✓";
      } else if (rowIdx === idx) {
        row.className = "trace-stage trace-stage-active";
        icon.textContent = "";
        icon.classList.add("spinner");
      } else {
        row.className = "trace-stage trace-stage-pending";
        icon.classList.remove("spinner");
        icon.textContent = "○";
      }
    });
    return;
  }

  if (evt.type === "error") {
    const summaryLabel = traceEl.querySelector(".live-trace-summary-label");
    if (summaryLabel) summaryLabel.textContent = "Something went wrong";
    traceEl.querySelector(".live-trace-status .spinner")?.classList.remove("spinner");
    const details = traceEl.querySelector(".live-trace-details");
    if (details) details.open = true;
    traceEl.querySelector(".live-trace-stages").appendChild(
      el("div", "trace-error", evt.message || "An error occurred")
    );
  }
}

// Minimal SSE parser over a fetch() ReadableStream -- native EventSource
// can't be used here since it's GET-only and this endpoint needs a POST
// body (the chat message/session_id). Yields {event, data} per message,
// same shape EventSource's own onmessage effectively gives you.
async function* sseEvents(resp) {
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) !== -1) {
      const rawEvent = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      let eventName = "message";
      const dataLines = [];
      rawEvent.split("\n").forEach((line) => {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      });
      if (dataLines.length) {
        yield { event: eventName, data: JSON.parse(dataLines.join("\n")) };
      }
    }
  }
}

function _isEmptyVal(v) {
  return (
    v === null ||
    v === undefined ||
    (typeof v === "string" && ["", "none", "null"].includes(v.trim().toLowerCase()))
  );
}

// The server already sends recursively-cleaned tool-call arguments (see
// server.py's _clean_dict), but this stays as a client-side safety net --
// a nested dict like plan_execution's norm_filters shouldn't ever surface
// its own unset "null"-string fields regardless of which layer cleans it.
function cleanDeep(v) {
  if (Array.isArray(v)) return v.map(cleanDeep);
  if (v !== null && typeof v === "object") {
    const out = {};
    Object.entries(v).forEach(([k, val]) => {
      if (!_isEmptyVal(val)) out[k] = cleanDeep(val);
    });
    return out;
  }
  return v;
}

function kvRow(key, val) {
  const row = el("div", "kv-row");
  row.appendChild(el("span", "kv-key", key));
  row.appendChild(el("span", "kv-val", String(val)));
  return row;
}

function buildDecisionLog(data) {
  const body = el("div", "detail-body");

  if (data.generated_queries && data.generated_queries.length) {
    body.appendChild(el("div", "section-label", "Query iterator"));
    data.generated_queries.forEach((q, i) => body.appendChild(kvRow(`${i + 1}.`, q)));
  }

  body.appendChild(el("div", "section-label", "Query type"));
  body.appendChild(kvRow("classified as", data.query_type || "—"));
  if (data.completeness_revised) {
    body.appendChild(kvRow("completeness pass", "revised -- first synthesis underused the retrieved evidence"));
  }

  const und = data.understanding || {};
  if (Object.keys(und).length) {
    body.appendChild(el("div", "section-label", "Understanding"));
    Object.entries(und).forEach(([k, v]) => {
      if (Array.isArray(v)) {
        // e.g. semantic_queries -- render as a numbered list, not raw
        // index keys (Object.entries on an array gives ["0", val],
        // ["1", val], ... which rendered as literal "0"/"1" kv-rows).
        v.forEach((item, i) => body.appendChild(kvRow(`${k} ${i + 1}`, item)));
      } else if (typeof v === "object" && v !== null) {
        Object.entries(v).forEach(([ek, ev]) => {
          if (!_isEmptyVal(ev)) body.appendChild(kvRow(`  ${ek}`, ev));
        });
      } else if (!_isEmptyVal(v)) {
        body.appendChild(kvRow(k, v));
      }
    });
  }

  // Always shown, even with nothing applied -- this section used to
  // disappear entirely when norm_filters was empty, which read as "did
  // filtering even run?" rather than "it ran and correctly found nothing
  // to filter on" (e.g. a query naming no country/doc_type/date/etc. at
  // all -- see ragcore_agents._UNDERSTANDER_PROMPT: normalize_filters is
  // only called when there's an entity worth checking in the first place).
  const filters = data.norm_filters || {};
  const filterEntries = Object.entries(filters).filter(([, v]) => !_isEmptyVal(v));
  body.appendChild(el("div", "section-label", "Filter normalization"));
  if (filterEntries.length) {
    filterEntries.forEach(([k, v]) => body.appendChild(kvRow(k, v)));
  } else {
    body.appendChild(el(
      "div",
      "kv-row kv-row-muted",
      "No metadata filters applied — searched the full corpus (no country/doc type/SAI/date/etc. named in the query)."
    ));
  }

  if (data.tool_calls && data.tool_calls.length) {
    body.appendChild(el("div", "section-label", "Tool calls"));
    data.tool_calls.forEach((call) => {
      const row = el("div", "tool-call");
      row.appendChild(el("span", `tool-status ${call.success ? "ok" : "fail"}`, call.success ? "✓" : "✗"));
      row.appendChild(el("span", "tool-name", call.tool));
      const cleanArgs = cleanDeep(call.arguments || {});
      const argsStr = Object.entries(cleanArgs)
        .filter(([, v]) => !_isEmptyVal(v) && !(typeof v === "object" && Object.keys(v).length === 0))
        .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
        .join("  ");
      if (argsStr) row.appendChild(el("span", "tool-args", argsStr));
      body.appendChild(row);
    });
  }

  const ev = data.evidence_summary || {};
  body.appendChild(el("div", "section-label", "Evidence"));
  body.appendChild(kvRow("chunks", ev.chunks ?? 0));
  body.appendChild(kvRow("assets", ev.assets ?? 0));
  if (ev.document_count !== null && ev.document_count !== undefined) {
    body.appendChild(kvRow("document_count", ev.document_count));
  }
  body.appendChild(kvRow("calculations", ev.calculations ?? 0));
  body.appendChild(kvRow("errors", ev.errors ?? 0));

  return body;
}

const STEP_LABELS = { understand: "① Understand", execute: "② Execute", synthesize: "③ Synthesize" };

function buildTokenPanel(ts) {
  const body = el("div", "detail-body");
  const ctx = ts.context_window || 65536;

  Object.entries(ts.steps || {}).forEach(([step, s]) => {
    const row = el("div", "token-step");
    row.appendChild(el("span", null, STEP_LABELS[step] || step));
    const track = el("div", "token-bar-track");
    const fill = el("div", "token-bar-fill");
    fill.style.width = `${Math.min(s.context_pct, 100)}%`;
    track.appendChild(fill);
    row.appendChild(track);
    row.appendChild(el("span", null, `${s.total_tokens.toLocaleString()} tok · ${s.elapsed_seconds}s`));
    body.appendChild(row);
  });

  const total = el("div", "token-total");
  total.appendChild(el("span", null, `Total: ${ts.total_tokens.toLocaleString()} tokens (${ts.total_prompt_tokens.toLocaleString()} prompt / ${ts.total_completion_tokens.toLocaleString()} completion)`));
  total.appendChild(el("span", null, `${ts.total_elapsed_seconds}s · ctx ${ctx.toLocaleString()}`));
  body.appendChild(total);

  return body;
}

function buildSourcesPanel(sources) {
  const body = el("div", "detail-body");
  if (!sources || !sources.length) {
    body.appendChild(el("div", "kv-row", "No chunks retrieved for this query."));
    return body;
  }
  sources.forEach((s) => {
    const openable = _sourceIsOpenable(s);
    const docTitleForPanel = _sourceDisplayName(s);
    // Opens the in-page preview panel (openDocViewer/openLiveDocViewer,
    // above) instead of navigating the tab away -- a plain div/button, not
    // an <a href>, since there's nowhere for the browser to navigate to
    // anymore.
    const row = el("div", "source-row" + (openable ? " source-row-clickable" : ""));
    if (openable) {
      row.setAttribute("role", "button");
      row.tabIndex = 0;
      row.title = s.page ? `Preview source document (page ${s.page})` : "Preview source document";
      row.addEventListener("click", () => _openSource(s));
      row.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          _openSource(s);
        }
      });
    }

    const idLine = el("div", "source-id");
    idLine.appendChild(el("span", "source-docid", docTitleForPanel));
    idLine.appendChild(el("span", "source-chunkid", `§${s.chunk_id}`));
    if (s.score !== null && s.score !== undefined) {
      idLine.appendChild(el("span", "source-score", `score ${s.score}`));
    }
    if (openable) {
      idLine.appendChild(el("span", "source-open-icon", "⧉"));
    }
    if (s.diverted_to_full_text) {
      idLine.appendChild(el("span", "source-badge", "diverted → full text"));
    } else if (s.has_key_summary === true) {
      idLine.appendChild(el("span", "source-badge source-badge-muted", "key-summary only"));
    }
    row.appendChild(idLine);

    if (s.country) row.appendChild(el("div", "source-meta", s.country));
    if (!_isEmptyVal(s.title)) row.appendChild(el("div", "source-title", s.title));
    if (!_isEmptyVal(s.content)) {
      row.appendChild(el("div", "source-excerpt", _truncateForDisplay(s.content, 500)));
    }

    body.appendChild(row);
  });
  return body;
}

// Head-truncation for a display-only excerpt -- the server sends the full
// content (see server.py _build_sources), this just keeps one long
// full-text-diverted source from dominating the Sources panel.
function _truncateForDisplay(text, maxChars) {
  const s = String(text);
  return s.length > maxChars ? s.slice(0, maxChars).trimEnd() + "…" : s;
}

function buildDetails(label, bodyNode) {
  const details = el("details", "card detail-card");
  const summary = el("summary", null, label);
  details.appendChild(summary);
  details.appendChild(bodyNode);
  return details;
}

function renderAssistantMessage(container, data) {
  container.innerHTML = "";
  const bubble = el("div", "msg-bubble");
  if (data.ok) {
    bubble.innerHTML = renderAnswerMarkdown(data.answer, data.sources);
    // One delegated listener covers every citation chip _linkifyCitations
    // just created (see its own comment) -- resolves the clicked chip's
    // number against THIS turn's own data.sources by citation_index (not
    // array position -- see ragcore_pipeline._assign_citation_indices) and
    // opens the same source-preview panel a Sources-panel row opens.
    bubble.addEventListener("click", (e) => {
      const chip = e.target.closest(".citation-chip");
      if (!chip) return;
      const n = Number(chip.dataset.cite);
      const source = (data.sources || []).find((s) => s.citation_index === n);
      if (!_sourceIsOpenable(source)) return;
      _openSource(source);
    });
  } else {
    bubble.textContent = `Error: ${data.error}`;
  }
  container.appendChild(bubble);

  if (data.ok) {
    // Token counts are internal pipeline/cost mechanics -- same reasoning
    // as the Decision log/Sources/Token & timing panels just below, masked
    // for ordinary users and kept for admins (see the isAdmin gate on
    // those). Elapsed time and retrieval mode stay visible either way --
    // only the count-of-tokens piece is what's being masked here.
    const metaParts = [`${data.elapsed_seconds}s`];
    if (isAdmin) metaParts.push(`${data.token_summary.total_tokens.toLocaleString()} tokens`);
    metaParts.push(`mode: ${data.retrieval_mode}`);
    const meta = el("div", "msg-meta", metaParts.join(" · "));
    container.appendChild(meta);

    // Decision log/Sources/Token & timing are internal pipeline mechanics
    // (tool calls, retrieval strategy, raw chunk excerpts, token counts) --
    // useful for an admin debugging the pipeline, just noise for an
    // ordinary user asking a question. Gated on isAdmin (see the /api/me
    // handler above), not removed from the payload/DOM logic entirely, so
    // this stays a pure display decision.
    if (isAdmin) {
      container.appendChild(buildDetails("Decision log", buildDecisionLog(data)));

      // Sources panel only makes sense for an actual answer -- when the
      // reply is a clarifying question instead (guardrail ===
      // "needs_clarification"), the chunks retrieved along the way weren't
      // used as evidence for anything shown to the user yet, so don't
      // present them as if they were.
      if (data.guardrail !== "needs_clarification") {
        container.appendChild(buildDetails(`Sources (${(data.sources || []).length})`, buildSourcesPanel(data.sources)));
      }

      container.appendChild(buildDetails("Token & timing", buildTokenPanel(data.token_summary)));
    }
  } else if (data.traceback) {
    const details = el("details", "card detail-card");
    details.appendChild(el("summary", null, "Traceback"));
    const body = el("div", "detail-body");
    const pre = el("pre", null, data.traceback);
    pre.style.whiteSpace = "pre-wrap";
    pre.style.margin = "0";
    body.appendChild(pre);
    details.appendChild(body);
    container.appendChild(details);
  }
}

async function submitQuery(message) {
  addUserMessage(message);
  const thinkingWrap = addLiveTraceMessage();
  const traceEl = thinkingWrap.querySelector(".live-trace");

  sendBtn.disabled = true;
  try {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, session_id: currentSessionId }),
    });
    if (resp.status === 401) {
      // Session cookie expired mid-tab-session (SESSION_TTL_DAYS elapsed,
      // or an admin revoked it) -- bounce to /login rather than rendering
      // a confusing "Not authenticated" bubble as if it were an answer.
      window.location.href = "/login";
      return;
    }
    if (!resp.ok || !resp.body) {
      throw new Error(`Server returned ${resp.status}`);
    }

    let data = null;
    for await (const { event, data: evtData } of sseEvents(resp)) {
      if (event === "session") {
        // Adopt the session id as soon as it's known -- a brand-new chat's
        // session now exists in chat_db well before the pipeline finishes,
        // same as api_chat always did, just visible earlier here.
        if (evtData.session_id && currentSessionId !== evtData.session_id) {
          const isNewSession = currentSessionId !== evtData.session_id;
          currentSessionId = evtData.session_id;
          if (isNewSession) loadSessions();
        }
      } else if (event === "done") {
        data = evtData;
      } else {
        appendTraceStep(traceEl, evtData);
        chatLog.scrollTop = chatLog.scrollHeight;
      }
    }

    if (!data) throw new Error("Stream ended before an answer arrived");
    thinkingWrap.className = `msg msg-assistant${data.ok ? "" : " msg-error"}`;
    renderAssistantMessage(thinkingWrap, data);
    if (data.session_id) {
      const isNewSession = currentSessionId !== data.session_id;
      currentSessionId = data.session_id;
      if (isNewSession) loadSessions();
      else markActiveSession(currentSessionId);
    }
  } catch (err) {
    thinkingWrap.className = "msg msg-assistant msg-error";
    renderAssistantMessage(thinkingWrap, { ok: false, error: String(err) });
  } finally {
    sendBtn.disabled = false;
    chatLog.scrollTop = chatLog.scrollHeight;
  }
}

composer.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = queryInput.value.trim();
  if (!text) return;
  queryInput.value = "";
  queryInput.style.height = "auto";
  submitQuery(text);
});

// ── Upload tab's own composer (see renderUploadDocList) -- same
// submitQuery() the main composer calls, then hands off to the Query tab
// so the live trace/answer render where #chatLog actually lives. ────────
uploadQueryInput.addEventListener("input", () => {
  uploadQueryInput.style.height = "auto";
  const cs = getComputedStyle(uploadQueryInput);
  const border = parseFloat(cs.borderTopWidth) + parseFloat(cs.borderBottomWidth);
  uploadQueryInput.style.height = Math.min(uploadQueryInput.scrollHeight + border, 160) + "px";
});

uploadQueryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    uploadComposer.requestSubmit();
  }
});

uploadComposer.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = uploadQueryInput.value.trim();
  if (!text) return;
  uploadQueryInput.value = "";
  uploadQueryInput.style.height = "auto";
  setActiveView("query");
  submitQuery(text);
});

// ── Chat history sidebar ──────────────────────────────────────────────────

function formatRelativeTime(isoStr) {
  const d = new Date(isoStr);
  const diffMs = Date.now() - d.getTime();
  const mins = Math.floor(diffMs / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  const days = Math.floor(hrs / 24);
  if (days < 7) return `${days}d ago`;
  return d.toLocaleDateString();
}

function markActiveSession(sessionId) {
  sessionList.querySelectorAll(".session-item").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.sessionId) === Number(sessionId));
  });
}

function renderSessions(sessions) {
  sessionList.innerHTML = "";
  if (!sessions.length) {
    sessionList.appendChild(el("div", "session-list-empty read-the-docs", "No saved chats yet."));
    return;
  }
  sessions.forEach((s) => {
    const item = el("div", "session-item");
    item.dataset.sessionId = s.id;
    if (Number(s.id) === Number(currentSessionId)) item.classList.add("active");

    const text = el("div", "session-item-text");
    text.appendChild(el("div", "session-item-title", s.title || "Untitled chat"));
    text.appendChild(el("div", "session-item-meta", `${s.message_count} msg · ${formatRelativeTime(s.updated_at)}`));
    item.appendChild(text);

    const del = el("button", "session-item-delete", "×");
    del.type = "button";
    del.title = "Delete chat";
    del.addEventListener("click", (e) => {
      e.stopPropagation();
      deleteSessionUI(s.id);
    });
    item.appendChild(del);

    item.addEventListener("click", () => selectSession(s.id));
    sessionList.appendChild(item);
  });
}

async function loadSessions() {
  try {
    const resp = await fetch("/api/sessions");
    const data = await resp.json();
    renderSessions(data.sessions || []);
  } catch (err) {
    sessionList.innerHTML = "";
    sessionList.appendChild(el("div", "session-list-empty read-the-docs", "History unavailable."));
  }
}

async function selectSession(sessionId) {
  currentSessionId = sessionId;
  markActiveSession(sessionId);
  setActiveView("query"); // #chatLog lives in .chat-shell -- switch back so the loaded conversation is actually visible, not silently rendered behind the Upload tab
  loadLiveDocs(sessionId);
  chatLog.innerHTML = `<div class="thinking"><span class="spinner"></span><span>Loading chat…</span></div>`;
  try {
    const resp = await fetch(`/api/sessions/${sessionId}`);
    const data = await resp.json();
    chatLog.innerHTML = "";
    (data.messages || []).forEach((m) => {
      if (m.role === "user") {
        addUserMessage(m.content);
      } else {
        const wrap = el("div", "msg msg-assistant");
        const payload = m.meta && typeof m.meta === "object" ? m.meta : { ok: true, answer: m.content };
        if (payload.ok === undefined) payload.ok = true;
        if (!payload.answer) payload.answer = m.content;
        if (!payload.ok) wrap.classList.add("msg-error");
        renderAssistantMessage(wrap, payload);
        chatLog.appendChild(wrap);
      }
    });
    if (!chatLog.children.length) chatLog.innerHTML = emptyStateHtml();
    chatLog.scrollTop = chatLog.scrollHeight;
  } catch (err) {
    chatLog.innerHTML = `<div class="empty-state read-the-docs">Failed to load this chat.</div>`;
  }
}

function startNewChat() {
  currentSessionId = null;
  chatLog.innerHTML = emptyStateHtml();
  markActiveSession(null);
  setActiveView("query"); // same reasoning as selectSession above
  if (liveDocPollTimer) {
    clearInterval(liveDocPollTimer);
    liveDocPollTimer = null;
  }
  liveDocs = {};
  renderDocChips();
  queryInput.focus();
}

async function deleteSessionUI(sessionId) {
  try {
    await fetch(`/api/sessions/${sessionId}`, { method: "DELETE" });
  } catch (err) {
    /* best-effort -- still refresh the list below */
  }
  if (Number(sessionId) === Number(currentSessionId)) startNewChat();
  loadSessions();
}

newChatBtn.addEventListener("click", startNewChat);

loadSessions();
