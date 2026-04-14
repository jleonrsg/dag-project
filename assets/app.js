let chatHistory = [];
let currentTheme = "auto";
let currentMode = "auto";

window.addEventListener("DOMContentLoaded", () => {
  const input = document.getElementById("user-input");
  const btn = document.getElementById("send-btn");
  const themeSelect = document.getElementById("theme-select");
  const modeSelect = document.getElementById("mode-select");

  currentTheme = localStorage.getItem("rag_theme") || "auto";
  currentMode = localStorage.getItem("rag_mode") || "auto";

  if (themeSelect) themeSelect.value = currentTheme;
  if (modeSelect) modeSelect.value = currentMode;

  applyTheme(currentTheme);
  updateSystemThemeListener();
  updateComposerModeBadge();
  initIntentChips();
  initIntentToggle();

  btn.addEventListener("click", sendMessage);
  input.addEventListener("keypress", (e) => {
    if (e.key === "Enter") sendMessage();
  });

  themeSelect?.addEventListener("change", (e) => {
    currentTheme = e.target.value;
    localStorage.setItem("rag_theme", currentTheme);
    applyTheme(currentTheme);
    showToast(`Tema: ${themeLabel(currentTheme)}`);
  });

  modeSelect?.addEventListener("change", (e) => {
    currentMode = e.target.value;
    localStorage.setItem("rag_mode", currentMode);
    updateComposerModeBadge();
    showToast(`Modo: ${currentMode}`);
  });
});

function updateSystemThemeListener() {
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  const cb = () => {
    if (currentTheme === "auto") applyTheme("auto");
  };
  if (mq.addEventListener) mq.addEventListener("change", cb);
  else if (mq.addListener) mq.addListener(cb);
}

function applyTheme(theme) {
  const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const dark = theme === "dark" || (theme === "auto" && prefersDark);
  document.body.classList.toggle("light", !dark);
}

function updateComposerModeBadge() {
  const el = document.getElementById("composer-mode-badge");
  if (!el) return;
  el.textContent = `modo ${currentMode}`;
}

function themeLabel(value) {
  if (value === "auto") return "Automático";
  if (value === "dark") return "Oscuro";
  return "Claro";
}

function initIntentChips() {
  const chips = document.querySelectorAll(".intentChip");
  const input = document.getElementById("user-input");
  if (!chips.length || !input) return;

  chips.forEach((chip) => {
    chip.addEventListener("click", () => {
      const template = chip.getAttribute("data-template") || "";
      const label = chip.getAttribute("data-label") || "Consulta rápida";

      applyIntentTemplate(template);
      pulseIntentChip(chip);
      showToast(`Plantilla: ${label}`);
    });
  });
}

function applyIntentTemplate(template) {
  const input = document.getElementById("user-input");
  if (!input) return;

  input.value = template;
  input.focus();

  const start = template.indexOf("[");
  const end = template.indexOf("]");

  if (start !== -1 && end !== -1 && end > start) {
    input.setSelectionRange(start + 1, end);
  } else {
    const len = input.value.length;
    input.setSelectionRange(len, len);
  }
}

function pulseIntentChip(activeChip) {
  document.querySelectorAll(".intentChip").forEach((chip) => {
    chip.classList.remove("is-applied");
  });

  activeChip.classList.add("is-applied");
  window.setTimeout(() => activeChip.classList.remove("is-applied"), 1100);
}


function initIntentToggle() {
  const toggleBtn = document.getElementById("intent-toggle");
  const panel = document.getElementById("intent-panel");
  if (!toggleBtn || !panel) return;

  const saved = localStorage.getItem("rag_intent_panel_open");
  const isOpen = saved === "1";

  setIntentPanelState(isOpen, { persist: false });

  toggleBtn.addEventListener("click", () => {
    const currentlyOpen = toggleBtn.getAttribute("aria-expanded") === "true";
    setIntentPanelState(!currentlyOpen, { persist: true });
  });
}

function setIntentPanelState(isOpen, options = {}) {
  const { persist = true } = options;

  const toggleBtn = document.getElementById("intent-toggle");
  const panel = document.getElementById("intent-panel");
  if (!toggleBtn || !panel) return;

  toggleBtn.setAttribute("aria-expanded", String(isOpen));
  toggleBtn.classList.toggle("is-open", isOpen);

  panel.classList.toggle("is-collapsed", !isOpen);
  panel.setAttribute("aria-hidden", String(!isOpen));

  const textEl = toggleBtn.querySelector(".composerQuickToggleText");
  if (textEl) {
    textEl.textContent = isOpen ? "Ocultar" : "Sugerencias";
  }

  if (persist) {
    localStorage.setItem("rag_intent_panel_open", isOpen ? "1" : "0");
  }
}

function getThinkingLabel(mode) {
  if (mode === "basic") return "Consultando documentos";
  if (mode === "agent") return "Usando herramientas";
  if (mode === "advanced") return "Analizando evidencias";
  return "Pensando";
}

function getThinkingSubLabel(mode) {
  if (mode === "basic") return "Recuperando contexto desde el vectorstore.";
  if (mode === "agent") return "Evaluando si conviene usar herramientas.";
  if (mode === "advanced") return "Contrastando documentos, evidencias y posibles discrepancias.";
  return "Seleccionando el mejor flujo para responder.";
}

function getLoadingSteps(mode) {
  if (mode === "advanced") return ["Contexto", "Web", "Respuesta"];
  if (mode === "agent") return ["Plan", "Tool", "Respuesta"];
  if (mode === "basic") return ["Retriever", "Contexto", "Respuesta"];
  return ["Selección", "Consulta", "Respuesta"];
}

function escapeHtml(str) {
  return String(str || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function clip(s, n = 260) {
  s = String(s || "");
  return s.length > n ? s.slice(0, n) + "…" : s;
}

function showToast(text) {
  const t = document.getElementById("toast");
  t.textContent = text || "OK";
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 1100);
}

function confidenceSemanticClass(level) {
  const norm = String(level || "").trim().toLowerCase();
  if (norm === "alta" || norm === "high") return "pill-semantic-high";
  if (norm === "media" || norm === "medium") return "pill-semantic-medium";
  if (norm === "baja" || norm === "low") return "pill-semantic-low";
  return "pill-meta";
}

function isNoInfoAnswer(answer) {
  const a = String(answer || "").trim().toLowerCase();
  if (!a) return false;
  return (
    a === "no tengo información sobre eso." ||
    a === "no tengo informacion sobre eso." ||
    a === "no tengo información sobre eso" ||
    a === "no tengo informacion sobre eso" ||
    a.includes("no tengo información sobre eso") ||
    a.includes("no tengo informacion sobre eso") ||
    a.includes("no tengo información") ||
    a.includes("no tengo informacion") ||
    a.includes("i don't have information") ||
    a.includes("i do not have information") ||
    a.includes("i don't have enough information")
  );
}

function safeTrim(value) {
  return String(value || "").trim();
}

function isHttpUrl(value) {
  return /^https?:\/\//i.test(safeTrim(value));
}

function getExtension(value) {
  const s = safeTrim(value).split("?")[0].split("#")[0];
  const m = s.match(/\.([a-z0-9]+)$/i);
  return m ? m[1].toLowerCase() : "";
}

function looksLikeMissingLocator(value) {
  const v = safeTrim(value).toLowerCase();
  return (
    !v ||
    v === "?" ||
    v === "page=?" ||
    v === "p=?" ||
    v === "none" ||
    v === "null" ||
    v === "undefined" ||
    v === "n/a" ||
    v === "na" ||
    v === "-" ||
    v === "sin página" ||
    v === "sin pagina"
  );
}

function normalizeLocator(value) {
  const v = safeTrim(value);
  return looksLikeMissingLocator(v) ? "" : v;
}

function inferSourceKind(rawType, sourceName, locator) {
  const type = safeTrim(rawType).toLowerCase();
  const source = safeTrim(sourceName);
  const loc = safeTrim(locator);

  // 1) WEB tiene prioridad si realmente hay URL
  if (type === "web" || isHttpUrl(loc) || isHttpUrl(source)) return "web";

  // 2) La extensión real del fichero manda sobre el metadato "type"
  const extCandidates = [
    getExtension(source),
    getExtension(loc),
  ].filter(Boolean);

  if (extCandidates.includes("txt")) return "txt";
  if (extCandidates.includes("pdf")) return "pdf";

  // 3) Fallback al metadato solo si no hay extensión deducible
  if (type === "txt" || type === "text") return "txt";
  if (type === "pdf") return "pdf";

  return "other";
}

function sourceTypeLabel(kind) {
  if (kind === "pdf") return "PDF";
  if (kind === "txt") return "TXT";
  if (kind === "web") return "WEB";
  return "OTROS";
}

function shouldShowLocator(kind, locator) {
  const loc = normalizeLocator(locator);
  if (!loc) return false;
  if (kind === "txt") return false;
  if (kind === "web") return isHttpUrl(loc);
  return true;
}

function formatLocator(kind, locator) {
  const loc = normalizeLocator(locator);
  if (!loc) return "";

  if (kind === "txt") return "";

  if (kind === "web") {
    return isHttpUrl(loc) ? loc : "";
  }

  if (kind === "pdf") {
    const low = loc.toLowerCase();

    if (/^page\s*=\s*\d+$/i.test(loc)) return loc;
    if (/^p(?:age)?\s*[:=]\s*\d+$/i.test(loc)) return loc;
    if (/^page\s+\d+$/i.test(loc)) return loc;
    if (/^p\.\s*\d+$/i.test(loc)) return loc;
    if (/^\d+$/.test(loc)) return `page=${loc}`;

    if (
      low.includes("page") ||
      low.includes("página") ||
      low.includes("pagina") ||
      low.includes("chunk") ||
      low.includes("section") ||
      low.includes("sec")
    ) {
      return loc;
    }

    return loc;
  }

  return loc;
}

function renderGroupedBlocks(groups) {
  const renderGroup = (label, items) => {
    if (!items || items.length === 0) return "";
    return `
      <div class="group">
        <div class="groupHeader">
          <div class="groupTitle">${escapeHtml(label)}</div>
          <div class="groupCount">${items.length}</div>
        </div>
        <ul class="groupList">${items.join("")}</ul>
      </div>
    `;
  };

  return `
    <div class="sourceGroups">
      ${renderGroup("PDF", groups.pdf)}
      ${renderGroup("TXT", groups.txt)}
      ${renderGroup("WEB", groups.web)}
      ${renderGroup("OTROS", groups.other)}
    </div>
  `;
}

function formatSources(sources, formattedSources) {
  if (!Array.isArray(sources) || sources.length === 0) {
    return formattedSources && String(formattedSources).trim()
      ? `<pre class="answerFallback">${escapeHtml(formattedSources)}</pre>`
      : "<i>(ninguna)</i>";
  }

  const groups = { pdf: [], txt: [], web: [], other: [] };

  for (const s of sources) {
    const rawType = s?.type || "";
    const sourceRaw = s?.source || "";
    const locatorRaw = s?.locator || "";
    const titleRaw = s?.title || "";

    const source = safeTrim(sourceRaw);
    const locator = safeTrim(locatorRaw);
    const title = safeTrim(titleRaw);

    const kind = inferSourceKind(rawType, source, locator);
    const typeLabel = sourceTypeLabel(kind);

    const safeSource = escapeHtml(source);
    const safeTitle = title ? ` — ${escapeHtml(title)}` : "";
    const formattedLoc = formatLocator(kind, locator);
    const safeLoc = escapeHtml(formattedLoc);

    let item = "";

    if (kind === "web") {
      const href = isHttpUrl(locator) ? escapeHtml(locator) : (isHttpUrl(source) ? escapeHtml(source) : "");
      item = `
        <li class="sourceItem">
          <div class="sourceHead">
            <span class="sourceTypeTag">${escapeHtml(typeLabel)}</span>
            <span class="sourceName">
              ${href
                ? `<a href="${href}" target="_blank" rel="noopener noreferrer">${safeSource || href}</a>`
                : `${safeSource || "Fuente web"}`}
              ${safeTitle}
            </span>
          </div>
          ${shouldShowLocator(kind, formattedLoc) ? `<div class="sourceUrl">${safeLoc}</div>` : ""}
        </li>
      `;
    } else {
      item = `
        <li class="sourceItem">
          <div class="sourceHead">
            <span class="sourceTypeTag">${escapeHtml(typeLabel)}</span>
            <span class="sourceName">${safeSource}${safeTitle}</span>
          </div>
          ${shouldShowLocator(kind, formattedLoc) ? `<div class="sourceUrl">${safeLoc}</div>` : ""}
        </li>
      `;
    }

    groups[kind].push(item);
  }

  return renderGroupedBlocks(groups);
}

function formatEvidence(evidence) {
  if (!Array.isArray(evidence) || evidence.length === 0) {
    return "<i>(sin evidencia)</i>";
  }

  const groups = { pdf: [], txt: [], web: [], other: [] };

  for (const ev of evidence) {
    const rawType = ev?.source_type || "";
    const sourceIdRaw = ev?.source_id || "";
    const locatorRaw = ev?.locator || "";
    const snippetRaw = ev?.snippet || "";

    const sourceId = safeTrim(sourceIdRaw);
    const locator = safeTrim(locatorRaw);
    const snippet = safeTrim(snippetRaw);

    const kind = inferSourceKind(rawType, sourceId, locator);
    const typeLabel = sourceTypeLabel(kind);

    const safeSourceId = escapeHtml(sourceId);
    const safeSnippet = escapeHtml(snippet);
    const formattedLoc = formatLocator(kind, locator);
    const safeLoc = escapeHtml(formattedLoc);

    let item = "";

    if (kind === "web") {
      const href = isHttpUrl(locator) ? escapeHtml(locator) : (isHttpUrl(sourceId) ? escapeHtml(sourceId) : "");
      item = `
        <li class="evidenceItem">
          <div class="evidenceHead">
            <span class="evidenceTypeTag">${escapeHtml(typeLabel)}</span>
            <span class="evidenceName">
              ${href
                ? `<a href="${href}" target="_blank" rel="noopener noreferrer">${safeSourceId || href}</a>`
                : `${safeSourceId || "Evidencia web"}`}
            </span>
          </div>
          ${shouldShowLocator(kind, formattedLoc) ? `<div class="sourceUrl">${safeLoc}</div>` : ""}
          <div class="evidenceSnippet">${safeSnippet}</div>
        </li>
      `;
    } else {
      item = `
        <li class="evidenceItem">
          <div class="evidenceHead">
            <span class="evidenceTypeTag">${escapeHtml(typeLabel)}</span>
            <span class="evidenceName">${safeSourceId}</span>
          </div>
          ${shouldShowLocator(kind, formattedLoc) ? `<div class="sourceUrl">${safeLoc}</div>` : ""}
          <div class="evidenceSnippet">${safeSnippet}</div>
        </li>
      `;
    }

    groups[kind].push(item);
  }

  return renderGroupedBlocks(groups);
}

function renderAnswerMarkdown(answer) {
  if (typeof marked === "undefined" || !marked || !marked.parse) {
    return `<pre class="answerFallback">${escapeHtml(answer)}</pre>`;
  }
  return `<div class="answer markdown">${marked.parse(answer)}</div>`;
}

function renderLoadingState(mode) {
  const thinkingLabel = getThinkingLabel(mode);
  const sub = getThinkingSubLabel(mode);
  const steps = getLoadingSteps(mode)
    .map((step) => `<span class="loadingStep">${escapeHtml(step)}</span>`)
    .join("");

  return `
    <div class="typingCard">
      <div class="typingWrap">
        <span class="typingLabel">${escapeHtml(thinkingLabel)}</span>
        <div class="typingDots"><span></span><span></span><span></span></div>
      </div>
      <div class="typingSubLabel">${escapeHtml(sub)}</div>
      <div class="loadingRail"><div class="loadingBar"></div></div>
      <div class="loadingSteps">${steps}</div>
    </div>
  `;
}

async function sendMessage() {
  const inputField = document.getElementById("user-input");
  const chatContainer = document.getElementById("chat-container");
  const messageText = inputField.value.trim();
  if (!messageText) return;

  const userDiv = document.createElement("div");
  userDiv.className = "message user";
  userDiv.textContent = messageText;
  chatContainer.appendChild(userDiv);
  inputField.value = "";

  const botDiv = document.createElement("div");
  botDiv.className = "message bot";
  botDiv.innerHTML = renderLoadingState(currentMode);
  chatContainer.appendChild(botDiv);
  chatContainer.scrollTop = chatContainer.scrollHeight;

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: messageText, history: chatHistory, mode: currentMode }),
    });

    if (!response.ok) {
      const errText = await response.text();
      botDiv.innerHTML = `
        <div class="meta">
          <span class="pill mode-error">modo: <b>error</b></span>
          <span class="pill pill-semantic-error">HTTP <b>${response.status}</b></span>
        </div>
        <div class="section"><pre class="answerFallback">${escapeHtml(errText)}</pre></div>
      `;
      return;
    }

    const data = await response.json();

    const modeUsed = data.mode || "unknown";
    const engine = data.engine || "unknown";
    const totalMs = data.timings && data.timings.total_ms ? data.timings.total_ms : null;

    const answer = data.answer_markdown || "(sin respuesta)";
    const noInfo = isNoInfoAnswer(answer);
    const sources = Array.isArray(data.sources) ? data.sources : [];
    const formattedSources = data.formatted_sources || "";
    const evidence = Array.isArray(data.evidence) ? data.evidence : [];

    const contradictionsAll = Array.isArray(data.contradictions) ? data.contradictions : [];
    const contradictions = contradictionsAll.filter(c => (c?.topic || "") === "version");

    const selfEval = data.self_eval || null;
    const confLevel = selfEval?.level || "—";
    const confScore = (selfEval && selfEval.score !== undefined) ? String(selfEval.score) : "";
    const confReasons = Array.isArray(selfEval?.reasons) ? selfEval.reasons : [];
    const confClass = confidenceSemanticClass(confLevel);

    const evalHtml = selfEval
      ? `
        <div class="evalBox">
          <div class="evalRow">
            <span class="evalLabel">Nivel</span>
            <span class="evalValue">${escapeHtml(confLevel)}${confScore ? ` (score=${escapeHtml(confScore)})` : ""}</span>
          </div>
          <div class="evalSectionTitle">Motivos</div>
          <ul class="evalList">
            ${confReasons.map(r => `<li>${escapeHtml(String(r))}</li>`).join("")}
          </ul>
        </div>
      `
      : `
        <div class="evalBox">
          <i>(sin auto-evaluación)</i>
        </div>
      `;

    const sourcesCount = noInfo ? 0 : sources.length;
    const evidenceCount = noInfo ? 0 : evidence.length;
    const contradictionsCount = noInfo ? 0 : contradictions.length;

    const sourcesHtml = noInfo ? "" : formatSources(sources, formattedSources);
    const evidenceHtml = noInfo ? "" : formatEvidence(evidence);

    const evidenceEmpty = !evidence || evidence.length === 0;
    const contrEmpty = !contradictions || contradictions.length === 0;

    const contrText = (contradictions.length === 0)
      ? `<div class="emptyState">Sin discrepancias detectadas.</div>`
      : `<div class="contrList">
          ${contradictions.map(c => {
            const topic = escapeHtml(String(c.topic ?? "version"));
            const assessmentRaw = String(c.assessment ?? "");
            const assessmentParts = assessmentRaw ? assessmentRaw.split("|").filter(Boolean) : [];
            const pdfClaim = escapeHtml(clip(c.pdf_claim ?? ""));
            const webClaim = escapeHtml(clip(c.web_claim ?? ""));
            const pdfCit = escapeHtml(String(c.pdf_citation ?? ""));
            const webCit = escapeHtml(String(c.web_citation ?? ""));
            const rec = escapeHtml(String(c.recommendation ?? ""));

            return `
              <div class="contrItem">
                <div class="contrTopic">${topic}</div>
                ${assessmentParts.length ? `
                  <div class="contrBadges">
                    ${assessmentParts.map(a => `<span class="pill pill-meta">${escapeHtml(a)}</span>`).join("")}
                  </div>
                ` : ""}
                ${(pdfClaim || pdfCit) ? `
                  <div class="contrBlock">
                    <div class="contrSide">PDF</div>
                    ${pdfClaim ? `<div class="contrTextLine">${pdfClaim}</div>` : ""}
                    ${pdfCit ? `<div class="contrCitation">${pdfCit}</div>` : ""}
                  </div>
                ` : ""}
                ${(webClaim || webCit) ? `
                  <div class="contrBlock">
                    <div class="contrSide">WEB</div>
                    ${webClaim ? `<div class="contrTextLine">${webClaim}</div>` : ""}
                    ${webCit ? `<div class="contrCitation">${webCit}</div>` : ""}
                  </div>
                ` : ""}
                ${rec ? `<div class="contrRec"><b>Recomendación:</b> ${rec}</div>` : ""}
              </div>
            `;
          }).join("")}
        </div>`;

    const panelsHtml = noInfo
      ? `<div class="noInfoNote">No se han mostrado detalles (fuentes/evidencias) porque la respuesta es <b>"No tengo información"</b> para esta consulta.</div>`
      : `
      <div class="panels">
        <details class="panel panel--sources">
          <summary>
            <span class="panelLeft">
              <span class="panelIcon">📚</span>
              <span class="panelTitle">Fuentes</span>
            </span>
            <span class="panelRight">
              <span class="panelCount">${sourcesCount}</span>
              <span class="panelChevron">▾</span>
            </span>
          </summary>
          <div class="panelBody sources">
            ${sourcesHtml}
          </div>
        </details>

        <details class="panel panel--evidence ${evidenceEmpty ? "is-empty" : ""}">
          <summary>
            <span class="panelLeft">
              <span class="panelIcon">🔎</span>
              <span class="panelTitle">Evidencias</span>
            </span>
            <span class="panelRight">
              <span class="panelCount">${evidenceCount}</span>
              <span class="panelChevron">▾</span>
            </span>
          </summary>
          <div class="panelBody evidence">
            ${evidenceHtml}
          </div>
        </details>

        <details class="panel panel--contr ${contrEmpty ? "is-empty" : ""}">
          <summary>
            <span class="panelLeft">
              <span class="panelIcon">⚠️</span>
              <span class="panelTitle">Discrepancias</span>
            </span>
            <span class="panelRight">
              <span class="panelCount">${contradictionsCount}</span>
              <span class="panelChevron">▾</span>
            </span>
          </summary>
          <div class="panelBody">
            ${contrText}
          </div>
        </details>

        <details class="panel panel--eval">
          <summary>
            <span class="panelLeft">
              <span class="panelIcon">✅</span>
              <span class="panelTitle">Auto-evaluación</span>
            </span>
            <span class="panelRight">
              <span class="panelCount">${escapeHtml(confLevel)}</span>
              <span class="panelChevron">▾</span>
            </span>
          </summary>
          <div class="panelBody">
            ${evalHtml}
          </div>
        </details>
      </div>
    `;

    botDiv.innerHTML = `
      <div class="meta">
        <span class="pill pill-meta">motor: <b>${escapeHtml(engine)}</b></span>
        <span class="pill mode-${escapeHtml(modeUsed)}">modo usado: <b>${escapeHtml(modeUsed)}</b></span>
        <span class="pill pill-meta">modo pedido: <b>${escapeHtml(currentMode)}</b></span>
        ${totalMs !== null ? `<span class="pill pill-meta">⏱️ <b>${escapeHtml(String(totalMs))}</b> ms</span>` : ""}
        <span class="pill pill-meta">fuentes: <b>${sourcesCount}</b></span>
        <span class="pill pill-meta">evidencias: <b>${evidenceCount}</b></span>
        <span class="pill ${confClass}">confianza: <b>${escapeHtml(confLevel)}</b></span>
      </div>

      <div class="answerCard">
        <div class="answerCardHeader">
          <div>
            <div class="answerEyebrow">Respuesta</div>
            <div class="answerSummary">${sourcesCount} fuentes · ${evidenceCount} evidencias${totalMs !== null ? ` · ${escapeHtml(String(totalMs))} ms` : ""}</div>
          </div>
          <button class="iconBtn copyBtn" id="copy-answer" title="Copiar respuesta" aria-label="Copiar respuesta">⧉</button>
        </div>
        ${renderAnswerMarkdown(answer)}
      </div>

      ${panelsHtml}
    `;

    const copyBtn = botDiv.querySelector("#copy-answer");
    copyBtn?.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(answer);
      } catch (_) {
        const ta = document.createElement("textarea");
        ta.value = answer;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.top = "-1000px";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }

      if (copyBtn) {
        copyBtn.classList.add("copied");
        window.setTimeout(() => copyBtn.classList.remove("copied"), 1400);
      }
      showToast("Copiado ✅");
    });

    chatHistory.push({ role: "user", content: messageText });
    chatHistory.push({ role: "assistant", content: answer });
    chatContainer.scrollTop = chatContainer.scrollHeight;

  } catch (err) {
    botDiv.innerHTML = `
      <div class="meta">
        <span class="pill mode-error">modo: <b>error</b></span>
      </div>
      <div class="section"><pre class="answerFallback">${escapeHtml(String(err))}</pre></div>
    `;
  }
}