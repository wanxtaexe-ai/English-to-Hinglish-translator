// Lightweight vanilla ES module client (zero frameworks, relative API URLs only).

const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const resp = await fetch(`./api${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.error || `Request failed (${resp.status})`);
  }
  return data;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function setupTabs() {
  const tabs = document.querySelectorAll(".tab");
  tabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      tabs.forEach((t) => {
        const active = t === btn;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".panel").forEach((p) => {
        p.classList.toggle("active", p.id === `panel-${target}`);
      });
    });
  });
}

async function loadHealth() {
  try {
    const data = await api("/health");
    const tm = data.translation_model;
    const badge = $("model-badge");
    const banner = $("status-banner");
    if (tm.available) {
      badge.textContent = "Model Ready";
      badge.className = "badge badge-ok";
      banner.textContent = `Neural engine loaded: ${tm.capabilities.model_name}`;
      banner.classList.add("ready");
    } else {
      badge.textContent = "Model Untrained";
      badge.className = "badge badge-warn";
      banner.textContent =
        "Translation model not trained yet (GPU required). Context memory, gender detection, grammar conditioning, and subtitle streaming are live.";
      banner.classList.remove("ready");
    }
  } catch (err) {
    $("status-banner").textContent = `Backend check error: ${err.message}`;
  }
}

async function refreshContexts() {
  const { contexts } = await api("/contexts");
  const selects = [
    { el: $("active-context"), empty: "None (Isolated sentence)" },
    { el: $("ctx-parent"), empty: "None (Top-level scope)" },
    { el: $("char-scope"), empty: null },
  ];

  selects.forEach(({ el, empty }) => {
    const prev = el.value;
    el.innerHTML = "";
    if (empty !== null) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = empty;
      el.appendChild(opt);
    }
    const items =
      el.id === "char-scope"
        ? contexts.filter((c) => !c.parent_id)
        : contexts;

    items.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c.node_id;
      opt.textContent = `[${c.level}] ${c.title}`;
      el.appendChild(opt);
    });
    if (prev && [...el.options].some((o) => o.value === prev)) {
      el.value = prev;
    }
  });

  if ($("char-scope").value) {
    await refreshScopeDetails($("char-scope").value);
  }
}

async function refreshScopeDetails(scopeId) {
  if (!scopeId) return;
  const data = await api(`/scope-details?scope_id=${encodeURIComponent(scopeId)}`);
  const charList = $("character-list");
  charList.innerHTML = data.characters.length
    ? data.characters
        .map(
          (c) =>
            `<li><strong>${escapeHtml(c.name)}</strong> — grammatical gender: <code>${escapeHtml(
              c.grammatical_gender
            )}</code> (${escapeHtml(c.gender_source)}${c.gender_locked_by_user ? ", locked" : ""})</li>`
        )
        .join("")
    : "<li>No characters registered in this scope yet.</li>";

  const glossList = $("glossary-list");
  glossList.innerHTML = data.glossary.length
    ? data.glossary
        .map(
          (g) =>
            `<li><strong>${escapeHtml(g.source_term)}</strong> → ${
              g.keep_english ? "<em>Keep English</em>" : escapeHtml(g.preferred_hinglish)
            }</li>`
        )
        .join("")
    : "<li>No glossary terms added yet.</li>";
}

async function handleTranslate() {
  const sourceText = $("source-text").value.trim();
  if (!sourceText) return;

  const payload = {
    source_text: sourceText,
    context_node_id: $("active-context").value || null,
    speaker_name: $("speaker-name").value.trim() || null,
    addressee_name: $("addressee-name").value.trim() || null,
    explicit_speaker_gender: $("speaker-gender").value,
    style: $("style-mode").value,
    slang: $("slang-level").value,
    record_turn: $("record-turn").checked,
    profanity_mode: $("profanity-mode")?.value || "preserve",
    intensity_preference: $("intensity-pref")?.value || "preserve",
    register_override: $("register-override")?.value || "auto",
    situation_hint: $("situation-hint")?.value || null,
    emotion_hint: $("emotion-hint")?.value?.trim() || "",
  };

  try {
    const res = await api("/translate", {
      method: "POST",
      body: JSON.stringify(payload),
    });

    $("translate-output").classList.remove("hidden");
    const statusEl = $("resp-status");
    statusEl.textContent = res.model_available ? "Neural Translation" : "Analysis Only (No Model)";
    statusEl.className = res.model_available ? "badge badge-ok" : "badge badge-warn";

    $("translation-box").textContent = res.model_available
      ? res.translation
      : `[Linguistic & Contextual Analysis Ready — No Neural Translation Generated]\n${res.notice}`;

    const spk = res.gender_resolution.speaker;
    const addr = res.gender_resolution.addressee;
    const pkt = res.context_packet;

    $("gender-summary").innerHTML = `
      <div class="meta-item"><strong>Speaker Gender</strong>${escapeHtml(spk.grammatical_gender)} (${escapeHtml(spk.source)})</div>
      <div class="meta-item"><strong>Addressee Gender</strong>${escapeHtml(addr.grammatical_gender)} (${escapeHtml(addr.source)})</div>
      <div class="meta-item"><strong>Neutral Preferred</strong>${spk.neutral_preferred ? "Yes" : "No"}</div>
      <div class="meta-item"><strong>Context Budget</strong>${pkt.total_chars} / ${pkt.budget_limit_chars} chars (~${pkt.estimated_tokens} tok)</div>
    `;

    const clarBox = $("clarification-box");
    if (spk.clarification_needed && spk.clarification_prompt) {
      clarBox.textContent = spk.clarification_prompt;
      clarBox.classList.remove("hidden");
    } else {
      clarBox.classList.add("hidden");
    }

    $("budget-stats").textContent = `${pkt.total_chars} / ${pkt.budget_limit_chars} chars`;
    $("context-json").textContent = JSON.stringify(pkt, null, 2);
    $("prompt-preview").textContent = res.model_input_preview;

    const la = res.linguistic_analysis || {};
    const pr = la.pragmatics || {};
    const gp = la.grammar_plan || {};
    const senses = (la.disambiguated_senses || [])
      .map((s) => `${s.token}→${s.selected_sense_id}`)
      .join(", ");
    $("linguistic-summary").innerHTML = `
      <div class="meta-item"><strong>Intentions</strong>${escapeHtml((pr.intentions || []).join(", ") || "none")}</div>
      <div class="meta-item"><strong>7-Axis Pragmatics</strong>Int:${pr.emotional_intensity ?? 0}/5 · Aggr:${pr.aggression ?? 0}/5 · Prof:${pr.profanity_level ?? 0}/5 · Exp:${pr.sexual_explicitness ?? 0}/5</div>
      <div class="meta-item"><strong>Register &amp; Pronoun</strong>${escapeHtml(la.effective_controls?.effective_register || pr.social_register || "auto")} · <code>${escapeHtml(gp.honorific_pronoun || "tum")}</code></div>
      <div class="meta-item"><strong>Disambiguated Senses</strong>${escapeHtml(senses || "open-vocab / none matched")}</div>
    `;
    $("linguistic-json").textContent = JSON.stringify(la, null, 2);

    if ($("char-scope").value) {
      await refreshScopeDetails($("char-scope").value);
    }
  } catch (err) {
    alert(err.message);
  }
}

async function handleCreateContext() {
  const title = $("ctx-title").value.trim();
  if (!title) return alert("Please enter a title.");
  try {
    const { context } = await api("/contexts", {
      method: "POST",
      body: JSON.stringify({
        level: $("ctx-level").value,
        parent_id: $("ctx-parent").value || null,
        title,
        tone: $("ctx-tone").value.trim(),
        summary: $("ctx-summary").value.trim(),
      }),
    });
    $("ctx-title").value = "";
    $("ctx-summary").value = "";
    await refreshContexts();
    $("active-context").value = context.node_id;
  } catch (err) {
    alert(err.message);
  }
}

async function handleSaveCharacter() {
  const scopeId = $("char-scope").value;
  const name = $("char-name").value.trim();
  if (!scopeId) return alert("Create a top-level context scope first.");
  if (!name) return alert("Enter a character name.");
  try {
    await api("/characters/gender", {
      method: "POST",
      body: JSON.stringify({
        scope_id: scopeId,
        name,
        grammatical_gender: $("char-gender").value,
        lock: true,
      }),
    });
    $("char-name").value = "";
    await refreshScopeDetails(scopeId);
  } catch (err) {
    alert(err.message);
  }
}

async function handleSaveGlossary() {
  const scopeId = $("char-scope").value;
  const term = $("gloss-term").value.trim();
  if (!scopeId) return alert("Create a top-level context scope first.");
  if (!term) return alert("Enter an English term.");
  try {
    await api("/glossary", {
      method: "POST",
      body: JSON.stringify({
        scope_id: scopeId,
        source_term: term,
        preferred_hinglish: $("gloss-pref").value.trim() || term,
        keep_english: $("gloss-keep-en").checked,
      }),
    });
    $("gloss-term").value = "";
    $("gloss-pref").value = "";
    await refreshScopeDetails(scopeId);
  } catch (err) {
    alert(err.message);
  }
}

async function handleCompressContext() {
  const nodeId = $("active-context").value;
  if (!nodeId) return alert("Select an active context on the Translate tab first.");
  try {
    const res = await api(`/contexts/${encodeURIComponent(nodeId)}/compress`, {
      method: "POST",
      body: "{}",
    });
    const count = Object.keys(res.updated_summaries || {}).length;
    alert(`Compressed and rolled up ${count} context level(s).`);
  } catch (err) {
    alert(err.message);
  }
}

async function handleAnalyzeSubtitles() {
  const content = $("sub-content").value.trim();
  if (!content) return alert("Paste or load a subtitle file first.");
  try {
    const data = await api("/subtitles/analyze", {
      method: "POST",
      body: JSON.stringify({
        content,
        context_node_id: $("active-context").value || null,
        max_preview: 40,
      }),
    });
    $("sub-results").classList.remove("hidden");
    const speakerCount = Object.keys(data.speakers || {}).length;
    $("sub-summary").innerHTML = `
      <div class="meta-item"><strong>Total Cues</strong>${data.total_cues}</div>
      <div class="meta-item"><strong>Scene Breaks</strong>${data.detected_scene_breaks}</div>
      <div class="meta-item"><strong>Speakers Found</strong>${speakerCount}</div>
      <div class="meta-item"><strong>Translation Model</strong>${data.model_available ? "Ready" : "Not Trained Yet"}</div>
    `;
    $("sub-preview-list").innerHTML = data.preview_cues
      .map(
        (cue) => `
        <div class="cue-item">
          <div><strong>#${cue.index}</strong> ${escapeHtml(cue.start)} → ${escapeHtml(cue.end)} ${
          cue.scene_break_before ? '<span class="badge">Scene Break</span>' : ""
        }</div>
          ${cue.segments
            .map(
              (s) =>
                `<div>${s.speaker_name ? `<strong>${escapeHtml(s.speaker_name)}:</strong> ` : ""}${escapeHtml(
                  s.text
                )} <em>(gender: ${escapeHtml(s.resolved_gender)})</em></div>`
            )
            .join("")}
        </div>`
      )
      .join("");
  } catch (err) {
    alert(err.message);
  }
}

async function loadKnowledgeSummary() {
  try {
    const data = await api("/knowledge/summary");
    const badge = $("kb-audit-badge");
    badge.textContent = data.audit_all_passed
      ? `Audit PASS (${data.audit_checks})`
      : `Audit Issues (${data.audit_checks})`;
    badge.className = data.audit_all_passed ? "badge badge-ok" : "badge badge-warn";

    const c = data.table_counts || {};
    const l = data.lexicon_by_language || {};
    $("kb-stats").innerHTML = `
      <div class="meta-item"><strong>Multilingual Lexicon</strong>${c.lexical_entries || 0} entries (en:${l.en || 0}, hi:${l.hi || 0}, ur:${l.ur || 0})</div>
      <div class="meta-item"><strong>Senses &amp; Concepts</strong>${c.word_senses || 0} senses · ${c.concepts || 0} concepts</div>
      <div class="meta-item"><strong>Expressions &amp; Ladders</strong>${c.expressions || 0} expressions · ${c.expression_ladders || 0} ladders</div>
      <div class="meta-item"><strong>Context &amp; Contrastive</strong>${c.contextual_examples || 0} contextual · ${c.contrastive_examples || 0} negative</div>
    `;
  } catch (err) {
    $("kb-audit-badge").textContent = "Unavailable";
  }
}

async function handleKnowledgeLookup() {
  const q = $("kb-query").value.trim();
  const out = $("kb-lookup-out");
  if (!q) {
    out.textContent = "Enter a word, Hindi/Urdu script term, or expression to search.";
    return;
  }
  out.textContent = `Searching knowledge base for "${q}"...`;
  try {
    const data = await api(`/knowledge/lookup?q=${encodeURIComponent(q)}`);
    const total =
      (data.lexical_entries?.length || 0) +
      (data.matched_expressions?.length || 0) +
      (data.contextual_examples?.length || 0);
    if (total === 0) {
      out.textContent = `No exact lexical, expression, or contextual matches found for "${q}".`;
      return;
    }
    out.textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    out.textContent = `Lookup error: ${err.message}`;
  }
}

function wireEvents() {
  $("btn-translate").addEventListener("click", handleTranslate);
  $("btn-create-ctx").addEventListener("click", handleCreateContext);
  $("btn-save-char").addEventListener("click", handleSaveCharacter);
  $("btn-save-gloss").addEventListener("click", handleSaveGlossary);
  $("btn-compress-ctx").addEventListener("click", handleCompressContext);
  $("btn-analyze-sub").addEventListener("click", handleAnalyzeSubtitles);
  $("btn-kb-lookup").addEventListener("click", handleKnowledgeLookup);
  $("kb-query").addEventListener("keydown", (e) => {
    if (e.key === "Enter") handleKnowledgeLookup();
  });
  $("char-scope").addEventListener("change", (e) => refreshScopeDetails(e.target.value));

  $("sub-file").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    $("sub-content").value = await file.text();
  });
}

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("./sw.js").catch(() => {});
}

setupTabs();
wireEvents();
loadHealth();
refreshContexts();
loadKnowledgeSummary();
