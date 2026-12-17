/* Drug Consumption RAG – frontend (no build step, no dependencies). */
(() => {
  "use strict";

  // ------------------------------------------------------------------ i18n
  const I18N = {
    en: {
      title: "Drug Consumption Survey",
      subtitle: "RAG assistant · Gemini · grounded answers with sources",
      settings: "Settings", tabChat: "Chat", tabInspector: "Retrieval inspector", tabAbout: "About the data",
      welcomeTitle: "Ask anything about the survey",
      welcomeText: "1,885 respondents · demographics · 7 personality scores · use of 19 substances. Every answer cites its sources as [S1], [S2]…",
      placeholder: "Ask a question about the dataset…", send: "Send",
      hint: "Enter to send · Shift+Enter for a new line",
      inspectorTitle: "Retrieval inspector",
      inspectorText: "Runs only the vector search (no answer generation) so you can see exactly which chunks a question retrieves and how similar they are.",
      inspectorPlaceholder: "e.g. heroin use among people aged 18-24", search: "Search",
      similarityNote: "Similarity = cosine similarity between the question and chunk embeddings (vectors are normalised; 1 = same direction).",
      accessCode: "Access code", model: "Gemini model", topK: "Respondent records (Top-K)", summaryK: "Statistics chunks",
      threshold: "Relevance threshold", scope: "Search in", scopeAll: "Records + statistics",
      scopeRecords: "Respondent records only", scopeSummaries: "Dataset statistics only",
      filters: "Filters (respondent records)", reset: "Reset to defaults", clear: "Clear conversation",
      sources: (n) => `Sources (${n} chunk${n === 1 ? "" : "s"})`, similarity: "similarity",
      thinking: "Searching the data and asking Gemini…", searching: "Searching…",
      dropped: (n) => `${n} more chunk(s) were below the relevance threshold.`,
      idsDetected: (ids) => `Respondent ID detected: ${ids.join(", ")} (used as a filter).`,
      networkError: "Could not reach the server. Check your connection and try again.",
      noIndex: "The vector index is not deployed yet. Run build_index.py locally and commit data/index/ (see README).",
      noKey: "GEMINI_API_KEY is not set on the server. Add it in Vercel → Settings → Environment Variables and redeploy.",
      accessNeeded: "This deployment needs an access code. Enter it in Settings.",
      noResults: "No chunks passed the threshold.", rank: "#", source: "Source", type: "Type",
      belowThreshold: "Below threshold",
      examples: [
        "What share of respondents never used heroin?",
        "How often has respondent 12 used cannabis?",
        "Is last-year cannabis use more common among men or women?",
        "Do last-year cocaine users score higher on sensation seeking?",
        "How many people claimed to use the fictitious drug Semeron?",
      ],
      about: {
        heading: "About the data and this system",
        records: "Respondents", columns: "Columns", documents: "Documents", chunks: "Indexed chunks",
        model: "Embedding model", dims: "Dimensions", built: "Index built",
        headerFix: "Header correction applied: four substance columns in the CSV were mislabelled and were corrected:",
        missingIds: "Respondent IDs absent from the file:",
        docTypes: "Document types",
        how: "How it works: every respondent row is one document (demographics, personality scores, use of all 19 substances). 66 extra documents hold statistics computed from all respondents (usage distributions, breakdowns by gender/age/education/country/ethnicity, personality averages, data quality, codebook). The documents were embedded once with the Gemini Embedding API; each question is embedded the same way and matched by cosine similarity, and Gemini answers only from the retrieved passages.",
        limits: "Limits: a self-selected online sample (mostly UK and USA); associations are not causes; personality values are standardised scores.",
        notLoaded: "Index not loaded",
      },
    },
    ar: {
      title: "استبيان تعاطي المواد",
      subtitle: "مساعد RAG · Gemini · إجابات موثّقة بالمصادر",
      settings: "الإعدادات", tabChat: "المحادثة", tabInspector: "فاحص الاسترجاع", tabAbout: "عن البيانات",
      welcomeTitle: "اسأل أي سؤال عن الاستبيان",
      welcomeText: "1,885 مشاركاً · بيانات ديموغرافية · 7 درجات للشخصية · استخدام 19 مادة. كل إجابة تذكر مصادرها مثل [S1] و[S2]…",
      placeholder: "اكتب سؤالك عن البيانات…", send: "إرسال",
      hint: "Enter للإرسال · Shift+Enter لسطر جديد",
      inspectorTitle: "فاحص الاسترجاع",
      inspectorText: "يشغّل البحث المتجهي فقط (دون توليد إجابة) لترى المقاطع التي يسترجعها السؤال ومدى تشابهها.",
      inspectorPlaceholder: "مثال: تعاطي الهيروين بين من أعمارهم 18-24", search: "بحث",
      similarityNote: "التشابه = تشابه جيب التمام بين متجه السؤال ومتجه المقطع (المتجهات مُطبَّعة؛ 1 = الاتجاه نفسه).",
      accessCode: "رمز الدخول", model: "نموذج Gemini", topK: "سجلات المشاركين (Top-K)", summaryK: "مقاطع الإحصاءات",
      threshold: "حد الصلة", scope: "البحث في", scopeAll: "السجلات + الإحصاءات",
      scopeRecords: "سجلات المشاركين فقط", scopeSummaries: "إحصاءات البيانات فقط",
      filters: "عوامل التصفية (سجلات المشاركين)", reset: "استعادة الافتراضي", clear: "مسح المحادثة",
      sources: (n) => `المصادر (${n})`, similarity: "التشابه",
      thinking: "جارٍ البحث في البيانات وسؤال Gemini…", searching: "جارٍ البحث…",
      dropped: (n) => `${n} مقطعاً إضافياً جاء دون حد الصلة.`,
      idsDetected: (ids) => `تم التعرف على رقم المشارك: ${ids.join("، ")} (استُخدم كعامل تصفية).`,
      networkError: "تعذّر الوصول إلى الخادم. تحقق من الاتصال وحاول مجدداً.",
      noIndex: "فهرس المتجهات غير منشور بعد. شغّل build_index.py محلياً وأضف المجلد data/index/ إلى المستودع (راجع README).",
      noKey: "لم يتم ضبط GEMINI_API_KEY على الخادم. أضفه في Vercel ← Settings ← Environment Variables ثم أعد النشر.",
      accessNeeded: "يتطلب هذا الموقع رمز دخول. أدخله في الإعدادات.",
      noResults: "لا توجد مقاطع فوق حد الصلة.", rank: "#", source: "المصدر", type: "النوع",
      belowThreshold: "دون حد الصلة",
      examples: [
        "ما نسبة المشاركين الذين لم يستخدموا الهيروين أبداً؟",
        "كم مرة استخدم المشارك رقم 12 القنب؟",
        "هل استخدام القنب في السنة الأخيرة أكثر شيوعاً بين الرجال أم النساء؟",
        "هل يسجّل متعاطو الكوكايين درجات أعلى في البحث عن الإثارة؟",
        "كم عدد من ادّعوا تعاطي المخدر الوهمي Semeron؟",
      ],
      about: {
        heading: "عن البيانات وهذا النظام",
        records: "المشاركون", columns: "الأعمدة", documents: "المستندات", chunks: "المقاطع المفهرسة",
        model: "نموذج التضمين", dims: "الأبعاد", built: "تاريخ بناء الفهرس",
        headerFix: "تم تصحيح عناوين الأعمدة: أربعة أعمدة للمواد في ملف CSV كانت بعناوين خاطئة وتم تصحيحها:",
        missingIds: "أرقام مشاركين غير موجودة في الملف:",
        docTypes: "أنواع المستندات",
        how: "طريقة العمل: كل صف مشارك هو مستند واحد (البيانات الديموغرافية، درجات الشخصية، واستخدام المواد التسع عشرة). وهناك 66 مستنداً إضافياً تحتوي إحصاءات محسوبة من جميع المشاركين. تم حساب متجهات المستندات مرة واحدة باستخدام Gemini Embedding API، ويُحوَّل كل سؤال بالطريقة نفسها ويُطابَق بتشابه جيب التمام، ثم يجيب Gemini اعتماداً على المقاطع المسترجعة فقط.",
        limits: "حدود: عيّنة إلكترونية اختيارية (معظمها من المملكة المتحدة والولايات المتحدة)؛ الارتباط لا يعني السببية؛ قيم الشخصية درجات معيارية.",
        notLoaded: "الفهرس غير محمّل",
      },
    },
  };

  const FIELD_LABELS = {
    en: { gender: "Gender", age_group: "Age group", country: "Country", education: "Education", ethnicity: "Ethnicity" },
    ar: { gender: "الجنس", age_group: "الفئة العمرية", country: "الدولة", education: "التعليم", ethnicity: "العرق" },
  };

  // ------------------------------------------------------------------ state
  const store = {
    get(key, fallback) {
      try { const v = localStorage.getItem("rag:" + key); return v === null ? fallback : JSON.parse(v); }
      catch { return fallback; }
    },
    set(key, value) { try { localStorage.setItem("rag:" + key, JSON.stringify(value)); } catch { /* ignore */ } },
  };

  const state = {
    lang: store.get("lang", (navigator.language || "en").toLowerCase().startsWith("ar") ? "ar" : "en"),
    meta: null,
    defaults: { top_k: 6, summary_k: 3, threshold: 0.45 },
    settings: store.get("settings", {}),
    history: store.get("history", []), // [{role, content, data?}]
    busy: false,
  };

  const $ = (id) => document.getElementById(id);
  const t = (key, ...args) => {
    const v = I18N[state.lang][key];
    return typeof v === "function" ? v(...args) : v;
  };

  // ------------------------------------------------------------------ helpers
  const escapeHtml = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const hasArabic = (s) => /[؀-ۿ]/.test(s || "");

  function inlineMarkdown(escaped) {
    return escaped
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[\s(])\*([^*\s][^*]*)\*(?=[\s).,!?:;]|$)/g, "$1<em>$2</em>")
      // [S1] / [S1][S3] / [S1, S2] → clickable citation chips
      .replace(/\[((?:S\d+)(?:\s*[,،]\s*S\d+)*)\]/g, (_, group) =>
        group.split(/\s*[,،]\s*/).map((l) => `<button type="button" class="cite" data-label="${l}">${l}</button>`).join(""));
  }

  /** Small, safe Markdown subset: paragraphs, lists, headings, bold/italic/code, citations. */
  function renderMarkdown(text) {
    const lines = escapeHtml(text).split(/\r?\n/);
    const out = [];
    let list = null;
    let para = [];
    const flushPara = () => { if (para.length) { out.push(`<p>${inlineMarkdown(para.join("<br>"))}</p>`); para = []; } };
    const closeList = () => { if (list) { out.push(`</${list}>`); list = null; } };
    for (const raw of lines) {
      const line = raw.trimEnd();
      let m;
      if (!line.trim()) { flushPara(); closeList(); continue; }
      if ((m = line.match(/^#{1,4}\s+(.*)$/))) { flushPara(); closeList(); out.push(`<h4>${inlineMarkdown(m[1])}</h4>`); continue; }
      if ((m = line.match(/^\s*[-*•]\s+(.*)$/))) {
        flushPara(); if (list !== "ul") { closeList(); out.push("<ul>"); list = "ul"; }
        out.push(`<li>${inlineMarkdown(m[1])}</li>`); continue;
      }
      if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
        flushPara(); if (list !== "ol") { closeList(); out.push("<ol>"); list = "ol"; }
        out.push(`<li>${inlineMarkdown(m[1])}</li>`); continue;
      }
      closeList(); para.push(line);
    }
    flushPara(); closeList();
    return out.join("");
  }

  async function api(path, body) {
    const headers = { "Content-Type": "application/json" };
    const code = state.settings.access_code;
    if (code) headers["X-Access-Code"] = code;
    let res;
    try {
      res = await fetch(path, body === undefined ? { headers } : { method: "POST", headers, body: JSON.stringify(body) });
    } catch {
      throw Object.assign(new Error(t("networkError")), { code: "network" });
    }
    let data = {};
    try { data = await res.json(); } catch { /* non-JSON error page */ }
    if (!res.ok) {
      const code2 = data.code || `http_${res.status}`;
      const msg = code2 === "access_code" ? t("accessNeeded")
        : code2 === "index_missing" ? t("noIndex")
        : code2 === "no_api_key" ? t("noKey")
        : (data.error || data.detail?.[0]?.msg || `HTTP ${res.status}`);
      throw Object.assign(new Error(msg), { code: code2 });
    }
    return data;
  }

  // ------------------------------------------------------------------ language
  function applyLanguage() {
    const lang = state.lang;
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const v = I18N[lang][el.dataset.i18n];
      if (typeof v === "string") el.textContent = v;
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      el.placeholder = I18N[lang][el.dataset.i18nPlaceholder];
    });
    $("langToggle").textContent = lang === "ar" ? "English" : "عربي";
    document.title = `${t("title")} – RAG`;
    renderExamples();
    renderFilters();
    renderAbout();
    renderConversation();
  }

  function renderExamples() {
    const box = $("examples");
    box.innerHTML = "";
    for (const q of t("examples")) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "chip"; b.textContent = q; b.dir = "auto";
      b.addEventListener("click", () => { $("question").value = q; ask(); });
      box.appendChild(b);
    }
  }

  // ------------------------------------------------------------------ settings
  function currentOptions() {
    const s = state.settings, d = state.defaults;
    return {
      top_k: s.top_k ?? d.top_k,
      summary_k: s.summary_k ?? d.summary_k,
      threshold: s.threshold ?? d.threshold,
      scope: s.scope || "all",
      filters: s.filters || {},
    };
  }

  function syncSettingsUI() {
    const o = currentOptions();
    $("topK").value = o.top_k; $("topKVal").textContent = o.top_k;
    $("summaryK").value = o.summary_k; $("summaryKVal").textContent = o.summary_k;
    $("threshold").value = o.threshold; $("thresholdVal").textContent = Number(o.threshold).toFixed(2);
    $("scope").value = o.scope;
    $("accessCode").value = state.settings.access_code || "";
    if (state.settings.model) $("model").value = state.settings.model;
  }

  function saveSettings() { store.set("settings", state.settings); }

  function bindSettings() {
    const bindRange = (id, key, fmt = (v) => v) => {
      $(id).addEventListener("input", (e) => {
        state.settings[key] = Number(e.target.value);
        $(id + "Val").textContent = fmt(Number(e.target.value));
        saveSettings();
      });
    };
    bindRange("topK", "top_k");
    bindRange("summaryK", "summary_k");
    bindRange("threshold", "threshold", (v) => v.toFixed(2));
    $("scope").addEventListener("change", (e) => { state.settings.scope = e.target.value; saveSettings(); });
    $("model").addEventListener("change", (e) => { state.settings.model = e.target.value; saveSettings(); });
    $("accessCode").addEventListener("change", (e) => {
      state.settings.access_code = e.target.value.trim(); saveSettings(); loadModels();
    });
    $("resetSettings").addEventListener("click", () => {
      const code = state.settings.access_code;
      state.settings = code ? { access_code: code } : {};
      saveSettings(); syncSettingsUI(); renderFilters();
    });
    $("clearChat").addEventListener("click", () => {
      state.history = []; store.set("history", []); renderConversation(); closeDrawer();
    });
    const open = () => {
      $("settings").hidden = false; $("scrim").hidden = false; $("settingsToggle").setAttribute("aria-expanded", "true");
    };
    $("settingsToggle").addEventListener("click", open);
    $("settingsClose").addEventListener("click", closeDrawer);
    $("scrim").addEventListener("click", closeDrawer);
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });
  }

  function closeDrawer() {
    $("settings").hidden = true; $("scrim").hidden = true; $("settingsToggle").setAttribute("aria-expanded", "false");
  }

  function renderFilters() {
    const box = $("filterGroups");
    const options = state.meta?.index?.filter_options || {};
    box.innerHTML = "";
    const filters = state.settings.filters || {};
    for (const [field, values] of Object.entries(options)) {
      const group = document.createElement("div");
      group.className = "filter-group";
      group.innerHTML = `<h4>${escapeHtml(FIELD_LABELS[state.lang][field] || field)}</h4>`;
      for (const value of values) {
        const id = `f-${field}-${value}`.replace(/[^\w-]/g, "_");
        const label = document.createElement("label");
        label.innerHTML = `<input type="checkbox" id="${id}"> <span dir="ltr">${escapeHtml(value)}</span>`;
        const cb = label.querySelector("input");
        cb.checked = (filters[field] || []).includes(value);
        cb.addEventListener("change", () => {
          const f = state.settings.filters || (state.settings.filters = {});
          const set = new Set(f[field] || []);
          cb.checked ? set.add(value) : set.delete(value);
          if (set.size) f[field] = [...set]; else delete f[field];
          saveSettings();
        });
        group.appendChild(label);
      }
      box.appendChild(group);
    }
  }

  async function loadModels() {
    const select = $("model");
    let models = state.meta?.models || [];
    let def = state.meta?.default_model || models[0];
    try {
      const data = await api("/api/models");
      models = data.models?.length ? data.models : models;
      def = data.default || def;
    } catch { /* keep suggestions */ }
    select.innerHTML = "";
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m; opt.textContent = m + (m === def ? " ★" : "");
      select.appendChild(opt);
    }
    select.value = state.settings.model && models.includes(state.settings.model) ? state.settings.model : def;
    select.disabled = !!state.meta?.model_choice_locked && models.length < 2;
  }

  // ------------------------------------------------------------------ chat rendering
  function sourceCard(src) {
    const div = document.createElement("div");
    div.className = "source";
    div.dataset.label = src.label;
    const meta = src.metadata || {};
    const tags = [src.doc_type, meta.age_group, meta.gender, meta.country].filter(Boolean).map(escapeHtml).join(" · ");
    const pct = Math.max(0, Math.min(100, Math.round(src.similarity * 100)));
    div.innerHTML = `
      <div class="source-head">
        <span class="badge">${escapeHtml(src.label)}</span>
        <span class="doc-id">${escapeHtml(src.doc_id)}</span>
        <span class="tag">${tags}</span>
        <span class="sim" title="${escapeHtml(t("similarityNote"))}">${escapeHtml(t("similarity"))} ${src.similarity.toFixed(3)}
          <span class="simbar"><i style="width:${pct}%"></i></span></span>
      </div>
      <pre>${escapeHtml(src.text)}</pre>`;
    return div;
  }

  function messageEl(role, html, extraClass = "") {
    const wrap = document.createElement("div");
    wrap.className = `msg ${role} ${extraClass}`.trim();
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.dir = "auto";
    bubble.innerHTML = html;
    wrap.appendChild(bubble);
    return { wrap, bubble };
  }

  function renderAssistant(entry) {
    const data = entry.data || {};
    const { wrap, bubble } = messageEl("assistant", renderMarkdown(entry.content), entry.error ? "error" : "");
    bubble.dir = hasArabic(entry.content) ? "rtl" : "auto";
    const metaBits = [];
    if (data.model) metaBits.push(data.model);
    if (data.timing) metaBits.push(`${data.timing.retrieval_s}s + ${data.timing.generation_s}s`);
    if (data.respondent_ids?.length) metaBits.push(t("idsDetected", data.respondent_ids));
    if (data.dropped_below_threshold) metaBits.push(t("dropped", data.dropped_below_threshold));
    if (metaBits.length) {
      const m = document.createElement("div");
      m.className = "meta-line"; m.textContent = metaBits.join(" · ");
      bubble.appendChild(m);
    }
    const sources = data.sources || [];
    if (sources.length) {
      const details = document.createElement("details");
      details.className = "sources";
      details.innerHTML = `<summary>${escapeHtml(t("sources", sources.length))}</summary>`;
      sources.forEach((s) => details.appendChild(sourceCard(s)));
      bubble.appendChild(details);
      bubble.addEventListener("click", (e) => {
        const btn = e.target.closest(".cite");
        if (!btn) return;
        details.open = true;
        const card = details.querySelector(`.source[data-label="${btn.dataset.label}"]`);
        if (card) {
          card.scrollIntoView({ behavior: "smooth", block: "center" });
          card.classList.add("flash");
          setTimeout(() => card.classList.remove("flash"), 1600);
        }
      });
    }
    return wrap;
  }

  function renderConversation() {
    const box = $("messages");
    box.querySelectorAll(".msg").forEach((n) => n.remove());
    $("welcome").hidden = state.history.length > 0;
    for (const entry of state.history) {
      box.appendChild(entry.role === "user"
        ? messageEl("user", escapeHtml(entry.content)).wrap
        : renderAssistant(entry));
    }
  }

  function scrollToBottom() { window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" }); }

  // ------------------------------------------------------------------ ask
  async function ask() {
    const input = $("question");
    const question = input.value.trim();
    if (!question || state.busy) return;
    state.busy = true; $("send").disabled = true;
    input.value = ""; autoGrow();

    const historyForApi = state.history.slice(-6).map(({ role, content }) => ({ role, content }));
    state.history.push({ role: "user", content: question });
    renderConversation();
    const pending = messageEl("assistant", `<span class="typing"><i></i><i></i><i></i> ${escapeHtml(t("thinking"))}</span>`);
    $("messages").appendChild(pending.wrap);
    scrollToBottom();

    try {
      const data = await api("/api/chat", {
        question, history: historyForApi, model: $("model").value || null, ...currentOptions(),
      });
      state.history.push({ role: "assistant", content: data.answer, error: !!data.error, data });
    } catch (err) {
      state.history.push({ role: "assistant", content: err.message, error: true, data: {} });
      if (err.code === "access_code") { $("accessField").hidden = false; }
    } finally {
      state.history = state.history.slice(-40);
      store.set("history", state.history);
      state.busy = false; $("send").disabled = false;
      renderConversation(); scrollToBottom(); input.focus();
    }
  }

  function autoGrow() {
    const el = $("question");
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 180) + "px";
  }

  // ------------------------------------------------------------------ inspector
  async function inspect(e) {
    e.preventDefault();
    const q = $("inspectorQuery").value.trim();
    const out = $("inspectorResults");
    if (!q) return;
    out.innerHTML = `<p class="muted">${escapeHtml(t("searching"))}</p>`;
    try {
      const data = await api("/api/retrieve", { question: q, ...currentOptions() });
      out.innerHTML = "";
      const info = document.createElement("p");
      info.className = "muted small";
      info.textContent = `${data.sources.length} · ${data.seconds}s · threshold ${Number(data.threshold).toFixed(2)}`
        + (data.respondent_ids?.length ? ` · ${t("idsDetected", data.respondent_ids)}` : "");
      out.appendChild(info);
      if (!data.sources.length) out.insertAdjacentHTML("beforeend", `<p>${escapeHtml(t("noResults"))}</p>`);
      data.sources.forEach((s) => out.appendChild(sourceCard(s)));
      if (data.dropped?.length) {
        const rows = data.dropped.map((d) => `<tr><td class="doc-id">${escapeHtml(d.doc_id)}</td><td dir="ltr">${d.similarity.toFixed(3)}</td></tr>`).join("");
        out.insertAdjacentHTML("beforeend", `<details class="sources"><summary>${escapeHtml(t("belowThreshold"))} (${data.dropped.length})</summary><table><tbody>${rows}</tbody></table></details>`);
      }
    } catch (err) {
      out.innerHTML = `<p class="notice">${escapeHtml(err.message)}</p>`;
    }
  }

  // ------------------------------------------------------------------ about
  function renderAbout() {
    const box = $("aboutContent");
    const a = I18N[state.lang].about;
    const idx = state.meta?.index;
    if (!idx) { box.innerHTML = `<h2>${escapeHtml(a.heading)}</h2><p class="muted">…</p>`; return; }
    if (!idx.loaded) {
      box.innerHTML = `<h2>${escapeHtml(a.heading)}</h2><p class="notice">${escapeHtml(a.notLoaded)}: ${escapeHtml(idx.error || "")}</p><p>${escapeHtml(a.how)}</p>`;
      return;
    }
    const stat = (label, value) => `<div class="stat"><b>${escapeHtml(value ?? "—")}</b><span>${escapeHtml(label)}</span></div>`;
    const fix = idx.header_corrections && Object.keys(idx.header_corrections).length
      ? `<div class="notice">${escapeHtml(a.headerFix)}<ul dir="ltr">${Object.entries(idx.header_corrections)
          .map(([from, to]) => `<li>“${escapeHtml(from)}” → <b>${escapeHtml(to)}</b></li>`).join("")}</ul></div>` : "";
    const types = Object.entries(idx.doc_type_counts || {})
      .map(([k, v]) => `<tr><td class="doc-id">${escapeHtml(k)}</td><td dir="ltr">${v}</td></tr>`).join("");
    box.innerHTML = `
      <h2>${escapeHtml(a.heading)}</h2>
      <div class="stats">
        ${stat(a.records, idx.dataset_rows?.toLocaleString("en"))}
        ${stat(a.columns, idx.dataset_columns)}
        ${stat(a.documents, idx.documents?.toLocaleString("en"))}
        ${stat(a.chunks, idx.chunks?.toLocaleString("en"))}
        ${stat(a.model, idx.embedding_model)}
        ${stat(a.dims, idx.dimension)}
        ${stat(a.built, (idx.created_at || "").replace("T", " ").replace("+00:00", " UTC"))}
      </div>
      ${fix}
      ${idx.missing_ids?.length ? `<p>${escapeHtml(a.missingIds)} <span dir="ltr">${idx.missing_ids.join(", ")}</span></p>` : ""}
      <p>${escapeHtml(a.how)}</p>
      <p class="muted">${escapeHtml(a.limits)}</p>
      <p class="muted small">${escapeHtml(t("similarityNote"))}</p>
      <h3 class="small">${escapeHtml(a.docTypes)}</h3>
      <table><tbody>${types}</tbody></table>`;
  }

  // ------------------------------------------------------------------ tabs & boot
  function bindTabs() {
    document.querySelectorAll(".tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((x) => { x.classList.toggle("active", x === tab); x.setAttribute("aria-selected", x === tab); });
        document.querySelectorAll(".panel").forEach((p) => { p.hidden = p.id !== `tab-${tab.dataset.tab}`; });
      });
    });
  }

  function showBanner() {
    const m = state.meta;
    const banner = $("banner");
    const msgs = [];
    if (m && !m.index?.loaded) msgs.push(t("noIndex"));
    if (m && !m.has_api_key) msgs.push(t("noKey"));
    banner.hidden = !msgs.length;
    banner.textContent = msgs.join(" ");
    $("accessField").hidden = !(m?.access_code_required);
  }

  async function boot() {
    bindTabs();
    bindSettings();
    $("composer").addEventListener("submit", (e) => { e.preventDefault(); ask(); });
    $("question").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(); }
    });
    $("question").addEventListener("input", autoGrow);
    $("inspectorForm").addEventListener("submit", inspect);
    $("langToggle").addEventListener("click", () => {
      state.lang = state.lang === "ar" ? "en" : "ar"; store.set("lang", state.lang); applyLanguage(); showBanner();
    });

    applyLanguage();
    try {
      state.meta = await api("/api/meta");
      Object.assign(state.defaults, state.meta.defaults || {});
    } catch (err) {
      $("banner").hidden = false; $("banner").textContent = err.message;
    }
    syncSettingsUI();
    renderFilters();
    renderAbout();
    showBanner();
    await loadModels();
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
