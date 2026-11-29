// Profiloe front end. It only calls the API and renders predict() output; all scoring happens server side.
// API_BASE comes from /static/config.js: empty when the API serves this page itself, the backend URL when
// the page is hosted elsewhere (e.g. Firebase Hosting in front of an Azure backend).
const API_BASE = (window.PROFILOE_API || "").replace(/\/$/, "");
const _fetch = window.fetch.bind(window);
const fetch = (u, o) => _fetch(typeof u === "string" && u.startsWith("/api") ? API_BASE + u : u, o);
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const STATUS = { MATCHED: "MATCHED", NOT_FOUND: "NOT FOUND", MISSING_INFO: "MISSING INFO", CONFIRMED_MISMATCH: "MISMATCH", NO_REQUIREMENT_STATED: "NOT REQUIRED" };
const GROUPS = { skills: "Skills match", experience: "Experience fit", education: "Education fit", semantic: "Semantic relevance", context: "Field / context", embedding_fit: "Overall meaning" };
const HKEY = "profiloe.history.v1";
const state = { pair: null, result: null, demo: false, mode: "text", file: null, rfiles: [], ledgerFilter: "ALL", wfMode: "groups", ready: false };

async function postJSON(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return readJSON(r);
}
// A dropped request (server restart, proxy timeout) has an empty or HTML body: say so plainly instead of a JSON parse error.
async function readJSON(r) {
  const text = await r.text();
  try { return JSON.parse(text); }
  catch {
    throw new Error(r.status === 413 ? "That file is too large (max 5 MB)."
      : `The server didn't send a result (HTTP ${r.status}). It may have been waking up or restarting; please try again in a moment.`);
  }
}
function guessName(resume, fallback = "Candidate") {
  const line = (resume || "").split("\n").map((l) => l.trim()).find(Boolean) || "";
  return /^([A-Z][a-zA-Z.'-]*)(\s[A-Z][a-zA-Z.'-]*){0,3}$/.test(line) ? line : fallback;
}
function countUp(el, to, ms = 1300) {
  const t0 = performance.now();
  const step = (t) => { const p = Math.min(1, (t - t0) / ms); el.textContent = Math.round(to * (1 - Math.pow(1 - p, 3))); if (p < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
  setTimeout(() => { el.textContent = Math.round(to); }, ms + 150); // background tabs pause rAF: always land on the true value
}
function md(text) {
  const lines = esc(text).split("\n"); let html = "", list = null;
  const close = () => { if (list) { html += `</${list}>`; list = null; } };
  for (const raw of lines) {
    const l = raw.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
    if (/^- /.test(l)) { if (list !== "ul") { close(); html += "<ul>"; list = "ul"; } html += `<li>${l.slice(2)}</li>`; }
    else if (/^\d+\. /.test(l)) { if (list !== "ol") { close(); html += "<ol>"; list = "ol"; } html += `<li>${l.replace(/^\d+\. /, "")}</li>`; }
    else { close(); html += `<div>${l}</div>`; }
  }
  close(); return html;
}

/* ---------------- views ---------------- */
const VIEW_NAMES = { analyze: "Analyze", ledger: "Evidence ledger", ask: "Ask Profiloe", rank: "Rank candidates", history: "History", insights: "Model insights" };
function setView(v, scroll = false) {
  $$("[data-pane]").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== v));
  $$(".navbtn[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
  $("#crumb").textContent = VIEW_NAMES[v] || v;
  if (v === "history") renderHistory();
  if (v === "insights") loadInsights();
  if (v === "ask" && !$("#chat").children.length) greetChat();
  if (scroll) $("#app").scrollIntoView({ behavior: "smooth", block: "start" });
}
$$(".navbtn[data-view]").forEach((b) => (b.onclick = () => setView(b.dataset.view)));
$$("[data-go]").forEach((a) => a.addEventListener("click", () => setView(a.dataset.go)));
document.addEventListener("click", (e) => {
  const link = e.target.closest("[data-view-link]"); if (link) setView(link.dataset.viewLink);
  const q = e.target.closest("[data-ask]"); if (q) { setView("ask"); askQuestion(q.dataset.ask); }
});
$("#newbtn").onclick = () => {
  setView("analyze"); $("#inputcard").classList.remove("hidden");
  $("#inputcard").scrollIntoView({ behavior: "smooth", block: "center" }); setTimeout(() => $("#resume").focus(), 400);
};

/* ---------------- health, insights, examples ---------------- */
async function pollHealth() {
  try {
    const h = await (await fetch("/api/health")).json();
    if (h.model_ready) {
      state.ready = true; $("#sdot").classList.add("ok"); $("#stext").textContent = "Model ready";
      $("#aicard").classList.toggle("hidden", h.ai_suggestions === false);
      if (!state.result) runDemo();
      return;
    }
  } catch { $("#stext").textContent = "API offline"; }
  setTimeout(pollHealth, 1500);
}
let insightsCache = null;
async function getInsights() {
  if (!insightsCache) insightsCache = await (await fetch("/api/insights")).json();
  return insightsCache;
}
async function fillNumbers() {
  try {
    const i = await getInsights();
    const set = (k, v) => $$(`[data-k="${k}"]`).forEach((el) => (el.textContent = v));
    set("test", i.test.macro_f1?.toFixed(2)); set("strict", i.strict.macro_f1?.toFixed(3));
    set("kw", i.keyword_baseline_macro_f1?.toFixed(2)); set("cov", `${(i.conformal.coverage_test * 100).toFixed(1)}%`);
    set("name", i.name_change_max_delta ?? "–");
    set("rank", i.ranking_challenge.row_top1 != null ? `${Math.round(i.ranking_challenge.row_top1 * 7)}/7` : "–");
    set("lat", i.latency_median_ms ? `~${(i.latency_median_ms / 1000).toFixed(1)} s` : "–");
  } catch { /* numbers are decoration; the app works without them */ }
}
async function loadExamples() {
  try {
    const ex = await (await fetch("/api/examples")).json();
    state.examples = ex;
    const add = (label, r, j) => {
      const b = document.createElement("button"); b.className = "ex"; b.type = "button"; b.textContent = label;
      b.onclick = () => { setMode("text"); $("#resume").value = r; $("#jd").value = j; };
      $("#examples").appendChild(b);
    };
    ["java_developer", "data_analyst", "nurse"].forEach((k) => ex[k] && add(k.replace("_", " "), ex[k].resume, ex[k].job_description));
    if (ex.chef && ex.data_analyst) add("mismatch", ex.chef.resume, ex.data_analyst.job_description);
    if (ex.data_analyst) add("skill list", ex.data_analyst.resume, "data anyasis, machine learning, sql, ai");
  } catch { /* optional */ }
}
async function runDemo() {
  if (!state.examples) { setTimeout(runDemo, 500); return; }
  const e = state.examples.java_developer; if (!e) return;
  const r = await postJSON("/api/predict", { resume: e.resume, job_description: e.job_description });
  if (state.result) return; // the user started their own analysis meanwhile
  state.demo = true; state.pair = { resume: e.resume, job_description: e.job_description };
  render(r);
}

/* ---------------- input ---------------- */
function setMode(m) {
  state.mode = m;
  $$(".seg [data-mode]").forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
  $("#resume").classList.toggle("hidden", m !== "text"); $("#drop").classList.toggle("hidden", m !== "pdf");
}
$$(".seg [data-mode]").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
function wireDrop(zone, input, onFiles) {
  input.onchange = (e) => onFiles([...e.target.files]);
  ["dragenter", "dragover"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove("drag"); }));
  zone.addEventListener("drop", (e) => onFiles([...e.dataTransfer.files]));
}
wireDrop($("#drop"), $("#file"), (fs) => {
  state.file = fs[0] || null;
  $("#fname").textContent = state.file ? `${state.file.name} · ${(state.file.size / 1024).toFixed(0)} KB` : "PDF, Word (.docx), ODT, RTF, HTML, MD or TXT, up to 5 MB";
  $("#drop").classList.toggle("has", !!state.file);
});

let stepTimer = null;
function steps(on) {
  const items = $$("#steps span"); clearInterval(stepTimer);
  if (!on) { items.forEach((s) => { s.classList.remove("on"); s.classList.add("done"); }); setTimeout(() => items.forEach((s) => s.classList.remove("done")), 1500); return; }
  items.forEach((s) => s.classList.remove("on", "done")); let i = 0; items[0].classList.add("on");
  stepTimer = setInterval(() => { if (i < items.length - 1) { items[i].classList.replace("on", "done"); items[++i].classList.add("on"); } }, 380);
}
$("#run").onclick = async () => {
  const jd = $("#jd").value, btn = $("#run");
  btn.disabled = true; btn.classList.add("loading"); btn.textContent = "Analyzing…"; steps(true);
  try {
    let data, resumeText;
    if (state.mode === "pdf") {
      if (!state.file) throw new Error("Choose a resume file first.");
      const fd = new FormData(); fd.append("file", state.file); fd.append("job_description", jd);
      data = await readJSON(await fetch("/api/predict_file", { method: "POST", body: fd }));
      resumeText = data.resume_text;
    } else {
      resumeText = $("#resume").value;
      data = await postJSON("/api/predict", { resume: resumeText, job_description: jd });
    }
    state.demo = false; state.pair = data.status === "ok" ? { resume: resumeText, job_description: jd } : null;
    render(data);
    if (data.status === "ok") saveHistory(data);
  } catch (e) {
    render({ status: "error", error: { code: "NO_RESULT", message: e.message } });
  } finally { steps(false); btn.disabled = false; btn.classList.remove("loading"); btn.textContent = "Analyze match"; }
};

/* ---------------- render one prediction ---------------- */
function mandatoryCoverage(d) {
  const mand = [...d.matched_skills.filter((m) => m.importance === "mandatory"),
                ...d.missing_mandatory_requirements.filter((m) => m.type === "skill" || m.type === "unfamiliar")];
  return { got: d.matched_skills.filter((m) => m.importance === "mandatory").length, total: mand.length };
}
function allRequirements(d) {
  const rows = [...d.matched_skills, ...d.missing_mandatory_requirements, ...d.missing_preferred_skills];
  const seen = new Set();
  return rows.filter((r) => { const k = r.requirement + "|" + r.importance; if (seen.has(k)) return false; seen.add(k); return true; });
}
function evidenceText(r) {
  if (r.status === "MATCHED") return r.evidence_in_resume ? `“${esc(r.evidence_in_resume)}”` : "matched";
  if (r.status === "NOT_FOUND") return "not shown in the resume";
  return esc(r.evidence_in_resume || "");
}

function render(d) {
  state.result = d;
  resetAI();
  const INFO = new Set(["JD_IS_SKILL_LIST"]);  // notes that explain the result rather than flag a problem
  $("#warnings").innerHTML = (d.warnings || []).map((w) => INFO.has(w.code) ? `<div class="warn info">ⓘ ${esc(w.message)}</div>` : `<div class="warn">⚠ ${esc(w.message)}</div>`).join("");
  if (d.status !== "ok") {
    $("#result").classList.add("hidden"); $("#errorbox").classList.remove("hidden");
    $("#errorbox").innerHTML = `<h4>Can't score this input</h4><p style="margin:6px 0">${esc(d.error?.message)}</p><div class="cap">code: ${esc(d.error?.code)}</div>`;
    return;
  }
  $("#errorbox").classList.add("hidden"); $("#result").classList.remove("hidden");
  const cand = guessName(state.pair?.resume), job = d.meta.job_title_guess || "this job";
  $("#jobbox").innerHTML = `<small>Current job</small><span>${esc(job)}</span>`;
  $("#title").innerHTML = `${esc(cand)} → ${esc(job)}${state.demo ? '<span class="demo-tag">DEMO</span>' : ""}`;
  const nreq = allRequirements(d).length + (d.experience_assessment.status !== "NO_REQUIREMENT_STATED" ? 1 : 0) + (d.qualification_assessment.status !== "NO_REQUIREMENT_STATED" ? 1 : 0);
  $("#meta").innerHTML = `Analyzed in <b>${(d.meta.latency_ms / 1000).toFixed(1)} s</b> · ${nreq} requirements checked · ${esc(d.meta.model)}`;

  // banner
  const cov = mandatoryCoverage(d);
  const missM = d.missing_mandatory_requirements.filter((m) => m.type === "skill" || m.type === "unfamiliar").map((m) => m.requirement);
  const missP = d.missing_preferred_skills.map((m) => m.requirement);
  const lab = d.suitability;
  const lead = lab === "Suitable" ? "Strong match." : lab === "Partially Suitable" ? "Partial match." : "Weak match.";
  const gaps = missM.length ? `missing mandatory: ${missM.slice(0, 3).join(", ")}${missM.length > 3 ? "…" : ""}` : missP.length ? `only nice-to-have gaps: ${missP.slice(0, 3).join(", ")}` : "no skill gaps found";
  $("#banner").className = "banner " + (lab === "Suitable" ? "" : lab === "Unsuitable" ? "bad" : "mid");
  $("#btext").innerHTML = `<b>${lead}</b>&nbsp;${cov.total ? `${cov.got} of ${cov.total} mandatory skills evidenced; ` : ""}${esc(gaps)}.`;

  // KPIs
  countUp($("#k-score"), d.matching_score);
  const meter = $("#k-meter"); meter.style.width = "0"; requestAnimationFrame(() => setTimeout(() => (meter.style.width = d.matching_score + "%"), 60));
  $("#k-band").textContent = d.score_band.range ? `band ${d.score_band.range} · ${d.score_band.meaning}` : "";
  const L = $("#k-label"); L.textContent = lab; L.className = "num lab-" + lab.split(" ")[0];
  const p = d.probabilities;
  $("#k-prob").textContent = `P(Suitable) ${p.Suitable.toFixed(2)} · Partial ${p["Partially Suitable"].toFixed(2)}`;
  $("#k-conf").textContent = d.confidence.level[0].toUpperCase() + d.confidence.level.slice(1);
  const ks = $("#k-set"); ks.textContent = `${d.confidence.prediction_set.join(" or ")} at ${Math.round(d.confidence.set_coverage_target * 100)}%`;
  ks.className = "sub " + (d.confidence.level === "high" ? "" : d.confidence.level === "low" ? "bad" : "warn");
  $("#k-cov").innerHTML = cov.total ? `${cov.got}<span> / ${cov.total}</span>` : "–";
  const e = d.experience_assessment, q = d.qualification_assessment;
  const mark = (s) => (s === "MATCHED" ? "✓" : s === "NO_REQUIREMENT_STATED" ? "–" : "✗");
  $("#k-covsub").textContent = `experience ${mark(e.status)} · degree ${mark(q.status)}`;

  renderWaterfall();
  // requirement check (short list)
  const short = [...allRequirements(d).filter((r) => r.importance === "mandatory"), ...allRequirements(d).filter((r) => r.importance !== "mandatory")]
    .filter((r) => r.type === "skill" || r.type === "unfamiliar").slice(0, 5);
  const extra = [e.status !== "NO_REQUIREMENT_STATED" ? { requirement: `${e.required_years}+ years experience`, status: e.status, ev: e.detail } : null,
                 q.status !== "NO_REQUIREMENT_STATED" ? { requirement: `${q.required_level} degree`, status: q.status, ev: q.detail } : null].filter(Boolean);
  $("#reqs").innerHTML = [...short.map((r) => ({ requirement: r.requirement, status: r.status, ev: evidenceText(r), imp: r.importance })), ...extra.map((x) => ({ ...x, ev: esc(x.ev) }))]
    .map((r, i) => `<div class="li" data-s="${esc(r.requirement.toLowerCase())}" style="animation-delay:${150 + i * 70}ms"><span>${esc(r.requirement)}${r.imp === "preferred" ? ' <span class="muted">(preferred)</span>' : ""}<small>${r.ev}</small></span><span class="ring ${r.status}" title="${STATUS[r.status]}"></span></div>`).join("");
  $("#reqcount").textContent = `${allRequirements(d).length + extra.length} items`;

  // skills
  const chip = (t, cls, i, tag = "") => `<span class="chip ${cls}" data-s="${esc(t.toLowerCase())}" style="animation-delay:${200 + i * 45}ms">${esc(t)}${tag}</span>`;
  let i = 0;
  $("#skills").innerHTML = [
    ...d.matched_skills.map((m) => chip(m.requirement, "ok", i++, m.match_method === "semantic" ? ' <span class="tag">≈</span>' : "")),
    ...missM.map((s) => chip(s, "miss", i++)), ...missP.map((s) => chip(s, "pref", i++)),
  ].join("") || '<span class="muted">No skills extracted from the job description.</span>';
  const yrs = (v) => (v == null ? "not stated" : `${v} yrs`);
  $("#expedu").innerHTML = `<dt>Required</dt><dd>${yrs(e.required_years)} · ${esc(q.required_level || "no degree stated")}</dd>
    <dt>Candidate</dt><dd>${e.candidate_years == null ? "not found" : e.candidate_years + " yrs"} · ${esc(q.candidate_level || "not found")}</dd>
    <dt>Experience</dt><dd><span class="st ${e.status}">${STATUS[e.status]}</span></dd><dt>Education</dt><dd><span class="st ${q.status}">${STATUS[q.status]}</span></dd>
    <dt>Field</dt><dd>${esc(d.contextual_relevance.resume_job_family)} ${d.contextual_relevance.same_job_family ? "✓ same" : "≠ " + esc(d.contextual_relevance.job_family)}</dd>`;
  $("#quickq").innerHTML = ["Why did I receive this matching score?", "Which skills should I learn first?", "What interview questions might this job involve?"]
    .map((q) => `<button class="ex" data-ask="${esc(q)}">${esc(q)}</button>`).join("");

  renderLedger();
  $("#c-ledger").textContent = allRequirements(d).length + extra.length;
  $("#chat").innerHTML = "";
  applySearch();
}

function renderWaterfall() {
  const d = state.result; if (!d || d.status !== "ok") return;
  const att = d.explanation.model_attribution;
  let rows;
  if (state.wfMode === "groups") {
    rows = Object.entries(att.group_contributions).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).map(([g, v]) => [GROUPS[g] || g, v]);
    $("#wfcap").textContent = `Exact Shapley values from the model, compared with a typical pair (score ${att.typical_pair_score})`;
    $("#narr").textContent = "";
  } else {
    rows = att.top_feature_effects.map((f) => [f.label, f.effect_on_score]);
    $("#wfcap").textContent = "Single features: score change if this feature were typical";
    $("#narr").textContent = "";
  }
  const max = Math.max(5, ...rows.map(([, v]) => Math.abs(v)));
  $("#wf").innerHTML = rows.map(([k, v]) => `<div class="r"><span>${esc(k)}</span><div class="t"><i class="b ${v >= 0 ? "p" : "n"}" data-w="${(Math.abs(v) / max) * 50}"></i></div><span class="v ${v >= 0 ? "p" : "n"}">${v >= 0 ? "+" : ""}${v.toFixed(1)}</span></div>`).join("");
  setTimeout(() => $$("#wf .b").forEach((b) => (b.style.width = b.dataset.w + "%")), 120);
}
$$("#wfmode button").forEach((b) => (b.onclick = () => { $$("#wfmode button").forEach((x) => x.classList.toggle("on", x === b)); state.wfMode = b.dataset.m; renderWaterfall(); }));

/* ---------------- ledger view ---------------- */
function renderLedger() {
  const d = state.result; if (!d || d.status !== "ok") return;
  const e = d.experience_assessment, q = d.qualification_assessment;
  const rows = [...allRequirements(d).map((r) => ({ req: r.requirement, type: r.type, imp: r.importance, status: r.status, ev: evidenceText(r), method: r.match_method, sim: r.similarity, jd: r.job_description_context }))];
  if (e.status !== "NO_REQUIREMENT_STATED") rows.push({ req: `${e.required_years}+ years of experience`, type: "experience", imp: "mandatory", status: e.status, ev: esc(e.detail), method: "rule" });
  if (q.status !== "NO_REQUIREMENT_STATED") rows.push({ req: `${q.required_level} degree or higher`, type: "education", imp: "mandatory", status: q.status, ev: esc(q.detail), method: "rule" });
  const f = state.ledgerFilter;
  const shown = rows.filter((r) => f === "ALL" || r.status === f);
  $("#ledgerbody").innerHTML = shown.length ? `<table class="table"><tr><th>Requirement</th><th>Status</th><th>Evidence in resume</th><th>Method</th></tr>${shown.map((r) => `
    <tr data-s="${esc(r.req.toLowerCase())}"><td><b>${esc(r.req)}</b><small>${r.imp} · ${r.type}</small></td><td><span class="st ${r.status}">${STATUS[r.status]}</span></td>
    <td>${r.ev}${r.jd ? `<small>JD: ${esc(r.jd)}</small>` : ""}</td><td>${esc(r.method)}${r.sim != null ? `<small>similarity ${r.sim}</small>` : ""}</td></tr>`).join("")}</table>`
    : '<div class="empty">Nothing with this status.</div>';
  applySearch();
}
$$("#lfilters button").forEach((b) => (b.onclick = () => { $$("#lfilters button").forEach((x) => x.classList.toggle("on", x === b)); state.ledgerFilter = b.dataset.f; renderLedger(); }));

/* ---------------- search ---------------- */
function applySearch() {
  const q = $("#search").value.trim().toLowerCase();
  $$("[data-s]").forEach((el) => el.classList.toggle("dim", !!q && !el.dataset.s.includes(q)));
}
$("#search").addEventListener("input", applySearch);
$("#search").addEventListener("keydown", (e) => { if (e.key === "Enter") setView("ledger"); });
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && !/input|textarea/i.test(document.activeElement.tagName)) { e.preventDefault(); $("#search").focus(); }
});

/* ---------------- report + compare ---------------- */
$("#dl").onclick = async () => {
  if (!state.pair) return;
  const btn = $("#dl"); btn.textContent = "Preparing…";
  try {
    const r = await fetch("/api/report", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...state.pair, include_ai: !!state.ai }) });
    const blob = await r.blob();
    const name = (r.headers.get("content-disposition") || "").match(/filename="(.+)"/)?.[1] || "profiloe_report.pdf";
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
    document.body.appendChild(a); a.click(); a.remove();
  } finally { btn.textContent = "⤓ Download report"; }
};
$("#cmp").onclick = () => { if (state.pair) $("#rjd").value = state.pair.job_description; setView("rank"); };

/* ---------------- AI suggestions (optional LLM layer; the score never comes from it) ---------------- */
function resetAI() {
  state.ai = null; $("#aiok").checked = false;
  $("#aibody").innerHTML = "";
  const b = $("#aibtn"); b.disabled = false; b.classList.remove("loading"); b.textContent = "✦ Get AI suggestions";
}
function renderAI(a) {
  const list = (xs, tag = "ol") => xs && xs.length ? `<${tag}>${xs.map((x) => `<li>${esc(x)}</li>`).join("")}</${tag}>` : "";
  const sec = (title, html) => html ? `<div class="ai-sec"><h5>${title}</h5>${html}</div>` : "";
  const gaps = (a.gaps || []).map((g) => `<div class="rw"><span class="chip miss">${esc(g.skill)}</span> ${esc(g.why)}${list(g.steps, "ul")}</div>`).join("");
  $("#aibody").innerHTML = `<div class="ai-sum">${esc(a.summary)}</div>
    <div class="ai-cols">${sec("What to do next", list(a.suggestions))}${sec("Skills to keep visible", list(a.strengths, "ul"))}</div>
    ${sec("AI learning tips (general advice)", gaps)}${sec("Fill in only what is true", list(a.prompts, "ul"))}
    <div class="ai-note">${esc(a.note || "")}${a.model ? ` · model: ${esc(a.model)}` : ""}</div>`;
}
$("#aibtn").onclick = async () => {
  if (!state.pair) return;
  const b = $("#aibtn"); b.disabled = true; b.classList.add("loading"); b.textContent = "Thinking…";
  try {
    const a = await postJSON("/api/ai_suggestions", { ...state.pair, consent: $("#aiok").checked });
    if (a.status === "ok") { state.ai = a; renderAI(a); b.textContent = "✓ AI suggestions ready"; }
    else { $("#aibody").innerHTML = `<div class="ai-note">${esc(a.reason || "AI suggestions are unavailable right now.")} The steps in the report still apply.</div>`; b.disabled = false; b.textContent = "✦ Try again"; }
  } catch (e) {
    $("#aibody").innerHTML = `<div class="ai-note">${esc(e.message)}</div>`; b.disabled = false; b.textContent = "✦ Try again";
  } finally { b.classList.remove("loading"); }
};

/* ---------------- assistant ---------------- */
function addMsg(who, html) {
  const el = document.createElement("div"); el.className = `msg ${who}`; el.innerHTML = html;
  $("#chat").appendChild(el); $("#chat").scrollTop = $("#chat").scrollHeight; return el;
}
function greetChat() {
  if (!state.pair) { addMsg("a", "Run an analysis first, then ask me anything about it."); return; }
  addMsg("a", "Ask me anything about this result. I only use this resume, this job description and the model's prediction, and I'll say when something isn't stated.");
}
async function askQuestion(q) {
  if (!q || !q.trim()) return;
  if (!$("#chat").children.length) greetChat();
  if (!state.pair) return;
  addMsg("u", esc(q));
  const t = addMsg("a", '<span class="typing"><i></i><i></i><i></i></span>');
  try {
    const r = await postJSON("/api/ask", { ...state.pair, question: q });
    t.innerHTML = md(r.answer || "No answer.") + (r.intent ? `<span class="meta">understood as: ${esc(r.intent.replace(/_/g, " "))}</span>` : "");
  } catch { t.textContent = "The assistant is unavailable right now."; }
}
$("#chatform").addEventListener("submit", (e) => { e.preventDefault(); const q = $("#q").value; $("#q").value = ""; askQuestion(q); });
(async () => {
  try {
    const qs = await (await fetch("/api/assistant/suggestions")).json();
    $("#sugg").innerHTML = qs.map((q) => `<button class="ex" data-ask="${esc(q)}">${esc(q)}</button>`).join("");
  } catch { /* optional */ }
})();

/* ---------------- rank candidates ---------------- */
wireDrop($("#rdrop"), $("#rfiles"), (fs) => {
  state.rfiles = fs.slice(0, 25);
  $("#rnames").textContent = state.rfiles.length ? `${state.rfiles.length} file(s): ${state.rfiles.map((f) => f.name).join(", ").slice(0, 120)}` : "PDF, Word (.docx), ODT, RTF, HTML, MD or TXT";
  $("#rdrop").classList.toggle("has", state.rfiles.length > 0);
});
$("#rrun").onclick = async () => {
  const jd = $("#rjd").value, btn = $("#rrun");
  if (!state.rfiles.length) { $("#rinfo").textContent = "Add at least one resume."; return; }
  btn.classList.add("loading"); btn.textContent = `Scoring ${state.rfiles.length}…`; $("#rinfo").textContent = "";
  try {
    const fd = new FormData(); state.rfiles.forEach((f) => fd.append("files", f)); fd.append("job_description", jd);
    const r = await readJSON(await fetch("/api/rank", { method: "POST", body: fd }));
    $("#rres").classList.remove("hidden"); $("#rcount").textContent = `${r.ranked.length} ranked${r.errors.length ? ` · ${r.errors.length} skipped` : ""}`;
    $("#rtable").innerHTML = `<table class="table"><tr><th>#</th><th>Candidate</th><th>Score</th><th style="width:28%"></th><th>Label</th><th>Mandatory</th><th>Top gaps</th></tr>
      ${r.ranked.map((c, i) => `<tr class="clickable" data-i="${i}"><td><span class="medal ${i === 0 ? "g" : ""}">${c.rank}</span></td><td><b>${esc(c.candidate)}</b><small>${esc(c.file)}</small></td>
      <td class="num" style="font-size:16px">${Math.round(c.matching_score)}</td><td><div class="bar"><i data-w="${c.matching_score}"></i></div></td>
      <td class="lab-${c.suitability.split(" ")[0]}">${esc(c.suitability)}</td><td>${c.mandatory_matched}/${c.mandatory_total}</td><td>${esc(c.top_missing.join(", ") || "–")}</td></tr>`).join("")}
      ${r.errors.map((x) => `<tr><td>–</td><td>${esc(x.file)}</td><td colspan="5" class="muted">${esc(x.error)}</td></tr>`).join("")}</table>`;
    setTimeout(() => $$("#rtable .bar i").forEach((b) => (b.style.width = b.dataset.w + "%")), 100);
    $$("#rtable tr.clickable").forEach((tr) => (tr.onclick = async () => {
      const c = r.ranked[+tr.dataset.i];
      state.demo = false; state.pair = { resume: c.resume_text, job_description: jd };
      setView("analyze"); const d = await postJSON("/api/predict", state.pair); render(d); if (d.status === "ok") saveHistory(d);
    }));
  } catch (e) { $("#rinfo").textContent = "Ranking failed: " + e.message; }
  finally { btn.classList.remove("loading"); btn.textContent = "Rank resumes"; }
};

/* ---------------- history (browser only) ---------------- */
function loadHistory() { try { return JSON.parse(localStorage.getItem(HKEY) || "[]"); } catch { return []; } }
function storeHistory(h) { try { localStorage.setItem(HKEY, JSON.stringify(h)); } catch { /* storage full or blocked: history is optional */ } }
function saveHistory(d) {
  const h = loadHistory();
  h.unshift({ id: Date.now(), ts: new Date().toLocaleString(), cand: guessName(state.pair.resume), job: d.meta.job_title_guess || "job",
              score: d.matching_score, label: d.suitability, pair: state.pair, result: d });
  storeHistory(h.slice(0, 12)); $("#c-hist").textContent = Math.min(h.length, 12);
}
function renderHistory() {
  const h = loadHistory(); $("#c-hist").textContent = h.length;
  $("#hist").innerHTML = h.length ? `<div class="hist">${h.map((x, i) => `<div class="hcard" data-i="${i}"><small>${esc(x.ts)}</small>
      <div style="margin:6px 0 2px;font-weight:600">${esc(x.cand)}</div><small>${esc(x.job)}</small>
      <div style="display:flex;justify-content:space-between;align-items:end;margin-top:10px"><span class="num">${Math.round(x.score)}</span><span class="lab-${x.label.split(" ")[0]}">${esc(x.label)}</span></div></div>`).join("")}</div>`
    : '<div class="empty"><div class="big">No history yet</div>Your analyses will appear here (stored only in this browser).</div>';
  $$("#hist .hcard").forEach((c) => (c.onclick = () => { const x = h[+c.dataset.i]; state.demo = false; state.pair = x.pair; setView("analyze"); render(x.result); }));
}
$("#hclear").onclick = () => { storeHistory([]); renderHistory(); };
$("#c-hist").textContent = loadHistory().length;

/* ---------------- model insights ---------------- */
async function loadInsights() {
  const i = await getInsights();
  const tile = (v, t) => `<div class="tile"><div class="num">${v}</div><p>${t}</p></div>`;
  $("#itiles").innerHTML = tile(i.test.macro_f1?.toFixed(3), "macro-F1, unseen job descriptions") + tile(i.strict.macro_f1?.toFixed(3), "macro-F1, unseen resumes and jobs")
    + tile(`${(i.conformal.coverage_test * 100).toFixed(1)}%`, `confidence-set coverage (target ${Math.round(i.conformal.target * 100)}%)`)
    + tile(i.external.roc_auc_score_match_vs_random_jd?.toFixed(2), "ROC-AUC on an external dataset (domain shift: the weakest result)");
  const names = { baseline_majority: "Always 'Unsuitable'", baseline_stratified: "Random guess", baseline_keyword_lr: "Keyword matching", logreg: "Logistic Regression (chosen)", svm: "SVM", random_forest: "Random Forest", hist_gb: "Gradient Boosting" };
  $("#imodels").innerHTML = `<table class="table"><tr><th>Model</th><th>CV macro-F1</th><th style="width:38%"></th><th>Train</th></tr>${Object.entries(i.models).map(([k, m]) =>
    `<tr><td>${names[k] || k}</td><td>${m.cv_macro_f1?.toFixed(3)} <small>± ${m.cv_std?.toFixed(3)}</small></td><td><div class="bar"><i data-w="${(m.cv_macro_f1 / 0.6) * 100}"></i></div></td><td class="muted">${m.train_macro_f1?.toFixed(2)}</td></tr>`).join("")}</table>`;
  $("#ifam").innerHTML = `<table class="table">${i.slices_jd_family.map((s) => `<tr><td>${esc(s.slice)}<small>${s.n_jds} JDs · ${s.n} pairs</small></td><td style="width:45%"><div class="bar"><i data-w="${(s.macro_f1 / 0.8) * 100}"></i></div></td><td>${s.macro_f1.toFixed(2)}</td></tr>`).join("")}</table>`;
  const caps = { "04_model_comparison.png": "Models compared (train vs unseen JDs)", "04_leakage.png": "Leakage: why random splits overstate accuracy", "06_confusion_matrices.png": "Confusion matrices (test and strict)",
                 "07_global_importance.png": "What drives decisions (Shapley vs permutation)", "09_ranking_matrix.png": "Challenge set: every resume vs every job", "06_by_job_family.png": "Performance by job family", "10_drift.png": "Data drift: how far features moved from the training data" };
  $("#ifigs").innerHTML = i.figures.map((f) => `<figure><img loading="lazy" src="${API_BASE}${f}" alt="${esc(caps[f.split("/").pop()] || f)}"/><figcaption>${esc(caps[f.split("/").pop()] || "")}</figcaption></figure>`).join("");
  setTimeout(() => $$("[data-pane=insights] .bar i").forEach((b) => (b.style.width = Math.min(100, b.dataset.w) + "%")), 100);
}

/* ---------------- scroll reveal ---------------- */
const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: 0.15 });
$$(".reveal").forEach((el, i) => { el.style.transitionDelay = `${(i % 4) * 80}ms`; io.observe(el); });

document.querySelectorAll('a[href="/docs"]').forEach((a) => (a.href = API_BASE + "/docs"));
loadExamples(); fillNumbers(); pollHealth();

/* ---------------- hero motion: gentle mouse parallax; everything stops when the hero art isn't on screen ---------------- */
(() => {
  const hero = $("#top");
  if (!hero || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  new IntersectionObserver(([e]) => hero.classList.toggle("paused", !e.isIntersecting)).observe($(".sky"));
  let queued = false;
  if (matchMedia("(pointer: fine)").matches) hero.addEventListener("pointermove", (e) => {
    if (queued) return; queued = true;
    requestAnimationFrame(() => { queued = false;
      hero.style.setProperty("--mx", (e.clientX / innerWidth - 0.5).toFixed(3));
      hero.style.setProperty("--my", (e.clientY / innerHeight - 0.5).toFixed(3)); });
  });
})();
