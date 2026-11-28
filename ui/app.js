// TalentLens AI - front end. Only calls the API and renders predict() output; no scoring happens here.
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const GROUP_LABELS = { skills: "Skills match", experience: "Experience fit", education: "Education fit",
  semantic: "Semantic relevance", context: "Field / context", embedding_fit: "Overall meaning" };
const STATUS_TEXT = { MATCHED: "MATCHED", NOT_FOUND: "NOT FOUND", MISSING_INFO: "MISSING INFO",
  CONFIRMED_MISMATCH: "MISMATCH", NO_REQUIREMENT_STATED: "NOT REQUIRED" };
let mode = "text";
let file = null;
let lastPair = null;   // {resume, job_description} used for the shown prediction -> the assistant answers about this pair

/* ---------------- health + examples ---------------- */
async function pollHealth() {
  try {
    const h = await (await fetch("/api/health")).json();
    if (h.model_ready) {
      $("#status").classList.add("ready");
      $("#status-text").textContent = `Model ready · ${h.model}`;
      return;
    }
    $("#status-text").textContent = "Loading model…";
  } catch { $("#status-text").textContent = "API offline"; }
  setTimeout(pollHealth, 1500);
}

async function loadExamples() {
  try {
    const ex = await (await fetch("/api/examples")).json();
    const box = $("#example-chips");
    const keys = Object.keys(ex);
    keys.forEach((k, i) => {
      const b = document.createElement("button");
      b.className = "ex-chip"; b.type = "button";
      b.textContent = k.replace(/_/g, " ");
      b.onclick = () => {
        setMode("text");
        $("#resume-text").value = ex[k].resume;
        $("#jd-text").value = ex[k].job_description;
      };
      box.appendChild(b);
    });
    // a deliberately mismatched pair, to show the other end of the scale
    if (keys.includes("chef") && keys.includes("data_analyst")) {
      const b = document.createElement("button");
      b.className = "ex-chip"; b.type = "button"; b.textContent = "mismatch: chef → data analyst";
      b.onclick = () => { setMode("text"); $("#resume-text").value = ex.chef.resume; $("#jd-text").value = ex.data_analyst.job_description; };
      box.appendChild(b);
    }
  } catch { /* examples are optional */ }
}

/* ---------------- input mode ---------------- */
function setMode(m) {
  mode = m;
  document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === m));
  $("#resume-text").classList.toggle("hidden", m !== "text");
  $("#dropzone").classList.toggle("hidden", m !== "pdf");
}
document.querySelectorAll(".seg-btn").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
const dz = $("#dropzone");
function setFile(f) {
  file = f;
  $("#file-name").textContent = f ? `${f.name} · ${(f.size / 1024).toFixed(0)} KB` : "PDF or .txt, up to 5 MB";
  dz.classList.toggle("has-file", !!f);
}
$("#resume-file").onchange = (e) => setFile(e.target.files[0] || null);
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0] || null));

/* ---------------- analyze ---------------- */
let stepTimer = null;
function runSteps() {
  const items = [...document.querySelectorAll("#steps li")];
  $("#steps").classList.remove("hidden");
  items.forEach((li) => li.classList.remove("active", "done"));
  let i = 0;
  items[0].classList.add("active");
  stepTimer = setInterval(() => {
    if (i < items.length - 1) { items[i].classList.replace("active", "done"); i++; items[i].classList.add("active"); }
  }, 420);
}
function stopSteps() {
  clearInterval(stepTimer);
  document.querySelectorAll("#steps li").forEach((li) => { li.classList.remove("active"); li.classList.add("done"); });
  setTimeout(() => $("#steps").classList.add("hidden"), 900);
}

$("#analyze").onclick = async () => {
  const jd = $("#jd-text").value;
  const btn = $("#analyze");
  btn.disabled = true; btn.classList.add("loading"); btn.querySelector(".btn-label").textContent = "Analyzing…";
  runSteps();
  try {
    let res;
    if (mode === "pdf") {
      if (!file) throw new Error("Choose a PDF (or .txt) resume first.");
      const fd = new FormData(); fd.append("file", file); fd.append("job_description", jd);
      res = await fetch("/api/predict_file", { method: "POST", body: fd });
    } else {
      res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ resume: $("#resume-text").value, job_description: jd }) });
    }
    const data = await res.json();
    if (!res.ok && !data.status) throw new Error(data.detail || `Request failed (${res.status})`);
    lastPair = data.status === "ok"
      ? { resume: mode === "pdf" ? data.resume_text : $("#resume-text").value, job_description: jd } : null;
    render(data);
    resetChat();
  } catch (e) {
    render({ status: "error", error: { code: "CLIENT", message: e.message } });
  } finally {
    stopSteps();
    btn.disabled = false; btn.classList.remove("loading"); btn.querySelector(".btn-label").textContent = "Analyze match";
  }
};

/* ---------------- render ---------------- */
function reveal() {
  document.querySelectorAll("#results .reveal").forEach((el, i) => {
    el.classList.remove("in");
    setTimeout(() => el.classList.add("in"), 80 + i * 110);
  });
}

function countUp(el, to, ms = 1400) {
  const t0 = performance.now();
  const step = (t) => {
    const p = Math.min(1, (t - t0) / ms);
    el.textContent = Math.round(to * (1 - Math.pow(1 - p, 3)));
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
  // browsers pause requestAnimationFrame in background tabs: always land on the true value
  setTimeout(() => { el.textContent = Math.round(to); }, ms + 150);
}

function render(d) {
  const results = $("#results");
  results.classList.remove("hidden");
  $("#warnings").innerHTML = (d.warnings || []).map((w, i) =>
    `<div class="warn-item" style="animation-delay:${i * 80}ms">⚠ ${esc(w.message)}</div>`).join("");

  if (d.status !== "ok") {
    $("#ok-results").classList.add("hidden");
    $("#error-box").classList.remove("hidden");
    $("#error-box").innerHTML = `<h3>Can't score this input</h3><p>${esc(d.error?.message)}</p><p class="muted small">code: ${esc(d.error?.code)}</p>`;
    results.scrollIntoView({ behavior: "smooth", block: "start" });
    return;
  }
  $("#error-box").classList.add("hidden");
  $("#ok-results").classList.remove("hidden");
  reveal();

  // gauge + score
  const arc = $("#g-arc");
  arc.style.transition = "none"; arc.style.strokeDashoffset = 578;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    arc.style.transition = ""; arc.style.strokeDashoffset = 578 * (1 - d.matching_score / 100);
  }));
  countUp($("#score"), d.matching_score);

  const pill = $("#label-pill");
  pill.textContent = d.suitability;
  pill.className = "label-pill " + d.suitability.split(" ")[0];
  pill.style.animation = "none"; void pill.offsetWidth; pill.style.animation = "";

  const b = d.score_band || {};
  $("#band").textContent = b.range ? `Band ${b.range} (${b.meaning}). On unseen jobs, pairs in this band were ` +
    Object.entries(b.observed_label_mix_on_unseen_jds).map(([k, v]) => `${Math.round(v * 100)}% ${k}`).join(", ") + "." : "";

  const c = d.confidence;
  $("#confidence").innerHTML = `<span class="conf-badge ${c.level}">${c.level} confidence</span>
    <span class="muted">plausible at ${Math.round(c.set_coverage_target * 100)}%: <b>${c.prediction_set.map(esc).join(" / ")}</b></span>`;

  const colors = { Unsuitable: "var(--red)", "Partially Suitable": "var(--amber)", Suitable: "var(--green)" };
  $("#probs").innerHTML = Object.entries(d.probabilities).map(([k, v]) =>
    `<div class="prob-row"><span>${k}</span><div class="bar"><i data-w="${v * 100}" style="background:${colors[k]}"></i></div><span>${Math.round(v * 100)}%</span></div>`).join("");
  setTimeout(() => document.querySelectorAll("#probs .bar > i").forEach((i) => (i.style.width = i.dataset.w + "%")), 250);

  // why this score
  const att = d.explanation.model_attribution;
  $("#narrative").textContent = att.narrative;
  const contrib = Object.entries(att.group_contributions).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const maxAbs = Math.max(5, ...contrib.map(([, v]) => Math.abs(v)));
  $("#waterfall").innerHTML = contrib.map(([g, v]) => {
    const cls = v >= 0 ? "pos" : "neg";
    return `<div class="wf-row"><span>${GROUP_LABELS[g] || g}</span>
      <div class="wf-track"><div class="wf-bar ${cls}" data-w="${(Math.abs(v) / maxAbs) * 50}"></div></div>
      <span class="wf-val ${cls}">${v >= 0 ? "+" : ""}${v.toFixed(1)}</span></div>`;
  }).join("");
  setTimeout(() => document.querySelectorAll(".wf-bar").forEach((el) => (el.style.width = el.dataset.w + "%")), 400);
  $("#drivers").innerHTML = (att.top_feature_effects || []).slice(0, 4).map((f) =>
    `<div>${f.effect_on_score >= 0 ? "▲" : "▼"} <b>${esc(f.label)}</b>: ${f.value ?? "n/a"} (typical ${f.typical_value ?? "n/a"}) → ${f.effect_on_score >= 0 ? "+" : ""}${f.effect_on_score} pts</div>`).join("");

  // skills
  const chips = (arr, cls, el) => {
    $(el).innerHTML = arr.length ? arr.map((m, i) =>
      `<span class="chip ${cls}" style="animation-delay:${300 + i * 60}ms" title="${esc(m.evidence_in_resume || m.job_description_context || "")}">${esc(m.requirement)}${m.match_method === "semantic" && m.status === "MATCHED" ? ' <span class="tag">≈ semantic</span>' : ""}</span>`).join("")
      : `<span class="empty">none</span>`;
  };
  chips(d.matched_skills, "ok", "#matched");
  chips(d.missing_mandatory_requirements.filter((m) => m.type === "skill" || m.type === "unfamiliar"), "bad", "#missing-mand");
  chips(d.missing_preferred_skills, "warn", "#missing-pref");

  // mini cards
  const e = d.experience_assessment, q = d.qualification_assessment, x = d.contextual_relevance;
  $("#exp-card").innerHTML = `<h3>Experience <span class="st ${e.status}">${STATUS_TEXT[e.status] || e.status}</span></h3>
    <dl class="kv"><dt>Required</dt><dd>${e.required_years != null ? e.required_years + "+ yrs" : "not stated"}</dd>
    <dt>Candidate</dt><dd>${e.candidate_years != null ? e.candidate_years + " yrs" : "not found"}</dd>
    <dt>Source</dt><dd>${esc(e.source || "–")}</dd></dl>
    <p class="muted small">${esc(e.note || e.detail || "")}</p>`;
  $("#edu-card").innerHTML = `<h3>Education <span class="st ${q.status}">${STATUS_TEXT[q.status] || q.status}</span></h3>
    <dl class="kv"><dt>Required</dt><dd>${esc(q.required_level || "not stated")}</dd>
    <dt>Candidate</dt><dd>${esc(q.candidate_level || "not found")}</dd></dl>
    <p class="muted small">${esc(q.detail)}</p>`;
  const pct = (v) => (v == null ? 0 : Math.max(0, Math.min(100, v * 100)));
  $("#ctx-card").innerHTML = `<h3>Context</h3>
    <div class="meter">
      ${[["Profile ↔ role meaning", x.semantic_similarity_profile], ["Requirement coverage", x.requirement_coverage_mean], ["Keyword overlap", x.keyword_similarity_tfidf]]
        .map(([k, v]) => `<div class="row"><span>${k}</span><span>${v != null ? v.toFixed(2) : "–"}</span></div><div class="bar"><i data-w="${pct(v)}"></i></div>`).join("")}
    </div>
    <p class="muted small">Resume: ${esc(x.resume_job_family)} · Job: ${esc(x.job_family)} ${x.same_job_family ? "✓ same field" : "· different field"}</p>`;
  setTimeout(() => document.querySelectorAll("#ctx-card .bar > i").forEach((i) => (i.style.width = i.dataset.w + "%")), 500);

  // ledger: every requirement
  const rows = [...d.matched_skills, ...d.missing_mandatory_requirements, ...d.missing_preferred_skills];
  const seen = new Set();
  const uniq = rows.filter((r) => { const k = r.requirement + r.importance; if (seen.has(k)) return false; seen.add(k); return true; });
  $("#ledger").innerHTML = uniq.map((r, i) => `
    <div class="l-row" style="animation-delay:${200 + i * 55}ms">
      <div class="l-req">${esc(r.requirement)}<small>${r.importance} · ${r.type}</small></div>
      <div><span class="st ${r.status}">${STATUS_TEXT[r.status] || r.status}</span></div>
      <div class="l-ev">${r.evidence_in_resume ? "“" + esc(r.evidence_in_resume) + "”" : '<span class="muted">no evidence in resume</span>'}
        <small>${r.match_method}${r.similarity != null ? " · similarity " + r.similarity : ""}${r.job_description_context ? " · JD: " + esc(r.job_description_context) : ""}</small></div>
    </div>`).join("") || `<span class="empty">No requirements extracted from the job description.</span>`;

  $("#raw").textContent = JSON.stringify(d, null, 2);
  setTimeout(() => results.scrollIntoView({ behavior: "smooth", block: "start" }), 150);
}

/* ---------------- assistant (Module 8) ---------------- */
function md(text) {
  // tiny, safe markdown: escape first, then **bold**, "- " bullets and "1. " numbered lines
  const lines = esc(text).split("\n");
  let html = "", list = null;
  const close = () => { if (list) { html += `</${list}>`; list = null; } };
  for (const raw of lines) {
    const l = raw.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
    if (/^- /.test(l)) { if (list !== "ul") { close(); html += "<ul>"; list = "ul"; } html += `<li>${l.slice(2)}</li>`; }
    else if (/^\d+\. /.test(l)) { if (list !== "ol") { close(); html += "<ol>"; list = "ol"; } html += `<li>${l.replace(/^\d+\. /, "")}</li>`; }
    else { close(); html += `<div>${l}</div>`; }
  }
  close();
  return html;
}

function addMsg(who, html) {
  const el = document.createElement("div");
  el.className = `msg ${who}`;
  el.innerHTML = html;
  $("#chat-log").appendChild(el);
  $("#chat-log").scrollTop = $("#chat-log").scrollHeight;
  return el;
}

async function askQuestion(q) {
  if (!q.trim() || !lastPair) return;
  addMsg("user", esc(q));
  const typing = addMsg("bot", '<span class="typing"><i></i><i></i><i></i></span>');
  try {
    const r = await (await fetch("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...lastPair, question: q }) })).json();
    typing.innerHTML = md(r.answer || "No answer.") +
      (r.intent ? `<span class="meta">understood as: ${esc(r.intent.replace(/_/g, " "))} · grounded in ${esc(r.grounded_in || "")}</span>` : "");
  } catch (e) {
    typing.innerHTML = "Sorry, the assistant is unavailable right now.";
  }
}

function resetChat() {
  $("#chat-log").innerHTML = "";
  if (lastPair) addMsg("bot", "Ask me anything about this result. I only use this resume, this job description and the model's prediction, and I'll say when something isn't stated.");
}

async function loadSuggestions() {
  try {
    const qs = await (await fetch("/api/assistant/suggestions")).json();
    $("#chat-suggestions").innerHTML = "";
    qs.forEach((q) => {
      const b = document.createElement("button");
      b.className = "ex-chip"; b.type = "button"; b.textContent = q;
      b.onclick = () => askQuestion(q);
      $("#chat-suggestions").appendChild(b);
    });
  } catch { /* optional */ }
}

$("#chat-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#chat-input").value;
  $("#chat-input").value = "";
  askQuestion(q);
});

pollHealth();
loadExamples();
loadSuggestions();
