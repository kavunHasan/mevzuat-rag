/* Mevzuat Asistanı – one page for the live app (FastAPI) and the static demo (GitHub Pages).
   Live: /api/* with server-sent events. Static: data/*.json written by `python -m mevzuat_rag.site`. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const state = { live: false, docs: {}, examples: [], articles: {}, results: null, source: null };

const LAW_SHORT = {
  kvkk: "KVKK", tkhk: "TKHK", is: "İş K.", tbk: "TBK",
  "kvkk-imha": "İmha Yön.", mesafeli: "Mesafeli Yön.", garanti: "Garanti Yön.", "yillik-izin": "Yıllık İzin Yön.",
};
const MODE_LABEL = { bm25: "BM25", dense: "Vektör (Qdrant)", hybrid: "Hibrit (RRF)", hybrid_rerank: "Hibrit + yeniden sıralama" };
const TOOL_LABEL = { search: "arama", get_article: "madde getir", define: "tanım", effective_date: "yürürlük" };

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

/* "kvkk/m5/f2" -> "KVKK 5/2", "is/gm1" -> "İş K. G.1" */
function citeLabel(id) {
  const [doc, art, fik] = id.split("/");
  let num = art.replace(/^m/, "");
  if (art.startsWith("gm")) num = "G." + art.slice(2);
  else if (art.startsWith("em")) num = "Ek " + art.slice(2);
  else num = num.replace(/(\d+)([a-z])$/, (_, n, l) => `${n}/${l.toUpperCase()}`);
  return `${LAW_SHORT[doc] || doc} ${num}${fik ? "/" + fik.slice(1) : ""}`;
}

function renderAnswerText(text) {
  const html = esc(text).replace(/\[([a-z][a-z-]*\/[a-z]*\d+[a-z]?(?:\/f\d+)?(?:\s*[,;]\s*[a-z][a-z-]*\/[a-z]*\d+[a-z]?(?:\/f\d+)?)*)\]/g,
    (_, ids) => ids.split(/\s*[,;]\s*/).map(id => `<button class="cite" data-id="${id}" title="Maddeyi aç">${esc(citeLabel(id))}</button>`).join(""));
  return html;
}

/* ------------------------------------------------------------------ boot */
async function boot() {
  const staticHost = location.protocol === "file:" || /\.github\.io$/.test(location.hostname);
  if (!staticHost) try {
    const r = await fetch("api/health", { signal: AbortSignal.timeout(2500) });
    if (r.ok) {
      const h = await r.json();
      state.live = true;
      (h.documents || []).forEach(d => (state.docs[d.doc_id] = d));
      setStatus(`canlı · ${h.provider || "?"}`, "live");
    }
  } catch (_) { /* static mode */ }
  try {
    const r = await fetch("data/examples.json");
    if (r.ok) {
      const data = await r.json();
      state.examples = data.examples || [];
      state.articles = data.articles || {};
      (data.documents || []).forEach(d => (state.docs[d.doc_id] = d));
    }
  } catch (_) { /* no recorded examples */ }
  try {
    const r = await fetch("data/results.json");
    if (r.ok) { state.results = await r.json(); $("#tab-results").hidden = false; }
  } catch (_) { /* no results */ }
  if (!state.live) {
    setStatus("statik demo", "static");
    $("#static-note").hidden = false;
    $("#q").readOnly = true;
    $("#q").placeholder = "Aşağıdan bir örnek soru seçin.";
  }
  renderExamples();
  renderDocs();
  if (state.results) renderResults(state.results);
}

function setStatus(text, cls) {
  const el = $("#status");
  el.textContent = text;
  el.className = "status " + cls;
}

function renderExamples() {
  const box = $("#examples");
  const items = state.examples.length ? state.examples : [
    { question: "İnternetten aldığım ürünü kaç gün içinde iade edebilirim?", type: "direct" },
    { question: "İlgili kişi, kişisel verilerinin silinmesini hangi şartlar çerçevesinde isteyebilir?", type: "xref" },
    { question: "Konut kirasında kira artışının sınırı nedir?", type: "direct" },
    { question: "Kıdem tazminatı tavanı bu yıl ne kadar?", type: "unanswerable" },
  ];
  const tags = { direct: "doğrudan", xref: "atıf", multihop: "çok adımlı", definition: "tanım", unanswerable: "kapsam dışı" };
  box.innerHTML = items.map((e, i) =>
    `<button type="button" data-i="${i}"><span class="tag">${esc(tags[e.type] || e.type || "")}</span>${esc(e.question)}</button>`).join("");
  box.onclick = ev => {
    const b = ev.target.closest("button[data-i]");
    if (!b) return;
    const ex = items[+b.dataset.i];
    $("#q").value = ex.question;
    if (ex.mode) document.querySelector(`input[name=mode][value=${ex.mode}]`).checked = true;
    if (state.live) ask(ex.question, currentMode());
    else if (ex.answer) replay(ex);
  };
}

function renderDocs() {
  const docs = Object.values(state.docs);
  if (!docs.length) return;
  $("#docs").innerHTML = `<h2>Derlem</h2><ul>${docs.map(d =>
    `<li>${esc(d.name)} <span class="hint">(${esc(d.short)}${d.articles ? `, ${d.articles} madde` : ""}${d.retrieved_at ? `, alındı ${esc(d.retrieved_at.slice(0, 10))}` : ""})</span></li>`).join("")}</ul>`;
}

const currentMode = () => document.querySelector("input[name=mode]:checked").value;

/* ------------------------------------------------------------------ asking */
function resetView() {
  $("#answer-card").hidden = false;
  $("#passages-card").hidden = false;
  const a = $("#answer");
  a.textContent = "";
  a.className = "answer-text streaming";
  $("#verify").innerHTML = "";
  $("#steps").innerHTML = "";
  $("#steps-box").hidden = true;
  $("#passages").innerHTML = "";
  $("#provider").textContent = "";
}

function ask(question, mode) {
  if (!question || question.trim().length < 3) return;
  if (state.source) state.source.close();
  resetView();
  const btn = $("#ask-btn");
  btn.disabled = true;
  let raw = "";
  const src = new EventSource(`api/ask?q=${encodeURIComponent(question)}&mode=${mode}`);
  state.source = src;
  src.addEventListener("retrieval", e => renderPassages(JSON.parse(e.data).passages));
  src.addEventListener("step", e => addStep(JSON.parse(e.data)));
  src.addEventListener("token", e => { raw += JSON.parse(e.data).text; $("#answer").textContent = raw; });
  src.addEventListener("final", e => { renderFinal(JSON.parse(e.data).answer); done(); });
  src.addEventListener("error", e => {
    if (e.data) { $("#answer").textContent = "Hata: " + JSON.parse(e.data).error; }
    done();
  });
  function done() { src.close(); btn.disabled = false; $("#answer").classList.remove("streaming"); }
}

/* static demo: replay a recorded answer with the same rendering */
function replay(ex) {
  resetView();
  renderPassages(ex.passages || []);
  (ex.trace || []).filter(t => t.tool).forEach(addStep);
  const words = ex.raw_answer ? ex.raw_answer.split(/(\s+)/) : [];
  let i = 0;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const tick = () => {
    if (reduce || i >= words.length) { renderFinal(ex); $("#answer").classList.remove("streaming"); return; }
    i = Math.min(words.length, i + 3);
    $("#answer").textContent = words.slice(0, i).join("");
    setTimeout(tick, 18);
  };
  tick();
}

function renderPassages(passages) {
  $("#passages").innerHTML = passages.map(p => {
    const ranks = Object.entries(p.ranks || {}).filter(([k]) => k !== "fused").map(([k, v]) => `${k} #${v + 1}`).join(" · ");
    const score = p.rerank_prob != null ? `skor ${p.score.toFixed(2)}` : `skor ${(+p.score).toFixed(3)}`;
    return `<li class="passage" data-article="${esc(p.article_id)}">
      <header><button class="title" data-id="${esc(p.chunk_id.split("#")[0])}">${esc(p.header)}</button><span class="score">${score}</span></header>
      <div class="ranks">${esc(ranks)}</div>
      <p>${esc(p.text)}</p></li>`;
  }).join("");
}

function addStep(s) {
  $("#steps-box").hidden = false;
  const args = Object.entries(s.args || {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ");
  const via = s.via ? ` <span class="hint">← "${esc(s.via)}"</span>` : "";
  $("#steps").insertAdjacentHTML("beforeend",
    `<li><b>${esc(TOOL_LABEL[s.tool] || s.tool)}</b> <code>${esc(args)}</code>${via}${s.error ? ' <span class="badge bad">hata</span>' : ""}</li>`);
}

function renderFinal(ans) {
  const a = $("#answer");
  a.classList.remove("streaming");
  a.innerHTML = renderAnswerText(ans.answer);
  a.classList.toggle("abstain", !!ans.abstained);
  $("#provider").textContent = providerLabel(ans.provider) + (ans.latency_s ? ` · ${ans.latency_s.toFixed(1)} sn` : "");
  const v = ans.verification || {};
  const sents = (v.sentences || []).filter(s => s.status !== "meta");
  const ok = sents.filter(s => s.status === "supported" || s.status === "weak");
  const bad = sents.filter(s => !(s.status === "supported" || s.status === "weak"));
  let html = "";
  if (ans.abstained) {
    const why = ans.retrieval_confidence != null && !sents.length ? "bulunan maddelerin ilgisi eşiğin altında" : "dayanaklı cümle kalmadı";
    html += `<span class="badge warn">Cevap verilmedi: ${esc(why)}</span>`;
  } else if (sents.length) {
    html += `<span class="badge ${bad.length ? "warn" : "ok"}">Atıf doğrulama: ${ok.length}/${sents.length} cümle dayanaklı</span>`;
  }
  const statusTr = { unsupported: "metinde dayanağı yok", uncited: "atıfsız", unknown_citation: "geçersiz atıf", number_mismatch: "sayı metinde yok" };
  if (bad.length && !ans.abstained) {
    html += `<div class="rejected">Çıkarılan cümleler: ${bad.map(s => `<s>${esc(s.text)}</s> <i>(${statusTr[s.status] || s.status})</i>`).join(" ")}</div>`;
  }
  $("#verify").innerHTML = html;
  const cited = new Set((ans.citations || []).map(c => c.split("/").slice(0, 2).join("/")));
  document.querySelectorAll(".passage").forEach(li => li.classList.toggle("cited", cited.has(li.dataset.article)));
}

function providerLabel(p) {
  if (!p) return "";
  if (p.startsWith("claude")) return "Claude · " + p.split(":")[1];
  if (p.startsWith("ollama")) return "Ollama · " + p.split(":").slice(1).join(":");
  return "çıkarımsal temel (LLM yok)";
}

/* ------------------------------------------------------------------ article drawer */
async function openArticle(id) {
  const artId = id.split("/").slice(0, 2).join("/");
  let art = state.articles[artId];
  if (!art && state.live) {
    const r = await fetch(`api/article?id=${encodeURIComponent(artId)}`);
    if (r.ok) art = await r.json();
  }
  if (!art) return;
  $("#drawer-law").textContent = art.law;
  const num = /^(Geçici|Ek)/.test(art.number) ? `${art.number}. Madde` : `Madde ${art.number}`;
  $("#drawer-title").textContent = `${num}${art.title ? " – " + art.title : ""}`;
  $("#drawer-section").textContent = art.section || "";
  $("#drawer-body").innerHTML = art.fikralar.map(f =>
    `<p class="${f.id === id ? "hl" : ""}" id="f-${esc(f.id)}"><span class="fid">${esc(f.id)}</span>${esc(f.text)}</p>`).join("");
  $("#drawer-source").innerHTML = art.source_url ? `Kaynak: <a href="${esc(art.source_url)}" rel="noopener" target="_blank">mevzuat.gov.tr</a>${art.retrieved_at ? ` (alındı ${esc(art.retrieved_at.slice(0, 10))})` : ""}` : "";
  const d = $("#drawer");
  d.hidden = false;
  $("#drawer-close").focus();
  const hl = d.querySelector("p.hl");
  if (hl) hl.scrollIntoView({ block: "center" });
}

/* ------------------------------------------------------------------ results tab */
function pct(v) { return v == null ? "–" : (100 * v).toFixed(1).replace(".", ","); }

/* grouped horizontal bars: rows = modes, series = embedders (max 3, fixed order) */
const dec = v => (v == null ? "–" : v.toFixed(2).replace(".", ","));

function barChart(rows, series, metric, max = 1, fmt = pct) {
  const colors = ["var(--series-1)", "var(--series-2)", "var(--series-3)"];
  const bh = 14, gap = 2, groupGap = 14, left = 190, width = 640, right = 56;
  const groupH = series.length * (bh + gap) - gap;
  const height = rows.length * (groupH + groupGap) + 24;
  const x = v => left + (width - left - right) * (v / max);
  let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(metric)}">`;
  for (let t = 0; t <= 4; t++) {
    const gx = x((max * t) / 4);
    svg += `<line class="grid" x1="${gx}" x2="${gx}" y1="0" y2="${height - 20}"/><text x="${gx}" y="${height - 6}" text-anchor="middle">${fmt((max * t) / 4)}</text>`;
  }
  rows.forEach((row, i) => {
    const y0 = i * (groupH + groupGap);
    svg += `<text x="${left - 10}" y="${y0 + groupH / 2 + 4}" text-anchor="end">${esc(row.label)}</text>`;
    series.forEach((s, j) => {
      const v = row.values[j];
      if (v == null) return;
      const y = y0 + j * (bh + gap);
      const w = Math.max(2, x(v) - left);
      svg += `<rect class="bar" x="${left}" y="${y}" width="${w}" height="${bh}" rx="3" fill="${colors[j]}"><title>${esc(row.label)} · ${esc(s)}: ${fmt(v)}</title></rect>`;
      svg += `<text class="val" x="${left + w + 6}" y="${y + bh - 3}">${fmt(v)}</text>`;
    });
  });
  svg += "</svg>";
  const legend = series.length > 1 ? `<div class="legend">${series.map((s, j) => `<span><i style="background:${colors[j]}"></i>${esc(s)}</span>`).join("")}</div>` : "";
  return `<div class="chart">${legend}${svg}</div>`;
}

function renderResults(res) {
  const out = [];
  const ret = res.retrieval;
  if (ret) {
    const embs = Object.keys(ret.embedders).slice(0, 3);
    const embLabel = e => (e.includes("mevzuat") ? "ince ayarlı e5-small" : "e5-small (temel)");
    const modes = ["bm25", "dense", "hybrid", "hybrid_rerank"];
    const rows = (m) => modes.map(mode => ({
      label: MODE_LABEL[mode],
      values: embs.map(e => ret.embedders[e].modes[mode]?.summary?.[m] ?? null),
    }));
    out.push(`<section class="card"><h3>Arama başarısı (recall@5)</h3>
      <p class="lede">${ret.questions} cevaplanabilir soruda, doğru maddenin ilk 5 sonuç içinde bulunma oranı (madde düzeyinde). BM25 vektör modelinden bağımsızdır.</p>
      ${barChart(rows("recall@5"), embs.map(embLabel), "recall@5")}</section>`);
    out.push(`<section class="card"><h3>Ortalama karşılıklı sıra (MRR)</h3>
      <p class="lede">Doğru maddenin kaçıncı sırada geldiği: 1,0 = her zaman ilk sırada.</p>
      ${barChart(rows("mrr"), embs.map(embLabel), "MRR", 1, dec)}</section>`);
    const tbl = [];
    embs.forEach(e => modes.forEach(mode => {
      const s = ret.embedders[e].modes[mode]?.summary;
      if (s) tbl.push(`<tr><td>${esc(MODE_LABEL[mode])} · ${esc(embLabel(e))}</td><td>${pct(s["recall@1"])}</td><td>${pct(s["recall@3"])}</td><td>${pct(s["recall@5"])}</td><td>${pct(s["recall@10"])}</td><td>${s.mrr.toFixed(3).replace(".", ",")}</td></tr>`);
    }));
    out.push(`<section class="card"><h3>Tablo</h3><div class="tablewrap"><table class="data"><thead><tr><th>Yöntem</th><th>R@1</th><th>R@3</th><th>R@5</th><th>R@10</th><th>MRR</th></tr></thead><tbody>${tbl.join("")}</tbody></table></div></section>`);
  }
  const ft = res.finetune;
  if (ft && ft.models && ft.models.finetuned) {
    const ms = ["recall@1", "recall@5", "recall@10", "mrr"];
    const rows = ms.map(m => ({ label: m === "mrr" ? "MRR" : m, values: [ft.models.base.heldout[m], ft.models.finetuned.heldout[m]] }));
    out.push(`<section class="card"><h3>Gömme modelinin ince ayarı</h3>
      <p class="lede">Eğitimde hiç görülmeyen kanunlardan (${esc((ft.heldout_laws || []).join(", "))}) üretilen ${ft.heldout_pairs} soru–madde çiftinde, tüm derlem üzerinde arama. Eğitim: ${ft.training?.train_pairs ?? "?"} çift, CPU'da ${Math.round((ft.training?.train_seconds ?? 0) / 60)} dk.</p>
      ${barChart(rows, ["temel e5-small", "ince ayarlı"], "fine-tune")}</section>`);
  }
  if (res.answers && res.answers.length) {
    const rows = res.answers.map(a => `<tr><td>${esc(providerLabel(a.provider))} · ${a.mode === "agent" ? "ajan" : "tek adım"}</td>
      <td>${pct(a.citation_precision)}</td><td>${pct(a.citation_recall)}</td><td>${pct(a.fact_recall)}</td><td>${pct(a.faithfulness)}</td>
      <td>${pct(a.abstention?.precision)}</td><td>${pct(a.abstention?.recall)}</td></tr>`).join("");
    out.push(`<section class="card"><h3>Cevap kalitesi</h3>
      <p class="lede">Atıf isabeti: atıf yapılan maddelerin doğru maddeler olma oranı. Bilgi: beklenen bilgilerin (süre, sayı, kavram) cevapta geçme oranı. Sadakat: doğrulayıcının dayanaklı bulduğu cümle oranı. "Bulamadım" isabeti/duyarlılığı: kapsam dışı sorularda.</p>
      <div class="tablewrap"><table class="data"><thead><tr><th>Sistem</th><th>Atıf isabeti</th><th>Atıf kapsamı</th><th>Bilgi</th><th>Sadakat</th><th>Bulamadım isabeti</th><th>Bulamadım duyarlılığı</th></tr></thead><tbody>${rows}</tbody></table></div></section>`);
  }
  $("#results").innerHTML = `<div class="results-grid">${out.join("")}</div>`;
}

/* ------------------------------------------------------------------ events */
document.addEventListener("click", ev => {
  const c = ev.target.closest(".cite, .passage .title");
  if (c) { openArticle(c.dataset.id); return; }
  if (ev.target.id === "drawer" || ev.target.id === "drawer-close") $("#drawer").hidden = true;
  const tab = ev.target.closest(".tabs button");
  if (tab) {
    document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-selected", b === tab ? "true" : "false"));
    ["ask", "results", "about"].forEach(t => ($(`#panel-${t}`).hidden = t !== tab.dataset.tab));
  }
});
document.addEventListener("keydown", ev => { if (ev.key === "Escape") $("#drawer").hidden = true; });
$("#ask-form").addEventListener("submit", ev => {
  ev.preventDefault();
  if (state.live) ask($("#q").value, currentMode());
});
$("#q").addEventListener("keydown", ev => {
  if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); $("#ask-form").requestSubmit(); }
});
boot();
