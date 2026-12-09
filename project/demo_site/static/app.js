"use strict";
// Front end of the waste-sorting demo. All predictions come from the local server (/api/predict).

const $ = (s, el = document) => el.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k === "text") n.textContent = v; else n.setAttribute(k, v);
  }
  for (const k of kids) if (k != null) n.append(k);
  return n;
};
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";

const BIN_INFO = {
  "PAPER bin": ["cardboard", "paper"], "PLASTIC & METAL bin": ["plastic", "metal"],
  "GLASS bin": ["glass"], "GENERAL waste": ["trash"],
};
const COND_TEXT = {
  none: "the original photo", blur9: "a 9×9 Gaussian blur", blur21: "a strong 21×21 Gaussian blur",
  dark: "the photo made 50% darker", bright: "the photo made brighter (+60)", gray: "the photo converted to grayscale",
};
const FIG_TEXT = {
  "class_counts.png": ["Images per class", "The dataset is imbalanced: trash has only 137 photos."],
  "samples.png": ["Sample photos", "Two random photos per class."],
  "histograms_edges.png": ["Colour histograms and edge density", "Classical analysis (Modules 1–2): classes overlap."],
  "canny_thresholds.png": ["Canny thresholds", "Low, medium and high hysteresis thresholds."],
  "augmented_batch.png": ["Augmented training batch", "Flips, rotation and colour jitter (training only)."],
  "loss_simplecnn.png": ["SimpleCNN loss curves", "Training vs validation loss and accuracy."],
  "loss_resnet18.png": ["ResNet-18 loss curves", "Fine-tuning converges in a few epochs."],
  "loss_mobilenet.png": ["MobileNetV3 loss curves", "The final model's training history."],
  "confusion_matrices.png": ["Confusion matrices", "Baseline, scratch CNN and final model on the test set."],
  "misclassified.png": ["Misclassified test photos", "Where the final model goes wrong."],
  "confidence.png": ["Confidence of right vs wrong answers", "Why the 70% 'unsure' rule works."],
  "conv1_kernels.png": ["Learned first-layer kernels", "Many look like Sobel-style edge detectors."],
  "gradcam_grid.png": ["Grad-CAM examples", "Top: correct. Bottom: errors."],
  "tsne.png": ["t-SNE feature map", "Hand-made features vs features learned by ResNet-18."],
};

const state = { info: null, source: null, cls: "", offset: 0, busy: false };

async function api(path, opts) {
  let r;
  try { r = await fetch(path, opts); } catch { throw new Error("Server not reachable. Start run_demo.bat and refresh this page."); }
  let body = null;
  try { body = await r.json(); } catch { /* non-JSON */ }
  if (!r.ok) throw new Error(body && body.error ? body.error : `Server error (${r.status}).`);
  return body;
}

function setStatus(text, cls) { const s = $("#serverStatus"); s.textContent = text; s.className = "status " + (cls || ""); }

// ---------------- start-up ----------------
async function boot() {
  try {
    const [health, info] = await Promise.all([api("/api/health"), api("/api/info")]);
    state.info = info;
    setStatus(`Model server connected · ${health.models_loaded.length} models loaded · ${info.n_samples} test photos`, "ok");
    renderKpis(); renderBins(); renderModels(); renderResults(); renderGallery(); renderFilter(); loadThumbs(true);
  } catch (e) {
    setStatus(e.message, "err");
    $("#kpis").replaceChildren(el("div", { class: "kpi" }, el("div", { class: "l", text: "Results need the model server. Start run_demo.bat, then refresh." })));
  }
}

function finalRow() {
  const i = state.info; return i.test_summary.find((r) => r.model === i.final_model) || i.test_summary[0];
}
function deployRow(name) { return state.info.deployment.find((d) => d.model === name.replace(" + TTA", "")); }

function renderKpis() {
  const f = finalRow(), d = deployRow(f.model);
  const k = (v, l) => el("div", { class: "kpi" }, el("div", { class: "v", text: v }), el("div", { class: "l", text: l }));
  $("#kpis").replaceChildren(
    k(pct(f.accuracy), `test accuracy of the final model (${f.model.split(" (")[0]})`),
    k(f["macro F1"].toFixed(3), "macro F1 over the six classes"),
    k(d ? d["CPU ms / image"] + " ms" : "—", "to classify one photo on a laptop CPU"),
    k(d ? d["size (MB)"] + " MB" : "—", "model size, small enough for a smart bin"));
}

function renderBins() {
  $("#bins").replaceChildren(...Object.entries(BIN_INFO).map(([b, cs]) =>
    el("div", { class: "bin" }, el("b", { text: b }), el("span", { text: cs.join(" · ") }))));
}

function renderModels() {
  const sel = $("#modelSel"); sel.replaceChildren();
  for (const [k, name] of Object.entries(state.info.models)) {
    const final = k === state.info.final_key;
    sel.append(el("option", { value: k, text: name + (final ? " — final model" : "") }));
  }
  sel.value = state.info.final_key;
}

// ---------------- sample picker ----------------
function renderFilter() {
  const f = $("#classFilter"); f.replaceChildren();
  for (const c of ["", ...state.info.classes]) {
    const n = c ? state.info.samples_per_class[c] : state.info.n_samples;
    const b = el("button", { class: "chip" + (c === state.cls ? " active" : ""), type: "button", text: `${c || "all"} (${n})` });
    b.onclick = () => { state.cls = c; renderFilter(); loadThumbs(true); };
    f.append(b);
  }
}

async function loadThumbs(reset) {
  if (reset) { state.offset = 0; $("#thumbs").replaceChildren(); }
  try {
    const q = new URLSearchParams({ cls: state.cls, limit: 24, offset: state.offset });
    const res = await api("/api/samples?" + q);
    for (const it of res.items) {
      const b = el("button", { class: "thumb", type: "button", title: `Test photo #${it.id} — true class: ${it.label}` },
        el("img", { src: it.url, alt: `${it.label} test photo`, loading: "lazy" }), el("span", { text: it.label }));
      b.onclick = () => { document.querySelectorAll(".thumb.sel").forEach((t) => t.classList.remove("sel")); b.classList.add("sel");
        choose({ kind: "sample", id: it.id, label: it.label, url: it.url }); };
      $("#thumbs").append(b);
    }
    state.offset += res.items.length;
    $("#thumbCount").textContent = `${state.offset} of ${res.total} shown`;
    $("#moreBtn").hidden = state.offset >= res.total;
  } catch (e) { $("#thumbCount").textContent = e.message; }
}

function choose(src) {
  state.source = src;
  $("#chosen").hidden = false;
  $("#chosenImg").src = src.url;
  $("#chosenTitle").textContent = src.kind === "sample" ? `Test photo #${src.id}` : src.file.name;
  $("#chosenSub").textContent = src.kind === "sample" ? `True class: ${src.label}` : `Your upload · ${(src.file.size / 1024).toFixed(0)} KB · true class unknown`;
  $("#runBtn").disabled = $("#allBtn").disabled = false;
}

function pickFile(file) {
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) { showError("The file is larger than 10 MB."); return; }
  choose({ kind: "upload", file, url: URL.createObjectURL(file) });
}

// ---------------- prediction ----------------
function formData(model) {
  const fd = new FormData();
  if (state.source.kind === "sample") fd.append("sample_id", state.source.id); else fd.append("file", state.source.file);
  fd.append("model", model); fd.append("condition", $("#condSel").value);
  return fd;
}

function busy(on, text) {
  state.busy = on;
  $("#runBtn").disabled = $("#allBtn").disabled = on || !state.source;
  if (on) {
    $("#resultEmpty").hidden = true; $("#resultBody").hidden = false;
    $("#resultBody").replaceChildren(el("div", { class: "empty" }, el("div", { class: "spinner" }), el("b", { text }),
      el("span", { text: "The model is running on this computer…" })));
  }
}

function showError(msg) {
  $("#resultEmpty").hidden = true; $("#resultBody").hidden = false;
  $("#resultBody").replaceChildren(el("div", { class: "error", role: "alert", text: msg }));
}

async function run() {
  if (!state.source || state.busy) return;
  busy(true, "Classifying…");
  try { renderOne(await api("/api/predict", { method: "POST", body: formData($("#modelSel").value) })); }
  catch (e) { showError(e.message); }
  finally { busy(false); }
}

async function runAll() {
  if (!state.source || state.busy) return;
  busy(true, "Running all four models…");
  try { renderAll(await api("/api/predict", { method: "POST", body: formData("all") })); }
  catch (e) { showError(e.message); }
  finally { busy(false); }
}

function verdictBadges(r) {
  const out = [];
  if (r.correct === true) out.push(el("span", { class: "badge ok", text: "✓ Correct" }));
  if (r.correct === false) out.push(el("span", { class: "badge bad", text: `✗ Wrong — true class: ${r.true_label}` }));
  if (r.correct === null) out.push(el("span", { class: "badge info", text: "Your photo — true class unknown" }));
  return out;
}

function probBars(r) {
  const thr = state.info.threshold;
  const items = Object.entries(r.probabilities).sort((a, b) => b[1] - a[1]);
  return el("div", { class: "probs" }, ...items.map(([c, p], i) => {
    const fill = el("div", { class: "fill" }); requestAnimationFrame(() => { fill.style.width = pct(p); });
    const track = el("div", { class: "track" }, fill);
    if (i === 0) { const t = el("div", { class: "thr", title: `${pct(thr, 0)} threshold` }); t.style.left = pct(thr); track.append(t); }
    return el("div", { class: "prob" + (i === 0 ? " top" : "") }, el("span", { text: c }), track, el("span", { class: "val", text: pct(p) }));
  }));
}

function renderOne(r) {
  const body = $("#resultBody");
  const head = el("div", { class: "verdict" }, el("span", { class: "cls", text: r.label }),
    r.confidence != null ? el("span", { class: "badge info", text: `${pct(r.confidence)} confident` }) : null,
    el("span", { class: "badge " + (r.unsure ? "warn" : "ok"), text: r.unsure ? "UNSURE: ask a human" : `Open the ${r.bin}` }),
    ...verdictBadges(r));
  const imgs = el("div", { class: "imgs" },
    el("figure", {}, el("img", { src: r.input_png, alt: "Input as the model sees it" }),
      el("figcaption", { text: `What the model sees: ${COND_TEXT[r.condition]}, resized to 256×192` })),
    r.cam_png ? el("figure", {}, el("img", { src: r.cam_png, alt: "Grad-CAM heat map" }),
      el("figcaption", { text: "Grad-CAM: red areas drove the decision" })) : null);
  const thr = pct(state.info.threshold, 0);
  const steps = el("ol", {},
    el("li", { text: `Input: ${r.source}, with ${COND_TEXT[r.condition]}.` }),
    el("li", { text: "Pre-processing: BGR→RGB, resize to 256×192 (INTER_AREA), ImageNet normalisation." }),
    el("li", { text: `Model: ${r.model} produced six scores; softmax turned them into the probabilities above.` }),
    el("li", { text: r.confidence == null ? r.note :
      (r.unsure ? `The top probability (${pct(r.confidence)}) is below ${thr}, so the bin would NOT guess and asks a human.`
        : `The top probability (${pct(r.confidence)}) is at least ${thr}, so the bin opens: ${r.bin}.`) }),
    el("li", { text: `Time on this computer: ${r.ms} ms (including the heat map).` }));
  body.replaceChildren(head, imgs,
    r.probabilities ? el("div", {}, el("h3", { text: "Probability for each class" }), probBars(r)) : el("p", { class: "muted", text: r.note }),
    el("div", { class: "explain" }, el("b", { text: "What just happened" }), steps));
}

function renderAll(res) {
  const rows = res.results.map((r) => el("tr", {},
    el("td", { text: r.model }), el("td", { text: r.label }),
    el("td", { class: "num", text: r.confidence == null ? "—" : pct(r.confidence) }),
    el("td", { text: r.decision }),
    el("td", { text: r.correct === null ? "unknown" : (r.correct ? "✓ correct" : "✗ wrong") })));
  const t = el("table", {}, el("thead", {}, el("tr", {}, ...["Model", "Prediction", "Confidence", "Bin decision", "Result"].map((h) => el("th", { text: h })))),
    el("tbody", {}, ...rows));
  const truth = res.results[0].true_label;
  $("#resultBody").replaceChildren(
    el("h3", { text: "Same photo, four models" }),
    el("p", { class: "small muted", text: `Input: ${res.source} · condition: ${COND_TEXT[res.condition]} · true class: ${truth || "unknown"} · ${res.ms} ms in total` }),
    el("div", { class: "table-wrap" }, t),
    el("div", { class: "explain", text: "The SVM uses hand-made HSV-histogram + HOG features; the three CNNs learn their own features. Press Classify for one model to see its probabilities and heat map." }));
}

// ---------------- results ----------------
function renderResults() {
  const i = state.info;
  const cols = ["accuracy", "macro precision", "macro recall", "macro F1"];
  const tbody = el("tbody", {}, ...i.test_summary.map((r) => el("tr", { class: r.model === i.final_model ? "final" : "" },
    el("td", { text: r.model + (r.model === i.final_model ? " ★" : "") }), ...cols.map((c) => el("td", { class: "num", text: r[c].toFixed(3) })))));
  $("#summaryTable").replaceChildren(el("table", {}, el("thead", {}, el("tr", {}, el("th", { text: "Model" }), ...cols.map((c) => el("th", { class: "num", text: c })))), tbody));
  const v = i.val_acc[i.final_model];
  $("#finalNote").textContent = `★ Final model, chosen on the validation set (validation accuracy ${v != null ? pct(v) : "—"}), not on the test set.`;

  const bar = (label, val, max = 1) => { const f = el("div", { class: "fill" }); f.style.width = pct(val / max);
    return el("div", { class: "bar" }, el("span", { text: label }), el("div", { class: "track" }, f), el("span", { class: "val", text: pct(val) })); };
  $("#accBars").replaceChildren(...i.test_summary.map((r) => bar(r.model.replace(" (fine-tuned)", "").replace(" (scratch)", ""), r.accuracy)));
  const names = { original: "Original", "Gaussian blur 9x9": "Blur 9×9", "Gaussian blur 21x21": "Blur 21×21", "darker (x0.5)": "Darker ×0.5", "brighter (+60)": "Brighter +60", grayscale: "Grayscale" };
  $("#robustBars").replaceChildren(...Object.entries(i.robustness).map(([k, val]) => bar(names[k] || k, val)));

  const dcols = ["test accuracy", "CPU ms / image", "size (MB)", "parameters"];
  $("#deployTable").replaceChildren(el("table", {}, el("thead", {}, el("tr", {}, el("th", { text: "Model" }), ...dcols.map((c) => el("th", { class: "num", text: c })))),
    el("tbody", {}, ...i.deployment.map((d) => el("tr", { class: i.final_model.startsWith(d.model) ? "final" : "" }, el("td", { text: d.model }),
      ...dcols.map((c) => el("td", { class: "num", text: typeof d[c] === "number" && c === "test accuracy" ? d[c].toFixed(3) : String(d[c]) })))))));
}

function renderGallery() {
  const g = $("#gallery"); g.replaceChildren();
  const figs = state.info.figures;
  if (!figs.length) { g.append(el("p", { class: "muted", text: "No figures found: run the project notebook first." })); return; }
  for (const f of Object.keys(FIG_TEXT).filter((x) => figs.includes(x))) {
    const [t, d] = FIG_TEXT[f];
    const fig = el("figure", { tabindex: "0" }, el("img", { src: "/static/figures/" + f, alt: t, loading: "lazy" }),
      el("figcaption", {}, el("b", { text: t }), el("span", { class: "muted", text: d })));
    const open = () => { const lb = $("#lightbox"); $("img", lb).src = "/static/figures/" + f; $("img", lb).alt = t; lb.hidden = false; };
    fig.onclick = open; fig.onkeydown = (e) => { if (e.key === "Enter") open(); };
    g.append(fig);
  }
}

// ---------------- wiring ----------------
document.querySelectorAll(".tab").forEach((t) => t.onclick = () => {
  document.querySelectorAll(".tab").forEach((x) => { x.classList.toggle("active", x === t); x.setAttribute("aria-selected", x === t); });
  $("#tab-samples").hidden = t.dataset.tab !== "samples"; $("#tab-upload").hidden = t.dataset.tab !== "upload";
});
$("#moreBtn").onclick = () => loadThumbs(false);
$("#fileInput").onchange = (e) => pickFile(e.target.files[0]);
const drop = $("#drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => pickFile(e.dataTransfer.files[0]));
$("#runBtn").onclick = run;
$("#allBtn").onclick = runAll;
$("#menuBtn").onclick = () => { const n = $("#nav"); const o = n.classList.toggle("open"); $("#menuBtn").setAttribute("aria-expanded", o); };
document.querySelectorAll("#nav a").forEach((a) => a.onclick = () => $("#nav").classList.remove("open"));
$("#lightbox").onclick = () => { $("#lightbox").hidden = true; };
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#lightbox").hidden = true; });
boot();
