"use strict";

// A comparison shares the current photo with the single-image workspace.
// Never count comparison runs as extra scans in the user's session history.
const comparison = {catalog: [], data: null, split: "validation", controller: null};
const pct = n => n == null ? "—" : (n * 100).toFixed(1) + "%";
const readyModels = () => comparison.catalog.filter(m => m.status === "ready");

function comparisonMessage(text = "", kind = "") {
  const box = $("compare-message");
  box.className = "message " + kind;
  box.textContent = text;
  box.hidden = !text;
}

function comparisonControls() {
  const running = !!comparison.controller;
  const count = readyModels().length;
  const hasInput = !!state.file;
  $("compare-run").disabled = !running && (!hasInput || count < 2);
  $("compare-run").textContent = running ? "Cancel" : count >= 2 ? "Compare " + count + " models →" : "Compare models";
  $("compare-export").disabled = !comparison.data || running;
  $("compare-device").disabled = running;
  $("compare-threshold").disabled = running;
  $("compare-filename").textContent = hasInput ? state.file.name : "Choose a photo";
  $("compare-change").textContent = hasInput ? "Change photo" : "Drop or browse · JPG, PNG, WebP";
  $("compare-preview").hidden = !hasInput;
  $("compare-icon").hidden = hasInput;
  if (hasInput) $("compare-preview").src = state.preview;
  else $("compare-preview").removeAttribute("src");
  const value = Number($("compare-threshold").value);
  $("compare-value").textContent = value + "%";
  $("compare-low").textContent = "Detection " + Math.min(25, value) + "% · 640 px";
}

function clearComparison() {
  comparison.controller?.abort();
  comparison.controller = null;
  comparison.data = null;
  $("zoom-image").removeAttribute("src");
  comparisonMessage();
  comparisonControls();
  renderCards();
  if (comparison.catalog.length && readyModels().length < 2)
    comparisonMessage("At least two validated checkpoints are required. Check the model files below.", "warning");
}

async function loadExperiments() {
  try {
    const response = await fetch("/api/experiments", {cache: "no-store"});
    if (!response.ok) throw Error("Could not load the experiment records.");
    comparison.catalog = (await response.json()).experiments;
    clearComparison();
    renderMetrics();
    const ids = new Map(comparison.catalog.map(m => [m.model, m.id]));
    for (const option of $("model").options)
      if (ids.has(option.value)) option.textContent = ids.get(option.value) + " · " + option.value;
  } catch (error) {
    comparisonMessage("Experiment records unavailable. Refresh after checking the server.", "error");
  }
}

function renderMetrics() {
  const split = comparison.split;
  const body = $("experiment-body");
  body.replaceChildren();
  $("split-description").textContent = split === "test"
    ? "Test · 505 images · previously used for E01 and E02"
    : "Validation · 1,008 images · training log at best mAP50–95";
  for (const model of comparison.catalog) {
    const scores = model[split], speed = model.latency;
    const row = el("tr");
    const label = el("th", model.id + " · " + model.model.split(" — ")[1]);
    label.scope = "row";
    row.append(label);
    for (const key of ["precision", "recall", "map50", "map50_95"])
      row.append(el("td", pct(scores?.[key])));
    for (const key of ["median_ms", "p95_ms", "throughput_fps"])
      row.append(el("td", speed ? speed[key].toFixed(2) + (key === "throughput_fps" ? "" : " ms") : "—"));
    row.append(el("td", model.weights_bytes ? (model.weights_bytes / 1e6).toFixed(2) + " MB" : "—"));
    body.append(row);
  }
}

function renderCards() {
  const cards = $("compare-cards");
  cards.replaceChildren();
  const data = comparison.data;
  for (const model of comparison.catalog) {
    const result = data?.results.find(r => r.id === model.id);
    const card = el("article", undefined, "card compare-card");
    const head = el("div", undefined, "model-title");
    const [family, title] = model.model.split(" — ");
    head.append(el("span", model.id, "model-id"), el("h2", title), el("span", family, "muted"));
    card.append(head);
    if (!result) {
      const panel = el("div", undefined, "comparison-empty");
      const ready = model.status === "ready";
      const status = ready ? (comparison.controller ? "Analyzing…" : "Ready") :
        model.status === "missing" ? "Checkpoint missing" : "Checkpoint invalid";
      panel.append(el("span", status, ready ? "model-ok" : "model-off"));
      if (ready && model.weights_bytes) panel.append(el("small", (model.weights_bytes / 1e6).toFixed(2) + " MB"));
      card.append(panel);
    } else {
      const view = el("button", undefined, "preview-button");
      view.setAttribute("aria-label", "Enlarge " + model.id + " annotations");
      const image = el("img");
      image.alt = title + " detections";
      image.src = result.image;
      view.append(image, el("span", "↗", "enlarge"));
      view.addEventListener("click", () => {
        $("zoom-image").src = result.image;
        $("zoom-title").textContent = model.id + " · " + model.model;
        $("compare-zoom").showModal();
      });
      const summary = el("div", undefined, "result-summary");
      for (const [value, label] of [[result.rows.length, "Detections"], [result.counts.Uncertain, "Review"],
          [result.processing_ms.toFixed(1) + " ms", "Processing"]]) {
        const metric = el("div");
        metric.append(el("strong", value), el("small", label));
        summary.append(metric);
      }
      const rows = el("div", undefined, "prediction-list");
      if (!result.rows.length) rows.append(el("p", "No detection above the threshold.", "muted"));
      result.rows.forEach((row, index) => {
        const line = el("div", undefined, "prediction");
        const label = row.label[0] + row.label.slice(1).toLowerCase();
        line.append(el("span", "#" + (index + 1) + " " + label), el("strong", pct(row.confidence)),
          el("span", row.category === "Uncertain" ? "Review" : row.category, "tag " + row.category));
        line.title = row.reason;
        rows.append(line);
      });
      const save = el("a", "Download PNG ↓", "secondary");
      save.href = result.image;
      save.download = model.id + "_annotated.png";
      card.append(view, summary, rows, save);
    }
    cards.append(card);
  }
  $("compare-note").textContent = data
    ? data.width + " × " + data.height + " px · " + (data.device === "0" ? "NVIDIA GPU" : "CPU") +
      " · One warm-up per model. Times cover detection, sorting and annotation only. Review all suggestions. More detections do not imply higher accuracy."
    : "Detectors run one at a time with the same photo, thresholds, device and sorting rules.";
}

function pickComparison(file) {
  if (!file) return;
  if (file.size > 20 * 1024 * 1024 || !/^image\/(jpeg|png|webp)$/.test(file.type)) {
    comparisonMessage("Choose a JPEG, PNG or WebP image up to 20 MB.", "error");
    return;
  }
  setMode("upload");
  setFile(file);
  $("compare-file").value = "";
}

async function runComparison() {
  if (comparison.controller) {
    clearComparison();
    comparisonMessage("Comparison cancelled. A running inference may finish on the server.");
    return;
  }
  if (!state.file || readyModels().length < 2) return;
  clearComparison();
  const controller = new AbortController();
  comparison.controller = controller;
  comparisonControls();
  renderCards();
  comparisonMessage("Comparing " + readyModels().map(m => m.id).join(", ") + " sequentially…");
  try {
    const params = new URLSearchParams({device: $("compare-device").value,
      threshold: String(Number($("compare-threshold").value) / 100)});
    const res = await fetch("/api/compare?" + params, {method: "POST", signal: controller.signal,
      headers: {"Content-Type": "application/octet-stream"}, body: state.file});
    const data = await res.json();
    if (controller.signal.aborted) return;
    if (!res.ok) throw Error(typeof data.detail === "string" ? data.detail : "Comparison failed.");
    const ready = readyModels();
    if (data.results.length !== ready.length ||
        data.results.some(r => !ready.some(m => m.id === r.id && m.sha256 === r.sha256)))
      throw Error("Checkpoints changed during this session. Refresh before comparing.");
    comparison.data = data;
    comparisonMessage();
  } catch (err) {
    if (!controller.signal.aborted) comparisonMessage(err.message, "error");
  } finally {
    if (comparison.controller === controller) {
      comparison.controller = null;
      comparisonControls();
      renderCards();
    }
  }
}

function exportComparison() {
  const data = comparison.data;
  if (!data) return;
  const rows = [["experiment","model","checkpoint_sha256","image_sha256","rules_sha256","device",
    "imgsz","detection_threshold","decision_threshold","processing_ms","detections","object_id",
    "material","confidence","category","reason","x1","y1","x2","y2"]];
  for (const m of data.results) {
    const prefix = [m.id,m.model,m.sha256,data.image_sha256,data.rules_sha256,m.device,m.imgsz,
      m.detection_threshold,m.threshold,m.processing_ms,m.rows.length];
    if (!m.rows.length) rows.push([...prefix, ...Array(9).fill("")]);
    m.rows.forEach((r,i) => rows.push([...prefix,i+1,r.label,r.confidence,r.category,r.reason,...r.bbox]));
  }
  download(csv(rows), "model_comparison.csv", "text/csv;charset=utf-8");
}

for (const btn of qa("[data-split]")) btn.addEventListener("click", () => {
  comparison.split = btn.dataset.split;
  for (const option of qa("[data-split]")) {
    option.classList.toggle("active", option === btn);
    option.setAttribute("aria-pressed", String(option === btn));
  }
  renderMetrics();
});
$("compare-run").addEventListener("click", runComparison);
$("compare-export").addEventListener("click", exportComparison);
$("compare-file").addEventListener("change", e => pickComparison(e.target.files[0]));
$("compare-drop").addEventListener("keydown", e => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("compare-file").click(); }
});
$("compare-drop").addEventListener("dragover", e => e.preventDefault());
$("compare-drop").addEventListener("drop", e => { e.preventDefault(); pickComparison(e.dataTransfer.files[0]); });
$("to-compare").addEventListener("click", () => navigate("compare"));
$("to-single").addEventListener("click", () => navigate("analyze"));
$("compare-device").addEventListener("change", () => {
  $("device").value = $("compare-device").value;
  clearResult();
  clearComparison();
});
$("compare-threshold").addEventListener("input", () => {
  $("threshold").value = $("compare-threshold").value;
  $("threshold-value").textContent = $("threshold").value + "%";
  clearResult();
  clearComparison();
});
$("threshold").addEventListener("input", () => {
  $("compare-threshold").value = $("threshold").value;
  clearComparison();
});
$("device").addEventListener("change", () => {
  $("compare-device").value = $("device").value;
  clearComparison();
});
$("dropzone").addEventListener("keydown", e => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); }
});
setMode("upload");
if (globalThis.location?.hash === "#compare") navigate("compare");
comparisonMessage("Checking local checkpoints and experiment records…");
loadModels().then(loadExperiments);
