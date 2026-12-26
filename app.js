// RentPredictor UI: trains the model in the browser, wires sliders/toggles
// to live predictions, and draws the held-out scatter + training loss curve.
(function () {
  const M = window.RentPredictor;
  const data = window.RENT_DATA;
  const { train, test } = M.splitDataset(data.listings);
  const model = M.train(train);
  const metrics = M.evaluate(model, test);

  const LABELS = {
    base: "Base rent",
    bedrooms: "Bedrooms",
    distanceKm: "Distance to campus",
    furnished: "Furnished",
    utilities: "Utilities included",
    bathrooms: "Bathrooms",
  };
  const COEF_TEXT = {
    bedrooms: (v) => `Each extra bedroom adds about ${money(v)}`,
    distanceKm: (v) => `Each km from campus subtracts about ${money(-v)}`,
    furnished: (v) => `Furnished adds about ${money(v)}`,
    utilities: (v) => `Utilities included adds about ${money(v)}`,
    bathrooms: (v) => `Each extra bathroom adds about ${money(v)}`,
  };

  const $ = (id) => document.getElementById(id);
  function money(v) {
    const sign = v < 0 ? "−" : "";
    return sign + "$" + Math.abs(Math.round(v)).toLocaleString("en-CA");
  }
  function signedMoney(v) {
    return (v < 0 ? "−$" : "+$") + Math.abs(Math.round(v)).toLocaleString("en-CA");
  }

  // Stats header + held-out metrics.
  $("stat-dataset").textContent = data.listings.length;
  $("stat-train").textContent = train.length;
  $("stat-test").textContent = test.length;
  $("stat-r2").textContent = metrics.r2.toFixed(3);
  $("stat-mae").textContent = money(metrics.mae);
  $("test-count").textContent = test.length;

  // Learned coefficients in plain English.
  $("coefficients").innerHTML = M.FEATURES.map((f) => {
    const v = model.coefficients[f];
    return `<li><span class="name">${COEF_TEXT[f](v)}</span>`
      + `<span class="value ${v < 0 ? "negative" : "positive"}">${signedMoney(v)}</span></li>`;
  }).join("");

  // Inputs, persisted locally.
  const DEFAULTS = { bedrooms: 3, distanceKm: 1.2, furnished: 1, utilities: 1, bathrooms: 2 };
  let state = { ...DEFAULTS };
  try {
    const saved = JSON.parse(localStorage.getItem("rentpredictor-v1"));
    if (saved) state = M.clampInput({ ...DEFAULTS, ...saved });
  } catch (e) { /* fresh start */ }

  const sliders = ["bedrooms", "distanceKm", "bathrooms"];
  const toggles = ["furnished", "utilities"];
  for (const id of sliders) $(id).value = state[id];
  for (const id of toggles) $(id).checked = state[id] === 1;

  function render() {
    $("bedrooms-out").textContent = state.bedrooms;
    $("distanceKm-out").textContent = Number(state.distanceKm).toFixed(1) + " km";
    $("bathrooms-out").textContent = state.bathrooms;
    const prediction = M.predict(model, state);
    $("prediction").textContent = money(prediction) + " / mo";

    const parts = M.contributions(model, state);
    const maxAbs = Math.max(...parts.map((p) => Math.abs(p.amount)), 1);
    $("breakdown").innerHTML = parts.map((p) => {
      const cls = p.amount < 0 ? "negative" : "positive";
      const width = Math.max(2, (Math.abs(p.amount) / maxAbs) * 100);
      const detail = p.feature === "distanceKm"
        ? ` (${Number(state.distanceKm).toFixed(1)} km)`
        : p.feature === "bedrooms" || p.feature === "bathrooms"
          ? ` (× ${state[p.feature]})` : "";
      return `<li><span class="name">${LABELS[p.feature]}${detail}</span>`
        + `<span class="track"><span class="fill ${cls}" style="width:${width}%"></span></span>`
        + `<span class="value ${cls}">${p.feature === "base" ? money(p.amount) : signedMoney(p.amount)}</span></li>`;
    }).join("");

    try { localStorage.setItem("rentpredictor-v1", JSON.stringify(state)); } catch (e) {}
  }

  // Predictions are O(1) (model trains once on load); rAF-throttling keeps
  // slider drags at display refresh rate with no redundant DOM writes.
  let renderQueued = false;
  function queueRender() {
    if (renderQueued) return;
    renderQueued = true;
    requestAnimationFrame(() => { renderQueued = false; render(); });
  }
  for (const id of sliders) {
    $(id).addEventListener("input", (e) => { state[id] = Number(e.target.value); queueRender(); });
  }
  for (const id of toggles) {
    $(id).addEventListener("change", (e) => { state[id] = e.target.checked ? 1 : 0; queueRender(); });
  }
  render();

  // --- Canvas helpers (HiDPI-aware) ---
  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    // Remember logical size so redraws (resize/rotation) don't compound DPR.
    if (!canvas.dataset.logicalW) {
      canvas.dataset.logicalW = canvas.width;
      canvas.dataset.logicalH = canvas.height;
    }
    const w = Number(canvas.dataset.logicalW), h = Number(canvas.dataset.logicalH);
    canvas.width = w * dpr; canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    return { ctx, w, h };
  }

  // Actual vs predicted scatter for the held-out set.
  function drawScatter() {
    const { ctx, w, h } = setupCanvas($("scatter"));
    const pad = { l: 58, r: 14, t: 14, b: 42 };
    const vals = metrics.points.flatMap((p) => [p.actual, p.predicted]);
    const lo = Math.floor(Math.min(...vals) / 500) * 500;
    const hi = Math.ceil(Math.max(...vals) / 500) * 500;
    const X = (v) => pad.l + ((v - lo) / (hi - lo)) * (w - pad.l - pad.r);
    const Y = (v) => h - pad.b - ((v - lo) / (hi - lo)) * (h - pad.t - pad.b);
    ctx.font = "12px system-ui, sans-serif";
    ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b"; ctx.lineWidth = 1;
    for (let v = lo; v <= hi; v += 1000) {
      ctx.beginPath(); ctx.moveTo(X(v), pad.t); ctx.lineTo(X(v), h - pad.b); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(w - pad.r, Y(v)); ctx.stroke();
      ctx.textAlign = "center"; ctx.fillText("$" + v / 1000 + "k", X(v), h - pad.b + 18);
      ctx.textAlign = "right"; ctx.fillText("$" + v / 1000 + "k", pad.l - 6, Y(v) + 4);
    }
    ctx.setLineDash([6, 5]); ctx.strokeStyle = "#94a3b8";
    ctx.beginPath(); ctx.moveTo(X(lo), Y(lo)); ctx.lineTo(X(hi), Y(hi)); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#0f766e";
    for (const p of metrics.points) {
      ctx.beginPath(); ctx.arc(X(p.actual), Y(p.predicted), 4.5, 0, Math.PI * 2);
      ctx.globalAlpha = 0.75; ctx.fill(); ctx.globalAlpha = 1;
    }
    ctx.fillStyle = "#334155"; ctx.textAlign = "center";
    ctx.fillText("Actual rent", (pad.l + w - pad.r) / 2, h - 6);
    ctx.save(); ctx.translate(14, (pad.t + h - pad.b) / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText("Predicted rent", 0, 0); ctx.restore();
  }

  // Training loss curve (log scale — loss falls by ~40×).
  function drawLoss() {
    const { ctx, w, h } = setupCanvas($("loss"));
    const pad = { l: 44, r: 14, t: 12, b: 34 };
    const hist = model.lossHistory;
    const maxEpoch = hist[hist.length - 1].epoch;
    const logLo = Math.log10(Math.min(...hist.map((p) => p.loss)) * 0.8);
    const logHi = 0.1;
    const X = (e) => pad.l + (e / maxEpoch) * (w - pad.l - pad.r);
    const Y = (l) => h - pad.b - ((Math.log10(l) - logLo) / (logHi - logLo)) * (h - pad.t - pad.b);
    ctx.font = "12px system-ui, sans-serif";
    ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b";
    for (const l of [1, 0.1, 0.01]) {
      if (l < Math.pow(10, logLo)) continue;
      ctx.beginPath(); ctx.moveTo(pad.l, Y(l)); ctx.lineTo(w - pad.r, Y(l)); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(String(l), pad.l - 6, Y(l) + 4);
    }
    ctx.strokeStyle = "#0f766e"; ctx.lineWidth = 2.5; ctx.beginPath();
    hist.forEach((p, i) => (i === 0 ? ctx.moveTo(X(p.epoch), Y(p.loss)) : ctx.lineTo(X(p.epoch), Y(p.loss))));
    ctx.stroke();
    ctx.fillStyle = "#334155"; ctx.textAlign = "center";
    ctx.fillText("Epoch (full pass over training data)", (pad.l + w - pad.r) / 2, h - 6);
    const first = hist[0].loss, last = hist[hist.length - 1].loss;
    $("loss-note").textContent =
      `Loss (mean squared error, standardized) fell from ${first.toFixed(2)} to ${last.toFixed(3)} `
      + `over ${maxEpoch.toLocaleString()} epochs of gradient descent. Log scale.`;
  }

  drawScatter();
  drawLoss();
  // Redraw charts crisply on resize/rotation, debounced.
  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { drawScatter(); drawLoss(); }, 150);
  });
})();
