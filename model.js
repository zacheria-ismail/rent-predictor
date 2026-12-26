// Pure linear-regression rent model, implemented from scratch.
// No DOM code and no ML libraries, so it can be unit-tested in Node and
// used directly in the browser (window.RentPredictor).
//
// The model is one equation:
//   rent ≈ base + c₁·bedrooms + c₂·distanceKm + c₃·furnished
//                + c₄·utilities + c₅·bathrooms
// Training = gradient descent: start with all weights at zero, measure the
// error, and repeatedly nudge each weight by its partial derivative of the
// loss (mean squared error) in the direction that reduces the error.
//
// Features (and the target) are standardized internally so gradient descent
// converges quickly and evenly; the learned weights are then converted back
// to plain-English per-unit effects ("each extra bedroom adds about $X").
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.RentPredictor = api;
})(typeof self !== "undefined" ? self : this, function () {
  const FEATURES = ["bedrooms", "distanceKm", "furnished", "utilities", "bathrooms"];

  // Sensible input ranges; anything outside is clamped, not trusted.
  const RANGES = {
    bedrooms: [1, 6],
    distanceKm: [0, 10],
    furnished: [0, 1],
    utilities: [0, 1],
    bathrooms: [1, 4],
  };

  function clampInput(input) {
    const out = {};
    for (const f of FEATURES) {
      const [lo, hi] = RANGES[f];
      let v = Number(input ? input[f] : NaN);
      if (!Number.isFinite(v)) v = lo;
      out[f] = Math.min(hi, Math.max(lo, v));
    }
    out.furnished = out.furnished >= 0.5 ? 1 : 0;
    out.utilities = out.utilities >= 0.5 ? 1 : 0;
    return out;
  }

  function mean(xs) { return xs.reduce((a, b) => a + b, 0) / xs.length; }
  function std(xs, m) {
    return Math.sqrt(mean(xs.map((x) => (x - m) ** 2))) || 1;
  }

  // Deterministic split: every 4th listing (4th, 8th, …) is held out and
  // never trained on, so metrics measure generalization, not memorization.
  function splitDataset(listings) {
    const train = [], test = [];
    listings.forEach((l, i) => ((i + 1) % 4 === 0 ? test : train).push(l));
    return { train, test };
  }

  // Train by full-batch gradient descent on standardized features/target.
  function train(listings, options = {}) {
    const epochs = options.epochs ?? 2000;
    const learningRate = options.learningRate ?? 0.1;
    const X = listings.map((l) => FEATURES.map((f) => l[f]));
    const y = listings.map((l) => l.rent);
    const xMean = FEATURES.map((_, j) => mean(X.map((row) => row[j])));
    const xStd = FEATURES.map((_, j) => std(X.map((row) => row[j]), xMean[j]));
    const yMean = mean(y), yStd = std(y, yMean);
    const Z = X.map((row) => row.map((v, j) => (v - xMean[j]) / xStd[j]));
    const zy = y.map((v) => (v - yMean) / yStd);

    let w = FEATURES.map(() => 0);
    let b = 0;
    const lossHistory = [];
    const n = listings.length;
    for (let epoch = 0; epoch <= epochs; epoch++) {
      // Loss (MSE on standardized target) + gradients = partial derivatives.
      let loss = 0;
      const gradW = FEATURES.map(() => 0);
      let gradB = 0;
      for (let i = 0; i < n; i++) {
        const pred = b + w.reduce((s, wj, j) => s + wj * Z[i][j], 0);
        const err = pred - zy[i];
        loss += err * err;
        for (let j = 0; j < FEATURES.length; j++) gradW[j] += (2 / n) * err * Z[i][j];
        gradB += (2 / n) * err;
      }
      if (epoch % 50 === 0 || epoch === epochs) {
        lossHistory.push({ epoch, loss: loss / n });
      }
      if (epoch === epochs) break;
      w = w.map((wj, j) => wj - learningRate * gradW[j]);
      b -= learningRate * gradB;
    }

    // Convert standardized weights back to per-unit dollar effects:
    //   rent = yMean + yStd·(b + Σ wⱼ·(xⱼ−xMeanⱼ)/xStdⱼ)
    //        = [yMean + yStd·b − Σ (yStd·wⱼ/xStdⱼ)·xMeanⱼ] + Σ (yStd·wⱼ/xStdⱼ)·xⱼ
    const coefficients = {};
    FEATURES.forEach((f, j) => { coefficients[f] = (yStd * w[j]) / xStd[j]; });
    const intercept = yMean + yStd * b
      - FEATURES.reduce((s, f, j) => s + coefficients[f] * xMean[j], 0);

    return {
      intercept, coefficients, weights: w, bias: b,
      xMean, xStd, yMean, yStd, lossHistory, epochs, learningRate,
      trainCount: n,
    };
  }

  function predict(model, input) {
    const x = clampInput(input);
    return model.intercept
      + FEATURES.reduce((s, f) => s + model.coefficients[f] * x[f], 0);
  }

  // Base + one contribution per feature; the parts sum to the prediction.
  function contributions(model, input) {
    const x = clampInput(input);
    const parts = [{ feature: "base", label: "Base rent", amount: model.intercept }];
    for (const f of FEATURES) {
      parts.push({ feature: f, amount: model.coefficients[f] * x[f] });
    }
    return parts;
  }

  // Held-out metrics: R² (variance explained), MAE and RMSE in dollars.
  function evaluate(model, listings) {
    const actual = listings.map((l) => l.rent);
    const predicted = listings.map((l) => predict(model, l));
    const yMean = mean(actual);
    const ssRes = actual.reduce((s, a, i) => s + (a - predicted[i]) ** 2, 0);
    const ssTot = actual.reduce((s, a) => s + (a - yMean) ** 2, 0);
    return {
      count: listings.length,
      r2: 1 - ssRes / ssTot,
      mae: mean(actual.map((a, i) => Math.abs(a - predicted[i]))),
      rmse: Math.sqrt(ssRes / listings.length),
      points: listings.map((l, i) => ({ actual: actual[i], predicted: predicted[i] })),
    };
  }

  return { FEATURES, RANGES, clampInput, splitDataset, train, predict, contributions, evaluate };
});
