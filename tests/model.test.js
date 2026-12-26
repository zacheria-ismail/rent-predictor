const test = require("node:test");
const assert = require("node:assert");
const M = require("../model.js");
const data = require("../data.js");

const { train, test: heldOut } = M.splitDataset(data.listings);
const model = M.train(train);

test("dataset is deterministic and labelled synthetic", () => {
  assert.strictEqual(data.synthetic, true);
  assert.strictEqual(data.listings.length, 160);
  assert.deepStrictEqual(data.generateListings(160, 42), data.listings);
  assert.notDeepStrictEqual(data.generateListings(160, 7), data.listings);
});

test("split holds out every 4th listing (120 train / 40 test)", () => {
  assert.strictEqual(train.length, 120);
  assert.strictEqual(heldOut.length, 40);
  assert.strictEqual(heldOut[0], data.listings[3]);
});

test("prediction is intercept plus per-feature effects", () => {
  const input = { bedrooms: 3, distanceKm: 1.2, furnished: 1, utilities: 1, bathrooms: 2 };
  const manual = model.intercept
    + model.coefficients.bedrooms * 3
    + model.coefficients.distanceKm * 1.2
    + model.coefficients.furnished
    + model.coefficients.utilities
    + model.coefficients.bathrooms * 2;
  assert.ok(Math.abs(M.predict(model, input) - manual) < 1e-9);
  // More bedrooms → higher rent; farther from campus → lower rent.
  assert.ok(M.predict(model, { ...input, bedrooms: 4 }) > M.predict(model, input));
  assert.ok(M.predict(model, { ...input, distanceKm: 5 }) < M.predict(model, input));
});

test("gradient descent reduces loss monotonically-ish and converges", () => {
  const h = model.lossHistory;
  assert.ok(h[0].loss > 0.99 && h[0].loss < 1.01); // zero weights → loss 1
  assert.ok(h[h.length - 1].loss < 0.05);
  for (let i = 1; i < h.length; i++) {
    assert.ok(h[i].loss <= h[i - 1].loss + 1e-9, `loss rose at epoch ${h[i].epoch}`);
  }
});

test("learned coefficients recover the disclosed ground truth", () => {
  const truth = data.groundTruth;
  assert.ok(Math.abs(model.intercept - truth.intercept) < 120);
  assert.ok(Math.abs(model.coefficients.bedrooms - truth.bedrooms) < 60);
  assert.ok(Math.abs(model.coefficients.distanceKm - truth.distanceKm) < 30);
  assert.ok(Math.abs(model.coefficients.furnished - truth.furnished) < 60);
  assert.ok(Math.abs(model.coefficients.utilities - truth.utilities) < 60);
  assert.ok(Math.abs(model.coefficients.bathrooms - truth.bathrooms) < 70);
});

test("held-out R² and MAE are honest and strong on synthetic data", () => {
  const ev = M.evaluate(model, heldOut);
  assert.strictEqual(ev.count, 40);
  assert.ok(ev.r2 > 0.9, `held-out R² was ${ev.r2}`);
  assert.ok(ev.mae > 50 && ev.mae < 180, `held-out MAE was ${ev.mae}`);
  assert.ok(ev.rmse >= ev.mae);
});

test("denormalized coefficients match standardized-weight prediction", () => {
  // Rebuild a prediction from standardized weights by hand; it must equal
  // predict(), which uses the converted-back dollar coefficients.
  const input = { bedrooms: 2, distanceKm: 3.5, furnished: 0, utilities: 1, bathrooms: 1 };
  const z = M.FEATURES.map((f, j) => (input[f] - model.xMean[j]) / model.xStd[j]);
  const viaWeights = model.yMean + model.yStd
    * (model.bias + model.weights.reduce((s, w, j) => s + w * z[j], 0));
  assert.ok(Math.abs(viaWeights - M.predict(model, input)) < 1e-6);
});

test("contribution breakdown sums exactly to the prediction", () => {
  const input = { bedrooms: 4, distanceKm: 0.8, furnished: 1, utilities: 0, bathrooms: 2 };
  const parts = M.contributions(model, input);
  assert.strictEqual(parts.length, 6); // base + 5 features
  const sum = parts.reduce((s, p) => s + p.amount, 0);
  assert.ok(Math.abs(sum - M.predict(model, input)) < 1e-9);
  assert.ok(parts.find((p) => p.feature === "distanceKm").amount < 0);
  assert.strictEqual(parts.find((p) => p.feature === "utilities").amount, 0);
});

test("inputs are clamped and validated", () => {
  const wild = M.clampInput({ bedrooms: 99, distanceKm: -5, furnished: 7, utilities: "x", bathrooms: 0 });
  assert.deepStrictEqual(wild, { bedrooms: 6, distanceKm: 0, furnished: 1, utilities: 0, bathrooms: 1 });
  assert.ok(Number.isFinite(M.predict(model, {})));
  assert.ok(Number.isFinite(M.predict(model, null)));
  // Extreme slider corners never produce NaN or negative rent.
  const cheapest = M.predict(model, { bedrooms: 1, distanceKm: 10, furnished: 0, utilities: 0, bathrooms: 1 });
  const priciest = M.predict(model, { bedrooms: 6, distanceKm: 0, furnished: 1, utilities: 1, bathrooms: 4 });
  assert.ok(cheapest > 0 && priciest > cheapest);
});

test("training is deterministic", () => {
  const again = M.train(train);
  assert.deepStrictEqual(again.coefficients, model.coefficients);
  assert.strictEqual(again.intercept, model.intercept);
});
