# 🏠 RentPredictor

**A linear-regression rent predictor, implemented from scratch in JavaScript.**

Drag the sliders — bedrooms, distance to campus, bathrooms, furnished,
utilities — and RentPredictor estimates monthly rent for a whole unit,
showing exactly how many dollars each feature adds or subtracts. No ML
libraries, no framework, no build step: training is gradient descent written
by hand in `model.js`.

## Features

- **From-scratch linear regression** trained by full-batch gradient descent
  (2,000 epochs) with feature/target standardization, all in `model.js`
- **Explainable predictions** — base rent plus each feature's dollar
  contribution, summing exactly to the prediction
- **Plain-English coefficients** — learned weights converted back from
  standardized units ("each extra bedroom adds about $406")
- **Honest held-out evaluation** — every fourth listing is held out of
  training; R², MAE, and an actual-vs-predicted scatter are reported on that
  unseen set
- **Training loss curve** so you can watch gradient descent converge
- **Plain-English "How it works" section** covering the equation, gradient
  descent as partial derivatives, standardization, and evaluation
- Inputs persist in `localStorage`; nothing leaves your browser

## Results on the synthetic dataset

| | |
|---|---|
| Dataset | 160 synthetic listings (see Data honesty) |
| Training set | 120 listings |
| Held-out test set | 40 listings |
| **Held-out R²** | **0.950** |
| **Held-out MAE** | **$113** (RMSE $138) |

Learned coefficients vs the ground-truth formula that generated the data —
regression recovers the hidden formula from noisy examples:

| Effect | Learned | Ground truth |
|---|---|---|
| Base rent | $819 | $850 |
| Per bedroom | +$406 | +$420 |
| Per km from campus | −$103 | −$110 |
| Furnished | +$173 | +$180 |
| Utilities included | +$142 | +$150 |
| Per bathroom | +$282 | +$260 |

Example: 3 bedrooms, 1.2 km from campus, furnished, utilities included,
2 bathrooms → **$2,793/month** predicted.

## How the model works

1. **One equation** — rent ≈ base + c₁·bedrooms + c₂·distance +
   c₃·furnished + c₄·utilities + c₅·bathrooms. Learning means finding the
   six numbers that best fit the training listings.
2. **Standardize** — features and target are rescaled to mean 0, spread 1 so
   every gradient is a similar size and descent converges evenly.
3. **Gradient descent** — start with all weights at zero, compute the mean
   squared error, take its partial derivative with respect to each weight,
   and nudge each weight a small step downhill. Repeat 2,000 times.
4. **Convert back** — standardized weights are transformed into per-unit
   dollar effects for display and prediction.
5. **Evaluate honestly** — R²/MAE are measured only on the 40 held-out
   listings the model never trained on.

## Data honesty

The 160 listings in `data.js` are **synthetic demo data**, generated from a
disclosed formula with a fixed seed so results reproduce exactly:

```
rent = 850 + 420·bedrooms − 110·distanceKm + 180·furnished
     + 150·utilities + 260·bathrooms + noise (sd $120)
```

They are **not** real Kingston (or any) rental listings, and R² = 0.950 on
them does **not** mean the model would predict real rents that well — real
listings are messier (neighbourhood, condition, lease terms, per-room vs
whole-unit pricing). A real version would train on real listings; the model
code would not change, only the data file would.

## Limitations

- **Straight-line model** — no interactions (e.g. furnished mattering more
  near campus) and no neighbourhood effects.
- **Synthetic, tidy data** — real rents have outliers and unobserved drivers.
- **Whole-unit rent only**, five features, one market implied by the formula.

## Run it

No build step, no dependencies. Open `index.html` in a browser, or:

```bash
npx serve .
```

Works from `file://` and GitHub Pages as-is.

## Tests

The model (`model.js`) is pure logic with no DOM code, unit-tested in Node —
dataset determinism, prediction math, gradient-descent convergence,
coefficient recovery vs ground truth, held-out R²/MAE, denormalization,
contribution sums, and input clamping:

```bash
node --test
```

## Tech

Vanilla HTML, CSS, and JavaScript. Deployed with GitHub Pages.

## Roadmap

- [ ] Train on real, sourced listings and compare metrics
- [ ] Interaction/polynomial features (e.g. bedrooms × distance)
- [ ] Prediction intervals instead of a single number
- [ ] Per-room vs whole-unit toggle
