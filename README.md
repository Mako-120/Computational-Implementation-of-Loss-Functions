# Computational Implementation of Loss Functions — Frequency-Severity Pricing Model

Implementation of Poisson GLM (frequency) and Gamma GLM (severity) for actuarial pricing of motor insurance, with emphasis on proper loss function selection and cross-validation metrics aligned with exponential family distributions.
---

## Overview

This project demonstrates a critical principle in actuarial machine learning: the choice of loss function must match the statistical distribution of the target variable.

We build two separate GLM models:
1. **Frequency model** — Poisson GLM with log link, predicting claim count per policy per year
2. **Severity model** — Gamma GLM with log link, predicting claim amount conditional on a claim occurring

Each model is evaluated using three loss metrics:
- Gamma deviance
- Poisson deviance
- Mean squared error (MSE)

The analysis shows why MSE — standard in ML frameworks — is inappropriate for actuarial data and why deviance must be used instead.

---

## Methods

### Frequency Model — Poisson GLM

Predicts the number of claims per unit exposure.

```
E[ClaimNb | X] = exposure · exp(β₀ + β₁X₁ + ... + βₚXₚ)
ClaimNb ~ Poisson(λ)
Link: log
Weights: exposure (years-at-risk)
```

**Loss metric:** Poisson deviance
```
D = 2 · Σ[y_i · log(y_i / ŷ_i) - (y_i - ŷ_i)]
```

### Severity Model — Gamma GLM

Predicts claim amount conditional on a claim being filed.

```
E[ClaimAmount | claim occurred, X] = exp(β₀ + β₁X₁ + ... + βₚXₚ)
ClaimAmount ~ Gamma(shape, scale)
Link: log
Weights: frequency per policy (multiple claims per policy)
```

**Loss metric:** Gamma deviance
```
D = 2 · Σ[(y_i - ŷ_i) / ŷ_i - log(y_i / ŷ_i)]
```

### Cross-Validation Strategy

5-fold cross-validation with:
- Stratified train/test splits
- Exposure and frequency weights preserved per fold
- Out-of-sample metrics computed for all three loss rules

---

## Data

**Source:** [freMTPL dataset](https://www.kaggle.com/datasets/karansarpal/fremtpl-french-motor-tpl-insurance-claims) (French Motor Third-Party Liability)

| Dataset | Rows | Columns | Target |
|---|---|---|---|
| **Frequency** | 413,960 | 10 predictors | ClaimNb (count) |
| **Severity** | 16,181 | 10 predictors | ClaimAmount (€) |

**Predictors:**
- `CarAge` — vehicle age in years
- `DriverAge` — driver age in years
- `Exposure` — fraction of year insured (0–1)
- `Power` — engine power class (categorical)
- `Brand` — vehicle manufacturer (categorical)
- `Gas` — fuel type (Diesel/Regular)
- `Region` — French administrative region (categorical)
- `Density` — local population density per km²

---

## Results

### Frequency Model — Poisson GLM (5-fold CV)

| Metric | Value | Interpretation |
|---|---|---|
| **Poisson Deviance** | 1.159 | ✓ Native metric — lowest |
| Square Loss | 5.216 | Inflated by zero-heavy distribution |
| Gamma Deviance | 40.345 | Not designed for count data |

**Conclusion:** Poisson deviance is the only appropriate metric. MSE overstates error because the model correctly predicts many zero claims; Gamma deviance is mathematically unsuitable.

### Severity Model — Gamma GLM (5-fold CV)

| Metric | Value | Interpretation |
|---|---|---|
| **Gamma Deviance** | 1.884 | ✓ Native metric — lowest |
| Poisson Deviance | 7,574 | Not designed for continuous data |
| Square Loss | 4.46 × 10⁸ | **Catastrophically inflated** |

**Conclusion:** Gamma deviance is the sole valid metric. MSE is destroyed by a few extreme claim amounts (motor repair/liability claims can exceed €100k); the distribution's right skew makes MSE meaningless.

---
