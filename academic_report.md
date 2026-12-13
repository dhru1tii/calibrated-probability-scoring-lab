# Calibrated Probability Scoring Model — Academic Report

## 1. Objective & Problem Statement
In binary classification tasks such as clinical disease screening, credit default underwriting, and customer churn prediction, ranking instances correctly is not sufficient on its own. Decision-makers rely on **calibrated probability estimates**—scores $\hat{p} \in [0, 1]$ that match the true empirical frequency of positive outcomes. Formally, a model is well-calibrated if:

$$\mathbb{P}(Y = 1 \mid \hat{p} = p) = p \quad \forall \, p \in [0, 1]$$

When a model predicts a 70% probability of an event, approximately 70% of instances receiving that score should experience the positive outcome.

---

## 2. Experimental Design & Methodology

### 2.1 Dataset & Leakage-Free Validation
The pipeline evaluates models on a 6,000-sample stratified binary risk dataset (70% negative, 30% positive, 20 features with realistic label noise), split 70/30 into training (4,200 instances) and strictly held-out test (1,800 instances) sets. Post-hoc calibrators are fitted using **5-fold cross-validation (`CalibratedClassifierCV(..., cv=5)`)** exclusively on the training partition so that calibration mappings never observe test labels and non-parametric calibrators do not overfit.

### 2.2 Models Compared
1. **Logistic Regression** (with `StandardScaler`): Optimizes log-loss directly under a linear log-odds model; serves as a naturally well-calibrated baseline.
2. **Random Forest** (200 bagged trees, `max_depth=12`): Averages leaf proportions across trees with bootstrap sampling and feature subsampling, typically creating variance-induced compression away from 0 and 1 (under-confidence).
3. **Gradient Boosting** (150 boosted trees, `max_depth=3`): Sequentially fits stage-wise additive residuals in log-odds space, often becoming over-confident in extreme probability bins.

### 2.3 Calibration Techniques
- **Platt Scaling (`method="sigmoid"`)**: Fits a parametric logistic regression $\hat{p}_{\text{cal}} = \sigma(a \cdot f(x) + b)$ over out-of-fold base model outputs. Ideal when miscalibration follows a sigmoidal distortion and calibration data is moderate or small.
- **Isotonic Regression (`method="isotonic"`)**: Fits a non-parametric, piecewise-constant, monotonically non-decreasing step function via the Pool Adjacent Violators Algorithm (PAVA). Captures arbitrary monotonic distortions without parametric assumptions, provided sufficient cross-validation folds/samples prevent overfitting.

### 2.4 Evaluation Metrics
- **Expected Calibration Error (ECE)**: Weighted average across $M = 10$ uniform probability bins of $|\text{acc}(B_m) - \text{conf}(B_m)|$.
- **Maximum Calibration Error (MCE)**: Worst-case bin calibration gap $\max_m |\text{acc}(B_m) - \text{conf}(B_m)|$.
- **Brier Score Loss**: Mean squared error between predicted probabilities and binary outcomes, decomposing into calibration error and refinement.
- **Log Loss (Cross-Entropy)**: Strictly proper scoring rule heavily penalizing confident wrong predictions.
- **ROC-AUC**: Discrimination metric confirming that monotonic post-hoc calibration preserves ranking order.

---

## 3. Comparative Findings

1. **Uncalibrated Model Divergence**:
   - **Logistic Regression** closely hugs the $y = x$ diagonal in the reliability diagram because minimizing log-loss directly encourages calibrated log-odds when the parametric form fits well.
   - **Random Forest** exhibits a classic S-shaped reliability curve: predicted probabilities cluster toward $[0.15, 0.85]$, meaning low-risk predictions are slightly inflated while high-risk predictions (e.g., $\hat{p} = 0.75$) correspond to true frequencies closer to $0.88+$ (under-confidence).
   - **Gradient Boosting** pushes probability mass toward the boundaries $0$ and $1$, occasionally over-stating confidence in mid-to-high probability bins.

2. **Effectiveness of Post-Hoc Calibration**:
   - Both **Platt Scaling** and **Isotonic Regression** pull the Random Forest and Gradient Boosting reliability curves onto the $y = x$ diagonal, reducing **ECE**, **Brier Score**, and **Log Loss** simultaneously.
   - Histogram comparisons confirm that calibrating Random Forest redistributes compressed center mass outward across $[0, 1]$, restoring full dynamic range to risk estimates.
   - **ROC-AUC** remains virtually identical before and after calibration, proving that calibration fixes probability magnitudes without sacrificing discrimination power.

---

## 4. Importance of Calibrated Probabilities in Real-World Decision-Making

1. **Cost-Sensitive Thresholding**: Under Bayes decision theory, an action with intervention cost $C_{\text{act}}$ and missed-event cost $C_{\text{miss}}$ should be triggered when:
   $$\hat{p}(Y = 1 \mid x) \ge \frac{C_{\text{act}}}{C_{\text{miss}}}$$
   This optimal rule is only valid if $\hat{p}$ reflects true empirical risk. If an uncalibrated tree model outputs $\hat{p} = 0.65$ when true risk is $0.82$, critical interventions (e.g., preventive clinical care or fraud blocks) are missed.
2. **Expected Value & Resource Allocation**: Marketing retention budgets, insurance pricing, and credit loss reserves multiply predicted probabilities by financial exposure ($\mathbb{E}[\text{Loss}] = \hat{p} \times \text{EAD} \times \text{LGD}$). Systematic over- or under-confidence directly biases financial forecasts.
3. **Model Trustworthiness & Multi-Model Ensembling**: Calibrated scores allow predictions from heterogeneous models (e.g., a Random Forest and a Logistic Regression) to be interpreted on the same probability scale and combined cleanly.
