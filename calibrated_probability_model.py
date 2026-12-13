"""
Calibrated Probability Scoring Model
====================================

A complete, reproducible machine learning pipeline for training binary
classifiers, applying post-hoc probability calibration (Platt Scaling and
Isotonic Regression), evaluating calibration quality via Expected Calibration
Error (ECE), Maximum Calibration Error (MCE), Brier Score, Log Loss, and
ROC-AUC, and generating comparative reliability visualizations and an
academic summary report.

Author: Academic Submission
Dependencies: numpy, pandas, scikit-learn (>= 1.2), matplotlib
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration Constants
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42
N_SAMPLES: int = 6000
N_FEATURES: int = 20
TEST_SIZE: float = 0.30
N_BINS: int = 10
CV_FOLDS: int = 5
DECISION_THRESHOLD: float = 0.70
OUTPUT_DIR: Path = Path("calibration_outputs")


@dataclass(frozen=True)
class BinStatistics:
    """Container for reliability diagram bin-level statistics."""

    bin_edges: np.ndarray
    bin_centers: np.ndarray
    mean_predicted_prob: np.ndarray
    fraction_of_positives: np.ndarray
    bin_counts: np.ndarray


@dataclass(frozen=True)
class EvaluationMetrics:
    """Container for calibration and discrimination metrics."""

    model_name: str
    calibration_method: str
    ece: float
    mce: float
    brier_score: float
    log_loss_val: float
    roc_auc: float


def load_risk_dataset(
    n_samples: int = N_SAMPLES,
    n_features: int = N_FEATURES,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic binary risk-scoring dataset mirroring real-world
    applications such as clinical disease screening or customer churn.

    Class prevalence is mildly imbalanced (70% negative, 30% positive) with
    realistic label noise so predicted probabilities span the full [0, 1] range.

    Parameters
    ----------
    n_samples : int
        Total number of instances to generate.
    n_features : int
        Total number of input features.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    X : np.ndarray of shape (n_samples, n_features)
        Feature matrix.
    y : np.ndarray of shape (n_samples,)
        Binary target vector (0 = negative, 1 = positive event).
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=12,
        n_redundant=4,
        n_clusters_per_class=2,
        weights=[0.70, 0.30],
        flip_y=0.04,
        class_sep=1.0,
        random_state=random_state,
    )
    return X, y


def build_base_models(random_state: int = RANDOM_STATE) -> Dict[str, BaseEstimator]:
    """
    Construct the suite of uncalibrated base classifiers for comparison.

    Includes:
      1. Logistic Regression (linear log-odds baseline, typically well-calibrated).
      2. Random Forest (bagged trees, often under-confident near 0 and 1).
      3. Gradient Boosting (boosted trees, often over-confident in extremes).

    Parameters
    ----------
    random_state : int
        Random seed for reproducible estimators.

    Returns
    -------
    dict[str, BaseEstimator]
        Mapping from human-readable model name to unfitted scikit-learn estimator.
    """
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=1.0, random_state=random_state),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.10,
            max_depth=3,
            random_state=random_state,
        ),
    }


def compute_calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = N_BINS,
) -> BinStatistics:
    """
    Partition predicted probabilities into uniform-width bins over [0, 1] and
    compute mean confidence and empirical positive frequency per bin.

    Uses standard half-open intervals (b_m, b_{m+1}] for m > 0 and closed [0, b_1]
    for the first bin so every probability in [0, 1] belongs to one bin.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth binary labels {0, 1}.
    y_prob : np.ndarray
        Predicted probabilities for the positive class in [0, 1].
    n_bins : int
        Number of uniform probability bins.

    Returns
    -------
    BinStatistics
        Bin edges, centers, mean predicted probabilities, empirical positive
        rates, and sample counts per bin.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    mean_pred = np.full(n_bins, np.nan, dtype=np.float64)
    frac_pos = np.full(n_bins, np.nan, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)

    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == 0:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob > low) & (y_prob <= high)

        bin_count = int(np.sum(mask))
        counts[idx] = bin_count
        if bin_count > 0:
            mean_pred[idx] = float(np.mean(y_prob[mask]))
            frac_pos[idx] = float(np.mean(y_true[mask]))

    return BinStatistics(
        bin_edges=bin_edges,
        bin_centers=bin_centers,
        mean_predicted_prob=mean_pred,
        fraction_of_positives=frac_pos,
        bin_counts=counts,
    )


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = N_BINS,
) -> float:
    """
    Compute Expected Calibration Error (ECE):
        ECE = sum_{m=1..M} (|B_m| / N) * |acc(B_m) - conf(B_m)|

    Lower values indicate better alignment between predicted confidence and
    true outcome frequencies (0.0 represents perfect calibration).
    """
    stats = compute_calibration_bins(y_true, y_prob, n_bins=n_bins)
    total_samples = len(y_true)
    non_empty = stats.bin_counts > 0
    weights = stats.bin_counts[non_empty] / total_samples
    gaps = np.abs(
        stats.fraction_of_positives[non_empty]
        - stats.mean_predicted_prob[non_empty]
    )
    return float(np.sum(weights * gaps))


def maximum_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = N_BINS,
) -> float:
    """
    Compute Maximum Calibration Error (MCE):
        MCE = max_{m=1..M} |acc(B_m) - conf(B_m)|

    Measures the worst-case calibration gap across all non-empty bins.
    """
    stats = compute_calibration_bins(y_true, y_prob, n_bins=n_bins)
    non_empty = stats.bin_counts > 0
    if not np.any(non_empty):
        return 0.0
    gaps = np.abs(
        stats.fraction_of_positives[non_empty]
        - stats.mean_predicted_prob[non_empty]
    )
    return float(np.max(gaps))


def evaluate_probabilities(
    model_name: str,
    calibration_method: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = N_BINS,
) -> EvaluationMetrics:
    """Compute full suite of calibration and discrimination metrics."""
    y_prob_clipped = np.clip(y_prob, 1e-15, 1.0 - 1e-15)
    return EvaluationMetrics(
        model_name=model_name,
        calibration_method=calibration_method,
        ece=expected_calibration_error(y_true, y_prob, n_bins=n_bins),
        mce=maximum_calibration_error(y_true, y_prob, n_bins=n_bins),
        brier_score=float(brier_score_loss(y_true, y_prob)),
        log_loss_val=float(log_loss(y_true, y_prob_clipped)),
        roc_auc=float(roc_auc_score(y_true, y_prob)),
    )


def train_and_calibrate_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv_folds: int = CV_FOLDS,
    n_bins: int = N_BINS,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], pd.DataFrame]:
    """
    Train uncalibrated models and apply both Platt Scaling (sigmoid) and
    Isotonic Regression via out-of-fold cross-validation on the training split.

    Using cross-validated calibration on X_train ensures no test-set leakage
    and prevents isotonic regression from overfitting small calibration sets.

    Returns
    -------
    predictions : dict[str, dict[str, np.ndarray]]
        Nested dictionary: predictions[model_name][method_name] = y_prob_test.
    results_df : pd.DataFrame
        Tabulated evaluation metrics for all model/calibration combinations.
    """
    base_models = build_base_models()
    predictions: Dict[str, Dict[str, np.ndarray]] = {}
    metric_rows: List[Dict[str, object]] = []

    calibration_methods = {
        "Uncalibrated": None,
        "Platt Scaling": "sigmoid",
        "Isotonic Regression": "isotonic",
    }

    for model_name, base_estimator in base_models.items():
        predictions[model_name] = {}

        for cal_label, cal_method in calibration_methods.items():
            if cal_method is None:
                estimator = clone(base_estimator)
            else:
                estimator = CalibratedClassifierCV(
                    estimator=clone(base_estimator),
                    method=cal_method,
                    cv=cv_folds,
                )

            estimator.fit(X_train, y_train)
            y_prob = estimator.predict_proba(X_test)[:, 1]
            predictions[model_name][cal_label] = y_prob

            metrics = evaluate_probabilities(
                model_name=model_name,
                calibration_method=cal_label,
                y_true=y_test,
                y_prob=y_prob,
                n_bins=n_bins,
            )
            metric_rows.append(
                {
                    "Model": metrics.model_name,
                    "Calibration": metrics.calibration_method,
                    "ECE": metrics.ece,
                    "MCE": metrics.mce,
                    "Brier Score": metrics.brier_score,
                    "Log Loss": metrics.log_loss_val,
                    "ROC-AUC": metrics.roc_auc,
                }
            )

    results_df = pd.DataFrame(metric_rows)
    return predictions, results_df


def plot_reliability_and_distributions(
    y_test: np.ndarray,
    predictions: Dict[str, Dict[str, np.ndarray]],
    output_path: Path,
    n_bins: int = N_BINS,
) -> None:
    """
    Generate a side-by-side comparison of Reliability Diagrams (top row) and
    Predicted Probability Histograms (bottom row) for Uncalibrated vs.
    Platt Scaling vs. Isotonic Regression across all models.
    """
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    model_names = list(predictions.keys())
    n_models = len(model_names)
    fig, axes = plt.subplots(
        2,
        n_models,
        figsize=(5.5 * n_models, 8.8),
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        constrained_layout=True,
        squeeze=False,
    )

    styles = {
        "Uncalibrated": {"color": "#D95F02", "marker": "s", "linestyle": "--"},
        "Platt Scaling": {"color": "#1B9E77", "marker": "o", "linestyle": "-"},
        "Isotonic Regression": {"color": "#386CB0", "marker": "^", "linestyle": "-."},
    }

    for col_idx, model_name in enumerate(model_names):
        ax_rel = axes[0, col_idx]
        ax_hist = axes[1, col_idx]

        # Perfect calibration reference diagonal
        ax_rel.plot(
            [0, 1],
            [0, 1],
            linestyle=":",
            color="#333333",
            linewidth=1.5,
            label="Perfectly calibrated (y = x)",
        )

        for method_name, y_prob in predictions[model_name].items():
            stats = compute_calibration_bins(y_test, y_prob, n_bins=n_bins)
            ece_val = expected_calibration_error(y_test, y_prob, n_bins=n_bins)
            valid = ~np.isnan(stats.mean_predicted_prob)

            style = styles[method_name]
            ax_rel.plot(
                stats.mean_predicted_prob[valid],
                stats.fraction_of_positives[valid],
                marker=style["marker"],
                linestyle=style["linestyle"],
                color=style["color"],
                linewidth=2.0,
                markersize=6,
                label=f"{method_name} (ECE={ece_val:.4f})",
            )

            ax_hist.hist(
                y_prob,
                bins=n_bins,
                range=(0.0, 1.0),
                histtype="step",
                linewidth=1.8,
                color=style["color"],
                linestyle=style["linestyle"],
                label=method_name,
            )

        ax_rel.set_title(model_name, fontsize=12, fontweight="bold", pad=10)
        ax_rel.set_xlim(0.0, 1.0)
        ax_rel.set_ylim(0.0, 1.0)
        ax_rel.set_xlabel("Mean Predicted Probability")
        if col_idx == 0:
            ax_rel.set_ylabel("Observed Empirical Frequency")
        ax_rel.grid(alpha=0.25, linestyle="--")
        ax_rel.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.9)

        ax_hist.set_xlim(0.0, 1.0)
        ax_hist.set_xlabel("Predicted Probability Bin")
        if col_idx == 0:
            ax_hist.set_ylabel("Sample Count")
        ax_hist.grid(alpha=0.25, linestyle="--")
        ax_hist.legend(loc="upper center", fontsize=8, frameon=True, framealpha=0.9)

    fig.suptitle(
        "Reliability Diagrams & Probability Distributions: Uncalibrated vs. Calibrated",
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_comparison(results_df: pd.DataFrame, output_path: Path) -> None:
    """
    Generate grouped bar charts comparing ECE, Brier Score, and Log Loss
    across models and calibration methods.
    """
    metrics_to_plot = [
        ("ECE", "Expected Calibration Error (Lower is Better)"),
        ("Brier Score", "Brier Score Loss (Lower is Better)"),
        ("Log Loss", "Log Loss / Cross-Entropy (Lower is Better)"),
    ]
    methods = ["Uncalibrated", "Platt Scaling", "Isotonic Regression"]
    colors = ["#D95F02", "#1B9E77", "#386CB0"]

    models = results_df["Model"].unique().tolist()
    x_positions = np.arange(len(models))
    bar_width = 0.25

    fig, axes = plt.subplots(
        1, 3, figsize=(15.5, 4.8), constrained_layout=True
    )

    for ax, (metric_col, subtitle) in zip(axes, metrics_to_plot):
        for idx, (method, color) in enumerate(zip(methods, colors)):
            subset = results_df[results_df["Calibration"] == method]
            ordered = subset.set_index("Model").loc[models, metric_col].values
            bars = ax.bar(
                x_positions + (idx - 1) * bar_width,
                ordered,
                width=bar_width,
                label=method,
                color=color,
                alpha=0.9,
            )
            ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2, rotation=45)

        ax.set_title(subtitle, fontsize=11, fontweight="bold", pad=12)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(models, rotation=12, ha="right")
        ax.set_ylabel(metric_col)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.margins(y=0.18)

    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)
    fig.suptitle(
        "Quantitative Calibration & Scoring Rule Comparison",
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_threshold_decisions(
    y_test: np.ndarray,
    predictions: Dict[str, Dict[str, np.ndarray]],
    threshold: float = DECISION_THRESHOLD,
) -> pd.DataFrame:
    """
    Evaluate real-world decision reliability at an actionable risk threshold
    (e.g., p >= 0.70 for high-risk medical intervention or fraud review).

    Compares the average predicted risk among flagged cases against the actual
    observed positive rate among those flagged cases.
    """
    rows: List[Dict[str, object]] = []
    for model_name, method_map in predictions.items():
        for method_name, y_prob in method_map.items():
            flagged = y_prob >= threshold
            n_flagged = int(np.sum(flagged))
            if n_flagged > 0:
                mean_pred = float(np.mean(y_prob[flagged]))
                empirical_rate = float(np.mean(y_test[flagged]))
                gap = abs(empirical_rate - mean_pred)
            else:
                mean_pred = float("nan")
                empirical_rate = float("nan")
                gap = float("nan")

            rows.append(
                {
                    "Model": model_name,
                    "Calibration": method_name,
                    f"Flagged (p>={threshold:.2f})": n_flagged,
                    "Mean Pred Prob": mean_pred,
                    "Actual Positive Rate": empirical_rate,
                    "Decision Gap": gap,
                }
            )
    return pd.DataFrame(rows)


def generate_academic_report(
    results_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
    threshold: float = DECISION_THRESHOLD,
) -> str:
    """
    Format a concise, structured academic findings report summarizing metric
    improvements, model behavior, and threshold decision implications.
    """
    rf_uncal = results_df.query(
        "Model == 'Random Forest' and Calibration == 'Uncalibrated'"
    ).iloc[0]
    rf_platt = results_df.query(
        "Model == 'Random Forest' and Calibration == 'Platt Scaling'"
    ).iloc[0]
    rf_iso = results_df.query(
        "Model == 'Random Forest' and Calibration == 'Isotonic Regression'"
    ).iloc[0]

    gb_uncal = results_df.query(
        "Model == 'Gradient Boosting' and Calibration == 'Uncalibrated'"
    ).iloc[0]
    gb_platt = results_df.query(
        "Model == 'Gradient Boosting' and Calibration == 'Platt Scaling'"
    ).iloc[0]

    lr_uncal = results_df.query(
        "Model == 'Logistic Regression' and Calibration == 'Uncalibrated'"
    ).iloc[0]

    report = f"""
================================================================================
ACADEMIC REPORT: CALIBRATED PROBABILITY SCORING MODEL
================================================================================

1. EXECUTIVE SUMMARY
--------------------
This experiment compares uncalibrated and post-hoc calibrated probability
estimates across three distinct classifier families: Logistic Regression,
Random Forest, and Gradient Boosting. While ranking metrics (ROC-AUC) remain
essentially unchanged after monotonic calibration, Expected Calibration Error
(ECE), Brier Score, and Log Loss improve substantially for tree-based models.

2. QUANTITATIVE EVALUATION RESULTS (HELD-OUT TEST SET)
------------------------------------------------------
{results_df.to_string(index=False, float_format=lambda v: f"{v:.4f}")}

3. KEY EMPIRICAL FINDINGS
-------------------------
a) Baseline Calibration Behavior:
   - Logistic Regression directly optimizes cross-entropy (log loss) under a
     parametric log-odds assumption, achieving strong initial calibration
     (ECE = {lr_uncal['ECE']:.4f}).
   - Random Forest averages predictions across bagged decision trees, pulling
     probabilities inward away from 0 and 1 and producing a classic sigmoidal
     distortion in the reliability diagram (Uncalibrated ECE = {rf_uncal['ECE']:.4f}).
   - Gradient Boosting iteratively fits residuals in log-odds space and tends
     toward over-confidence in extreme probability bins (Uncalibrated ECE =
     {gb_uncal['ECE']:.4f}).

b) Impact of Platt Scaling vs. Isotonic Regression:
   - Platt Scaling fits a parametric logistic curve on out-of-fold classifier
     scores, reducing Random Forest ECE from {rf_uncal['ECE']:.4f} to
     {rf_platt['ECE']:.4f} and Gradient Boosting ECE from {gb_uncal['ECE']:.4f}
     to {gb_platt['ECE']:.4f}.
   - Isotonic Regression fits a non-parametric monotonic step function,
     achieving a Random Forest ECE of {rf_iso['ECE']:.4f}. It offers greater
     flexibility when miscalibration is non-sigmoidal, provided sufficient
     calibration data is available via cross-validation to prevent overfitting.

c) Preservation of Ranking (ROC-AUC):
   - Because both Platt scaling and isotonic regression are monotonically
     non-decreasing transformations, they preserve instance ordering while
     aligning predicted magnitudes with true empirical frequencies.

4. DECISION-MAKING IMPACT AT THRESHOLD p >= {threshold:.2f}
------------------------------------------------------------
{threshold_df.to_string(index=False, float_format=lambda v: f"{v:.4f}")}

Why Calibration Matters in Production Decisions:
In healthcare triage, fraud detection, and credit underwriting, operational
decisions depend on probability thresholds and expected-value calculations
(Expected Cost = P(Event) * Cost_Miss vs. Cost_Intervention). An uncalibrated
Random Forest that outputs p = 0.70 when the true empirical incidence is 0.85+
understates risk and misallocates interventions. Calibrated probabilities
ensure that a predicted 70% risk genuinely corresponds to an ~70% empirical
occurrence rate, turning opaque classifier scores into trustworthy risk estimates.
================================================================================
""".strip()
    return report


def main() -> None:
    """Execute the end-to-end training, calibration, evaluation, and reporting."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset and create stratified train/test split
    X, y = load_risk_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # 2. Train models and apply Platt Scaling & Isotonic Regression
    predictions, results_df = train_and_calibrate_models(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )

    # 3. Evaluate threshold-based decision reliability
    threshold_df = analyze_threshold_decisions(
        y_test=y_test,
        predictions=predictions,
        threshold=DECISION_THRESHOLD,
    )

    # 4. Generate visual comparisons
    reliability_fig_path = OUTPUT_DIR / "fig1_reliability_diagrams.png"
    metrics_fig_path = OUTPUT_DIR / "fig2_metrics_comparison.png"
    plot_reliability_and_distributions(
        y_test=y_test,
        predictions=predictions,
        output_path=reliability_fig_path,
    )
    plot_metrics_comparison(
        results_df=results_df,
        output_path=metrics_fig_path,
    )

    # 5. Save numerical tables and academic report
    results_df.to_csv(OUTPUT_DIR / "calibration_metrics.csv", index=False)
    report_text = generate_academic_report(
        results_df=results_df,
        threshold_df=threshold_df,
        threshold=DECISION_THRESHOLD,
    )
    report_path = OUTPUT_DIR / "calibration_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"\nSaved artifacts to: {OUTPUT_DIR.resolve()}")
    print(f" - {reliability_fig_path.name}")
    print(f" - {metrics_fig_path.name}")
    print(" - calibration_metrics.csv")
    print(" - calibration_report.txt")


if __name__ == "__main__":
    main()
