# Calibrated Probability Scoring Lab

An interactive machine learning workbench for understanding, evaluating, and improving probability calibration in binary classification models.

## Overview

Machine learning models do not always produce reliable probability estimates, even when their classification performance is good. A model predicting a 70% probability should ideally be correct approximately 70% of the time for predictions receiving that score.

The **Calibrated Probability Scoring Lab** explores this problem by comparing different classification algorithms and applying post-hoc calibration techniques to improve the reliability of predicted probabilities.

The project combines an interactive web-based visualization dashboard with a Python-based machine learning pipeline and an academic report.

## Key Features

- **Interactive Calibration Dashboard:** Explore probability calibration through visual charts and model comparisons.
- **Multiple Classification Models:** Compare Logistic Regression, Random Forest and Gradient Boosting.
- **Probability Calibration:** Apply Platt Scaling (Sigmoid) and Isotonic Regression.
- **Reliability Diagrams:** Visualize predicted probabilities against observed outcome frequencies.
- **Probability Distribution Analysis:** Compare how different models distribute their predicted probabilities.
- **Evaluation Metrics:** Measure model performance using ECE, MCE, Brier Score, Log Loss and ROC-AUC.
- **Threshold Analysis:** Explore how changing the probability decision threshold affects risk-based decisions.
- **Reproducible Experiments:** Adjust random seed and noise level to explore different experimental conditions.
- **Python Script Download:** Access the standalone machine learning implementation.
- **Academic Report:** Access the methodology, evaluation approach and experimental findings.

## Models and Techniques

### Classification Models

| Model | Description |
|---|---|
| Logistic Regression | Linear classification baseline |
| Random Forest | Ensemble learning using multiple decision trees |
| Gradient Boosting | Sequential ensemble learning technique |

### Probability Calibration Methods

| Method | Description |
|---|---|
| Platt Scaling | Uses sigmoid-based probability transformation |
| Isotonic Regression | Uses non-parametric monotonic calibration |
| Uncalibrated | Original model probability estimates |

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| Expected Calibration Error (ECE) | Measures average calibration error across probability bins |
| Maximum Calibration Error (MCE) | Measures the largest calibration gap across bins |
| Brier Score | Measures the mean squared error of predicted probabilities |
| Log Loss | Evaluates the quality of probability predictions |
| ROC-AUC | Measures the model's ability to distinguish between classes |

## Technology Stack

**Frontend**
- React
- TypeScript
- Vite
- Tailwind CSS
- Lucide React
- SVG-based data visualizations

**Machine Learning**
- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Project Structure

```text
calibrated-probability-scoring-lab/
│
├── src/
│   ├── App.tsx
│   ├── calibrationEngine.ts
│   ├── index.css
│   ├── main.tsx
│   └── vite-env.d.ts
│
├── calibrated_probability_model.py
├── academic_report.md
├── index.html
├── package.json
├── vite.config.ts
├── tsconfig.json
├── .env.example
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/calibrated-probability-scoring-lab.git
```

### 2. Navigate into the project

```bash
cd calibrated-probability-scoring-lab
```

### 3. Install frontend dependencies

```bash
npm install
```

### 4. Start the interactive application

```bash
npm run dev
```

Open the local URL displayed in your terminal (the default development port is 3000).

### 5. Build the application

```bash
npm run build
```

## Running the Python Machine Learning Pipeline

Install the required Python libraries:

```bash
pip install numpy pandas scikit-learn matplotlib
```

Run the standalone model:

```bash
python calibrated_probability_model.py
```

The script generates a `calibration_outputs/` directory containing:

```text
calibration_outputs/
│
├── fig1_reliability_diagrams.png
├── fig2_metrics_comparison.png
├── calibration_metrics.csv
└── calibration_report.txt
```

## Experimental Methodology

The Python experiment uses a synthetic binary risk-classification dataset with:

- 6,000 samples
- 20 input features
- 70% negative and 30% positive class distribution
- Stratified training and testing split
- 5-fold cross-validation for probability calibration
- 10 probability bins for calibration evaluation

The dataset is divided into training and held-out testing partitions. Calibration is fitted using cross-validation on training data, while final evaluation is performed on the held-out test set.

## Applications

Reliable probability estimates are important in many real-world applications, including:

- Healthcare risk prediction
- Credit risk assessment
- Fraud detection
- Customer churn prediction
- Insurance risk modelling
- Decision-support systems

## Project Deliverables

This repository includes:

1. Interactive probability calibration web application.
2. Standalone Python machine learning implementation.
3. Academic project report.
4. Model comparison and probability calibration visualizations.
5. Evaluation metrics and generated experiment outputs.

## Learning Outcomes

Through this project, the following concepts can be explored:

- Binary classification and probability estimation.
- Model calibration versus model discrimination.
- Cross-validation and leakage-free evaluation.
- Platt Scaling and Isotonic Regression.
- Reliability diagrams and calibration metrics.
- Probability-based decision-making.

## Conclusion

The Calibrated Probability Scoring Lab demonstrates why reliable probability estimates are essential in machine learning. By comparing multiple classifiers and calibration techniques, the project provides an interactive and reproducible environment for understanding model confidence, evaluating prediction reliability, and supporting better data-driven decisions.

