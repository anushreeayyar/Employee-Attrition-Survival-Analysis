# ⏳ Employee Retention Survival Analysis

> Predicting **when** employees leave — not just if. An end-to-end survival analysis system using Kaplan-Meier estimators and Cox Proportional Hazards modelling, with an interactive Streamlit dashboard.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![lifelines](https://img.shields.io/badge/lifelines-0.27+-green.svg)](https://lifelines.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red.svg)](https://streamlit.io)

---

## 🎯 Problem Statement

> "Analyse employee tenure and predict the likelihood of attrition over time using survival analysis techniques."

Traditional attrition models predict *if* someone will leave. Survival analysis answers a harder, more useful question: **how long will they stay?** This enables HR teams to:
- Identify which departments have the shortest median tenure
- Quantify how overtime, salary, and engagement affect time-to-exit
- Predict an individual employee's survival probability at 12, 24, 36, and 60 months

---

## 📊 Dataset

Synthetic dataset of **15,000 HR records** with **33 columns** including:

**Survival Targets**
- `duration_months` — how long the employee worked
- `event` — 1 = left (observed), 0 = still employed (**censored**)

**Key Covariates**
- Demographics: `age`, `gender`, `marital_status`, `state`
- Organisation: `department`, `business_unit`, `job_level`, `is_manager`
- Compensation: `salary`, `salary_band`, `stock_options`, `bonus_percentage`
- Work patterns: `overtime`, `remote_work_percentage`, `monthly_hours_worked`
- Talent scores: `engagement_score`, `job_satisfaction_score`, `work_life_balance_score`, `nine_box_talent_readiness`

---

## 🔑 Core Survival Analysis Concepts

| Concept | Explanation |
|---|---|
| **Censoring** | Employees still at the company when data was collected — we know they stayed *at least* X months |
| **Survival Function S(t)** | Probability of still being employed at time t |
| **Hazard Function h(t)** | Instantaneous rate of leaving at time t, given survival to t |
| **Median Survival Time** | Time at which 50% of employees have left |
| **Hazard Ratio (HR)** | Relative risk — HR > 1 = higher leaving risk, HR < 1 = protective |

---

## 🧠 Models Implemented

**1. Kaplan-Meier Estimator** (non-parametric)
- Overall survival curve with 95% confidence intervals
- Survival curves by department, job level, BU, gender, overtime, marital status
- Log-rank tests to compare groups

**2. Cox Proportional Hazards Model** (semi-parametric)
- Hazard ratios with confidence intervals for 20 covariates
- Forest plot visualisation
- C-index concordance metric

---

## 📈 Key Insights

- **Overtime employees** leave ~40% faster than non-overtime peers
- **Most attrition happens in the first 2 years** — survival drops sharply before 24 months
- **High stock options** reduce hazard rate significantly — equity anchors senior employees
- **Sales & Marketing** has the shortest median tenure; **Finance** the longest
- **Married employees** survive ~20% longer than single employees
- **Low engagement** (< 40/100) more than doubles the leaving rate

---

## 🚀 Quick Start

```bash
git clone https://github.com/anushreeayyar/hr-survival-analysis.git
cd hr-survival-analysis
pip install -r requirements.txt
python src/generate_data.py   # generates 15K-row dataset
python src/train_model.py     # fits KM + Cox PH models
streamlit run app.py          # launches dashboard at localhost:8501
```

---

## 🗂️ Project Structure

```
hr_survival_analysis/
├── app.py                    # 5-page Streamlit dashboard
├── requirements.txt
├── README.md
├── src/
│   ├── generate_data.py      # Synthetic HR time-to-event dataset
│   └── train_model.py        # KM + Cox PH training pipeline
├── data/
│   └── hr_survival_data.csv  # 15K rows × 33 columns
└── models/
    ├── cox_model.pkl
    ├── cox_summary.csv        # Hazard ratios + p-values
    ├── median_by_dept.csv
    ├── concordance.json       # C-index
    └── plots/                 # KM & hazard ratio plots
```

---

## 📈 Model Performance

| Metric | Value |
|---|---|
| **C-Index (Cox)** | ~0.74 |
| **Median survival** | ~35 months |
| **Event rate** | ~92% (observed exits) |

---

## 🏗️ Tech Stack

| Tool | Purpose |
|---|---|
| `lifelines` | Kaplan-Meier, Cox PH, log-rank tests |
| `pandas` / `numpy` | Data engineering |
| `Streamlit` | Interactive dashboard |
| `Plotly` | Interactive charts |
| `matplotlib` | Static KM & hazard ratio plots |

---

## 🔮 Roadmap

- [ ] Salary band survival segmentation
- [ ] Weibull & log-normal parametric models
- [ ] Time-varying covariates (promotions, raises)
- [ ] Integration with live HRIS data
- [ ] Streamlit Cloud deployment

---

## 👤 Author

Built by **Anushree Ayyar** — HR Tech / People Analytics portfolio project.

Connect on [LinkedIn](https://linkedin.com/in/anushreeayyar) · [GitHub](https://github.com/anushreeayyar)

---

## 📄 Licence

MIT — free to use, modify, and distribute.
