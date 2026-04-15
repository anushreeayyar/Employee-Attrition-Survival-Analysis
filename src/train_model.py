"""
HR Survival Analysis — Model Training Pipeline
================================================
Fits three survival models and saves all artefacts:
  1. Kaplan-Meier estimator          (non-parametric)
  2. Log-rank tests                  (group comparisons)
  3. Cox Proportional Hazards model  (semi-parametric, with hazard ratios)

Usage:
    python src/train_model.py

Outputs:
    models/cox_model.pkl            — fitted Cox PH pipeline
    models/km_results.pkl           — KM curves per group
    models/cox_summary.csv          — hazard ratios + p-values
    models/concordance.json         — C-index (model accuracy)
    models/plots/                   — KM & hazard ratio plots
"""

import os, json, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

warnings.filterwarnings("ignore")

DATA_PATH   = os.path.join("data",   "hr_survival_data.csv")
MODELS_DIR  = "models"
PLOTS_DIR   = os.path.join("models", "plots")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,  exist_ok=True)

PALETTE = ["#667eea","#ef4444","#10b981","#f59e0b","#8b5cf6",
           "#06b6d4","#f97316","#ec4899","#84cc16","#14b8a6"]


# ── Helper ────────────────────────────────────────────────────────────────────
def save_fig(name: str):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, name), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved → {PLOTS_DIR}/{name}")


# ── 1. Load & prepare ─────────────────────────────────────────────────────────
def load_data():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} rows | Event rate: {df['event'].mean()*100:.1f}%")

    # Encode categoricals for Cox model
    df["overtime_yn"]     = (df["overtime"] == "Yes").astype(int)
    df["is_married"]      = (df["marital_status"] == "Married").astype(int)
    df["is_manager_int"]  = df["is_manager"].astype(int)
    df["gender_female"]   = (df["gender"] == "Female").astype(int)

    # Tenure bracket for KM grouping
    df["tenure_bracket"]  = pd.cut(
        df["duration_months"],
        bins=[0,12,24,48,72,240],
        labels=["<1yr","1–2yr","2–4yr","4–6yr","6+yr"],
    )
    return df


# ── 2. Kaplan-Meier overall ───────────────────────────────────────────────────
def fit_km_overall(df):
    kmf = KaplanMeierFitter()
    kmf.fit(df["duration_months"], event_observed=df["event"], label="All Employees")

    fig, ax = plt.subplots(figsize=(10, 5))
    kmf.plot_survival_function(ax=ax, color=PALETTE[0], ci_show=True)
    ax.set_title("Overall Employee Survival Function", fontsize=14, fontweight="bold")
    ax.set_xlabel("Months at Company")
    ax.set_ylabel("Probability of Still Being Employed")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.axhline(0.5, ls="--", color="gray", alpha=0.6, label="Median survival")
    ax.legend()
    save_fig("km_overall.png")

    median_surv = kmf.median_survival_time_
    print(f"\nKM Overall — Median survival: {median_surv:.1f} months ({median_surv/12:.1f} yrs)")
    return kmf


# ── 3. KM by groups ───────────────────────────────────────────────────────────
def fit_km_groups(df):
    km_results = {}

    groups_cfg = [
        ("department",     "KM Survival by Department",       "km_by_department.png"),
        ("job_level",      "KM Survival by Job Level",        "km_by_joblevel.png"),
        ("overtime",       "KM Survival: Overtime vs No",     "km_by_overtime.png"),
        ("business_unit",  "KM Survival by Business Unit",    "km_by_bu.png"),
        ("gender",         "KM Survival by Gender",           "km_by_gender.png"),
        ("marital_status", "KM Survival by Marital Status",   "km_by_marital.png"),
    ]

    for col, title, fname in groups_cfg:
        groups = df[col].dropna().unique()
        fig, ax = plt.subplots(figsize=(11, 6))
        medians = {}
        for i, grp in enumerate(sorted(groups)):
            mask = df[col] == grp
            kmf  = KaplanMeierFitter()
            kmf.fit(df.loc[mask,"duration_months"],
                    event_observed=df.loc[mask,"event"],
                    label=str(grp))
            kmf.plot_survival_function(ax=ax, color=PALETTE[i % len(PALETTE)], ci_show=False)
            medians[str(grp)] = round(float(kmf.median_survival_time_), 1)

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Months at Company")
        ax.set_ylabel("Survival Probability")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
        ax.legend(fontsize=8, loc="lower left")
        save_fig(fname)
        km_results[col] = {"medians": medians, "plot": fname}

    return km_results


# ── 4. Log-rank tests ────────────────────────────────────────────────────────
def run_logrank_tests(df):
    tests = {}

    # Overtime
    ot_yes = df[df["overtime"]=="Yes"]
    ot_no  = df[df["overtime"]=="No"]
    res = logrank_test(ot_yes["duration_months"], ot_no["duration_months"],
                       ot_yes["event"], ot_no["event"])
    tests["overtime"] = {"p_value": round(res.p_value, 6), "significant": res.p_value < 0.05}

    # Married vs not
    mar   = df[df["marital_status"]=="Married"]
    unmar = df[df["marital_status"]!="Married"]
    res2  = logrank_test(mar["duration_months"], unmar["duration_months"],
                         mar["event"], unmar["event"])
    tests["marital_married_vs_other"] = {"p_value": round(res2.p_value, 6), "significant": res2.p_value < 0.05}

    # Department (multivariate)
    mv = multivariate_logrank_test(df["duration_months"], df["department"], df["event"])
    tests["department_multivariate"] = {"p_value": round(mv.p_value, 6), "significant": mv.p_value < 0.05}

    print("\nLog-rank test results:")
    for k, v in tests.items():
        sig = "✅ significant" if v["significant"] else "❌ not significant"
        print(f"  {k:<35}: p={v['p_value']:.6f}  {sig}")

    return tests


# ── 5. Cox Proportional Hazards ───────────────────────────────────────────────
def fit_cox(df):
    COX_FEATURES = [
        "duration_months","event",
        "age","salary","stock_options","distance_from_home_miles",
        "engagement_score","job_satisfaction_score","work_life_balance_score",
        "learning_score","nine_box_talent_readiness","monthly_hours_worked",
        "training_hours_last_year","num_promotions","num_companies_before",
        "bonus_percentage","remote_work_percentage",
        "overtime_yn","is_married","is_manager_int","gender_female",
    ]
    cox_df = df[COX_FEATURES].dropna()

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(cox_df, duration_col="duration_months", event_col="event")

    print("\nCox PH Model Summary (top drivers):")
    print(cph.summary[["coef","exp(coef)","p","-log2(p)"]].round(4).to_string())

    c_index = cph.concordance_index_
    print(f"\nC-index (concordance): {c_index:.4f}")

    # Save summary
    summary = cph.summary.reset_index()
    summary.columns = [str(c) for c in summary.columns]
    summary.to_csv(os.path.join(MODELS_DIR, "cox_summary.csv"), index=False)

    # Hazard ratio plot
    fig, ax = plt.subplots(figsize=(10, 7))
    cph.plot(ax=ax)
    ax.set_title("Cox PH — Hazard Ratios (HR > 1 = higher risk of leaving)", fontsize=13, fontweight="bold")
    ax.axvline(0, color="black", lw=1)
    save_fig("cox_hazard_ratios.png")

    return cph, c_index


# ── 6. Median survival by department ─────────────────────────────────────────
def median_by_department(df):
    rows = []
    for dept in sorted(df["department"].unique()):
        sub = df[df["department"]==dept]
        kmf = KaplanMeierFitter()
        kmf.fit(sub["duration_months"], sub["event"])
        rows.append({
            "department": dept,
            "median_survival_months": round(float(kmf.median_survival_time_), 1),
            "n_employees": len(sub),
            "event_rate_pct": round(sub["event"].mean()*100, 1),
        })
    med_df = pd.DataFrame(rows).sort_values("median_survival_months")
    med_df.to_csv(os.path.join(MODELS_DIR, "median_by_dept.csv"), index=False)

    # Bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [PALETTE[2] if v >= med_df["median_survival_months"].median() else PALETTE[1]
              for v in med_df["median_survival_months"]]
    ax.barh(med_df["department"], med_df["median_survival_months"], color=colors)
    ax.set_xlabel("Median Survival (months)")
    ax.set_title("Median Employee Tenure by Department", fontsize=13, fontweight="bold")
    ax.axvline(med_df["median_survival_months"].median(), ls="--", color="gray", label="Company median")
    ax.legend()
    save_fig("median_by_dept.png")
    return med_df


def main():
    print("=" * 60)
    print("  HR Survival Analysis — Model Training")
    print("=" * 60)

    df          = load_data()
    kmf_overall = fit_km_overall(df)
    km_results  = fit_km_groups(df)
    logrank     = run_logrank_tests(df)
    cph, c_idx  = fit_cox(df)
    med_dept    = median_by_department(df)

    # Save artefacts
    with open(os.path.join(MODELS_DIR, "cox_model.pkl"), "wb") as f:
        pickle.dump(cph, f)

    with open(os.path.join(MODELS_DIR, "km_overall.pkl"), "wb") as f:
        pickle.dump(kmf_overall, f)

    with open(os.path.join(MODELS_DIR, "km_results.pkl"), "wb") as f:
        pickle.dump(km_results, f)

    with open(os.path.join(MODELS_DIR, "concordance.json"), "w") as f:
        json.dump({"c_index": round(c_idx, 4), "logrank_tests": logrank}, f, indent=2)

    print(f"\n✅ All artefacts saved to ./models/")
    print(f"🎯 Cox C-index: {c_idx:.4f}  (0.5=random, 1.0=perfect)")


if __name__ == "__main__":
    main()
