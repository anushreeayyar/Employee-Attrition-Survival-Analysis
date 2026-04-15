"""
HR Survival Analysis — Synthetic Dataset Generator
====================================================
Generates a 10,000-row HR time-to-event dataset for survival analysis.
Each record contains:
  - duration  : how long the employee worked (in months)
  - event     : 1 = left the company (observed), 0 = still employed (censored)
  - 40+ HR covariates for Cox PH regression

Usage:
    python src/generate_data.py

Output:
    data/hr_survival_data.csv
"""

import pandas as pd
import numpy as np
import os
import random
from datetime import datetime, timedelta

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
rng = np.random.default_rng(SEED)

N = 15_000

# ── Name pools ────────────────────────────────────────────────────────────────
FIRST_M = ["James","John","Robert","Michael","William","David","Richard","Charles",
           "Joseph","Thomas","Christopher","Daniel","Paul","Mark","Donald","George",
           "Kenneth","Steven","Edward","Brian","Ryan","Jacob","Gary","Nicholas",
           "Eric","Jonathan","Justin","Scott","Brandon","Benjamin","Samuel","Frank"]
FIRST_F = ["Mary","Patricia","Jennifer","Linda","Barbara","Elizabeth","Susan",
           "Jessica","Sarah","Karen","Lisa","Nancy","Betty","Sandra","Ashley",
           "Dorothy","Kimberly","Emily","Donna","Michelle","Carol","Amanda",
           "Melissa","Deborah","Stephanie","Rebecca","Sharon","Laura","Cynthia",
           "Kathleen","Amy","Angela","Shirley","Anna","Brenda","Pamela","Emma"]
LAST_NAMES = ["Smith","Johnson","Williams","Brown","Jones","Garcia","Miller","Davis",
              "Rodriguez","Martinez","Hernandez","Lopez","Gonzalez","Wilson","Anderson",
              "Thomas","Taylor","Moore","Jackson","Martin","Lee","Perez","Thompson",
              "White","Harris","Sanchez","Clark","Ramirez","Lewis","Robinson","Walker",
              "Young","Allen","King","Wright","Scott","Torres","Nguyen","Hill","Flores",
              "Green","Adams","Nelson","Baker","Hall","Rivera","Campbell","Mitchell"]

DEPARTMENTS = ["Engineering","Data Science","Product","Sales","Marketing","HR",
               "Finance","Legal","Operations","Customer Success","IT","R&D",
               "Supply Chain","Compliance","Strategy"]
JOB_LEVELS  = ["IC1","IC2","IC3","IC4","IC5","M1","M2","M3","Director","VP","C-Suite"]
JOB_LEVEL_W = [16, 18, 15, 11, 8, 9, 7, 5, 4, 3, 2]
BUSINESS_UNITS = ["Technology","Finance","Sales & Marketing","Operations",
                  "Human Resources","Legal","Customer Success","R&D"]
PERF_RATINGS = ["Outstanding","Exceeds Expectations","Meets Expectations",
                "Needs Improvement","Below Expectations"]
PERF_W       = [15, 20, 50, 10, 5]
EXIT_REASONS = ["Better Opportunity","Compensation","Work-Life Balance",
                "Manager Relationship","Career Growth","Relocation",
                "Personal Reasons","Retirement","Involuntary","Company Culture"]
STATES = ["CA","NY","TX","FL","IL","WA","MA","CO","GA","NC","AZ","NJ","OH","MI","MN"]
SUPERVISORS = [f"{random.choice(FIRST_M+FIRST_F)} {random.choice(LAST_NAMES)}" for _ in range(150)]


def generate_record(emp_id: int) -> dict:
    # ── Demographics ──────────────────────────────────────────────────────────
    gender     = random.choices(["Male","Female","Non-Binary","Prefer Not to Say"],[48,46,4,2])[0]
    fn         = random.choice(FIRST_M if gender=="Male" else FIRST_F if gender=="Female" else FIRST_M+FIRST_F)
    ln         = random.choice(LAST_NAMES)
    age        = int(np.clip(rng.normal(37, 10), 21, 65))
    marital    = random.choices(["Single","Married","Divorced","Widowed"],[35,50,12,3])[0]

    # ── Org ───────────────────────────────────────────────────────────────────
    dept       = random.choice(DEPARTMENTS)
    bu         = random.choice(BUSINESS_UNITS)
    job_level  = random.choices(JOB_LEVELS, weights=JOB_LEVEL_W)[0]
    is_manager = job_level in {"M1","M2","M3","Director","VP","C-Suite"}

    # ── Compensation ──────────────────────────────────────────────────────────
    base_map   = {"IC1":55000,"IC2":72000,"IC3":90000,"IC4":115000,"IC5":140000,
                  "M1":110000,"M2":130000,"M3":155000,"Director":200000,"VP":250000,"C-Suite":350000}
    base       = base_map[job_level]
    salary     = int(np.clip(rng.normal(base, base*0.12), 38000, 600000))
    stock      = random.randint(500,5000) if job_level in {"IC4","IC5","M1","M2","M3","Director","VP","C-Suite"} else 0
    bonus_pct  = round(random.uniform(8,40) if is_manager else random.uniform(0,20), 1)

    # ── Work patterns ─────────────────────────────────────────────────────────
    overtime     = random.choices(["Yes","No"],[35,65])[0]
    remote_pct   = random.choices([0,25,50,75,100],[15,10,30,20,25])[0]
    monthly_hrs  = int(np.clip(rng.normal(210 if overtime=="Yes" else 175, 20), 100, 280))
    num_prev_cos = random.choices([0,1,2,3,4,5,6],[10,20,25,20,12,8,5])[0]
    training_hrs = int(np.clip(rng.normal(32, 18), 0, 120))
    promotions   = random.choices([0,1,2,3,4],[40,30,18,8,4])[0]
    dist_home    = int(np.clip(rng.exponential(18), 1, 90))

    # ── Talent scores ─────────────────────────────────────────────────────────
    engagement   = round(float(np.clip(rng.normal(68, 18), 0, 100)), 1)
    job_sat      = round(float(np.clip(rng.normal(65, 20), 0, 100)), 1)
    wlb          = round(float(np.clip(rng.normal(60, 22), 0, 100)), 1)
    perf_rating  = random.choices(PERF_RATINGS, weights=PERF_W)[0]
    learning_sc  = round(float(np.clip(rng.normal(72, 15), 0, 100)), 1)
    nine_box     = random.randint(1, 9)

    # ── Survival time (duration in months) ───────────────────────────────────
    # Base hazard: exponential distribution (median ~36 months)
    # Covariates shift the hazard rate
    hazard_mult  = 1.0
    hazard_mult *= 1.8  if overtime == "Yes"              else 1.0
    hazard_mult *= 1.6  if engagement < 40                else (1.3 if engagement < 55 else 1.0)
    hazard_mult *= 1.5  if job_sat < 40                   else (1.2 if job_sat < 55   else 1.0)
    hazard_mult *= 1.4  if wlb < 40                       else 1.0
    hazard_mult *= 1.3  if num_prev_cos >= 4              else 1.0
    hazard_mult *= 1.3  if dist_home > 50                 else 1.0
    hazard_mult *= 1.2  if perf_rating == "Needs Improvement" else 1.0
    hazard_mult *= 1.2  if age < 28                       else 1.0
    hazard_mult *= 0.6  if stock > 2000                   else 1.0
    hazard_mult *= 0.7  if marital == "Married"           else 1.0
    hazard_mult *= 0.8  if promotions >= 2                else 1.0
    hazard_mult *= 0.85 if is_manager                     else 1.0
    hazard_mult *= 0.85 if training_hrs > 60              else 1.0
    hazard_mult *= 0.8  if nine_box >= 7                  else 1.0

    # Draw duration from Weibull (shape=1.5 = increasing hazard over time)
    scale   = 48 / hazard_mult          # base median ≈ 48 months
    duration_raw = scale * rng.weibull(1.5)
    duration = max(1, int(np.clip(duration_raw, 1, 240)))

    # Observation window = 120 months; employees still active are censored
    obs_window = 120
    event      = 1 if duration <= obs_window else 0
    duration   = min(duration, obs_window)

    # ── Dates ─────────────────────────────────────────────────────────────────
    today       = datetime(2025, 6, 30)
    start_date  = today - timedelta(days=duration * 30)
    hire_date   = start_date.strftime("%Y-%m-%d")
    exit_date   = (start_date + timedelta(days=duration * 30)).strftime("%Y-%m-%d") if event else ""
    exit_reason = random.choice(EXIT_REASONS) if event else ""

    supervisor  = random.choice(SUPERVISORS)
    email       = f"{fn.lower()}.{ln.lower()}{emp_id % 100}@company.com"
    state       = random.choice(STATES)

    return {
        # ── Identifiers ───────────────────────────────────────────────────────
        "employee_id":              f"EMP-{100000+emp_id}",
        "full_name":                f"{fn} {ln}",
        "email":                    email,
        "hire_date":                hire_date,
        "exit_date":                exit_date,
        # ── Survival targets ─────────────────────────────────────────────────
        "duration_months":          duration,
        "event":                    event,          # 1=left, 0=censored (still employed)
        "exit_reason":              exit_reason,
        # ── Demographics ─────────────────────────────────────────────────────
        "gender":                   gender,
        "age":                      age,
        "marital_status":           marital,
        "state":                    state,
        "distance_from_home_miles": dist_home,
        # ── Organisation ─────────────────────────────────────────────────────
        "business_unit":            bu,
        "department":               dept,
        "job_level":                job_level,
        "is_manager":               is_manager,
        # ── Compensation ─────────────────────────────────────────────────────
        "salary":                   salary,
        "bonus_percentage":         bonus_pct,
        "stock_options":            stock,
        # ── Work patterns ────────────────────────────────────────────────────
        "overtime":                 overtime,
        "remote_work_percentage":   remote_pct,
        "monthly_hours_worked":     monthly_hrs,
        "num_companies_before":     num_prev_cos,
        "num_promotions":           promotions,
        "training_hours_last_year": training_hrs,
        # ── Talent & performance ─────────────────────────────────────────────
        "performance_review":       perf_rating,
        "engagement_score":         engagement,
        "job_satisfaction_score":   job_sat,
        "work_life_balance_score":  wlb,
        "learning_score":           learning_sc,
        "nine_box_talent_readiness":nine_box,
        # ── People ───────────────────────────────────────────────────────────
        "supervisor_name":          supervisor,
        # salary band for segmentation
        "salary_band":              (
            "Band A (<$60K)"   if salary < 60000  else
            "Band B ($60–90K)" if salary < 90000  else
            "Band C ($90–130K)"if salary < 130000 else
            "Band D ($130–180K)"if salary < 180000 else
            "Band E ($180K+)"
        ),
    }


def main():
    print(f"🔄 Generating {N:,} HR survival records …")
    records  = [generate_record(i) for i in range(1, N+1)]
    df       = pd.DataFrame(records)

    os.makedirs("data", exist_ok=True)
    out = os.path.join("data", "hr_survival_data.csv")
    df.to_csv(out, index=False)

    event_rate   = df["event"].mean() * 100
    median_dur   = df["duration_months"].median()
    print(f"✅ Saved → {out}")
    print(f"   Rows          : {len(df):,}")
    print(f"   Columns       : {len(df.columns)}")
    print(f"   Event rate    : {event_rate:.1f}% left the company")
    print(f"   Median tenure : {median_dur:.0f} months ({median_dur/12:.1f} years)")
    print(f"\nColumns ({len(df.columns)}):")
    for i, c in enumerate(df.columns, 1):
        print(f"  {i:>2}. {c}")


if __name__ == "__main__":
    main()
