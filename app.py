"""
HR Survival Analysis — Streamlit Dashboard
===========================================
5-page interactive dashboard:
  1. Overview        — company-wide KPIs & survival curve
  2. Survival Curves — KM by dept, job level, BU, gender, overtime
  3. Cox PH Model    — hazard ratios & top risk drivers
  4. Segment Insights— median tenure by department & breakdown tables
  5. What-If Simulator — predict an individual's survival probability

Usage:
    streamlit run app.py
"""

import os, json, pickle, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from lifelines import KaplanMeierFitter, CoxPHFitter

warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Employee Attrition Survival Analysis",
    page_icon="⏳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main-header {
    font-size: 2.2rem; font-weight: 700;
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.sub-header { color: #6b7280; font-size: 1rem; margin-bottom: 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ── Loaders ───────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv(os.path.join("data","hr_survival_data.csv"))

@st.cache_resource
def load_cox():
    p = os.path.join("models","cox_model.pkl")
    if not os.path.exists(p): return None
    with open(p,"rb") as f: return pickle.load(f)

@st.cache_data
def load_concordance():
    p = os.path.join("models","concordance.json")
    if not os.path.exists(p): return {}
    try:
        with open(p) as f:
            content = f.read().strip()
            if not content: return {}
            return json.loads(content)
    except Exception:
        return {}

@st.cache_data
def load_cox_summary():
    p = os.path.join("models","cox_summary.csv")
    if not os.path.exists(p): return None
    return pd.read_csv(p)

@st.cache_data
def load_median_dept():
    p = os.path.join("models","median_by_dept.csv")
    if not os.path.exists(p): return None
    return pd.read_csv(p)

def km_survival_curve(df_sub, label="Group"):
    kmf = KaplanMeierFitter()
    kmf.fit(df_sub["duration_months"], event_observed=df_sub["event"], label=label)
    tl = kmf.timeline
    sf = kmf.survival_function_[label].values
    ci_lower = kmf.confidence_interval_[f"{label}_lower_0.95"].values
    ci_upper = kmf.confidence_interval_[f"{label}_upper_0.95"].values
    return tl, sf, ci_lower, ci_upper, kmf.median_survival_time_

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⏳ Employee Attrition Survival Analysis")
    st.markdown("---")
    page = st.radio("Navigate", [
        "🏠 Overview",
        "📈 Survival Curves",
        "🔬 Cox PH Model",
        "📊 Segment Insights",
        "🎛️ What-If Simulator",
    ], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("### Filters")

    df_raw = load_data()
    dept_f  = st.multiselect("Department",    sorted(df_raw["department"].unique()),    default=[])
    bu_f    = st.multiselect("Business Unit", sorted(df_raw["business_unit"].unique()), default=[])
    level_f = st.multiselect("Job Level",     sorted(df_raw["job_level"].unique()),     default=[])
    st.markdown("---")
    st.markdown("<small>Built with lifelines + Streamlit</small>", unsafe_allow_html=True)

df      = load_data()
cph     = load_cox()
concord = load_concordance()
cox_sum = load_cox_summary()
med_dep = load_median_dept()

# Apply filters
df_f = df.copy()
if dept_f:  df_f = df_f[df_f["department"].isin(dept_f)]
if bu_f:    df_f = df_f[df_f["business_unit"].isin(bu_f)]
if level_f: df_f = df_f[df_f["job_level"].isin(level_f)]


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1: OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if page == "🏠 Overview":
    st.markdown('<div class="main-header">Employee Attrition Survival Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Predicting <em>when</em> employees leave — not just <em>if</em></div>', unsafe_allow_html=True)

    total        = len(df_f)
    left         = df_f["event"].sum()
    still_active = total - left
    median_surv  = df_f["duration_months"].median()
    avg_engage   = df_f["engagement_score"].mean()
    c_idx        = concord.get("c_index", "—")

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Total Employees",     f"{total:,}")
    c2.metric("Left Company",        f"{left:,}",         delta=f"{left/total*100:.1f}% event rate")
    c3.metric("Still Active",        f"{still_active:,}")
    c4.metric("Median Tenure",       f"{median_surv:.0f} mo")
    c5.metric("Cox C-Index",         str(c_idx))

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        # KM overall curve
        tl, sf, lo, hi, med = km_survival_curve(df_f, "All Employees")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.concatenate([tl,tl[::-1]]), y=np.concatenate([hi,lo[::-1]]),
                                  fill='toself', fillcolor='rgba(102,126,234,0.15)',
                                  line=dict(color='rgba(255,255,255,0)'), name='95% CI'))
        fig.add_trace(go.Scatter(x=tl, y=sf, name="Survival probability",
                                  line=dict(color="#667eea", width=2.5)))
        fig.add_hline(y=0.5, line_dash="dash", line_color="gray",
                      annotation_text=f"Median: {med:.0f} mo")
        fig.update_layout(title="Overall Employee Survival Curve",
                           xaxis_title="Months at Company",
                           yaxis_title="P(Still Employed)",
                           yaxis_tickformat=".0%", height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Duration distribution
        fig2 = px.histogram(df_f, x="duration_months", nbins=40, color="event",
                             color_discrete_map={1:"#ef4444",0:"#10b981"},
                             labels={"event":"Left (1) / Active (0)","duration_months":"Tenure (months)"},
                             title="Tenure Distribution: Leavers vs Active Employees",
                             barmode="overlay", opacity=0.7)
        fig2.update_layout(height=380)
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        # Exit reasons
        exits = df_f[df_f["event"]==1]["exit_reason"].value_counts().reset_index()
        exits.columns = ["Reason","Count"]
        fig3 = px.bar(exits, x="Count", y="Reason", orientation="h",
                       title="Exit Reasons Distribution",
                       color="Count", color_continuous_scale="Reds")
        fig3.update_layout(coloraxis_showscale=False, height=340)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        # Overtime breakdown
        ot = df_f.groupby("overtime").agg(
            event_rate=("event","mean"),
            median_tenure=("duration_months","median"),
            n=("event","count"),
        ).reset_index()
        ot["event_rate"] = (ot["event_rate"]*100).round(1)
        fig4 = px.bar(ot, x="overtime", y="event_rate",
                       color="overtime", title="Attrition Rate by Overtime",
                       color_discrete_map={"Yes":"#ef4444","No":"#10b981"},
                       labels={"event_rate":"Attrition Rate (%)"})
        fig4.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig4, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2: SURVIVAL CURVES
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈 Survival Curves":
    st.markdown("## 📈 Kaplan-Meier Survival Curves")
    st.markdown("Compare survival probabilities across different employee segments.")

    group_col = st.selectbox("Compare by:", [
        "department","job_level","business_unit",
        "overtime","gender","marital_status","performance_review",
    ])

    groups = sorted(df_f[group_col].dropna().unique())
    COLORS = ["#667eea","#ef4444","#10b981","#f59e0b","#8b5cf6",
              "#06b6d4","#f97316","#ec4899","#84cc16","#14b8a6",
              "#6366f1","#a855f7","#0ea5e9","#22c55e","#eab308"]

    fig = go.Figure()
    medians = {}
    for i, grp in enumerate(groups):
        sub = df_f[df_f[group_col]==grp]
        if len(sub) < 10: continue
        tl, sf, lo, hi, med = km_survival_curve(sub, str(grp))
        fig.add_trace(go.Scatter(x=tl, y=sf, name=str(grp),
                                  line=dict(color=COLORS[i%len(COLORS)], width=2)))
        medians[str(grp)] = round(float(med), 1)

    fig.add_hline(y=0.5, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(
        title=f"Survival Curves by {group_col.replace('_',' ').title()}",
        xaxis_title="Months at Company",
        yaxis_title="P(Still Employed)",
        yaxis_tickformat=".0%",
        height=480, legend=dict(orientation="v"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Median survival table
    st.markdown("#### Median Survival Time by Group")
    med_df = pd.DataFrame(list(medians.items()), columns=["Group","Median Survival (months)"])
    med_df["Median Survival (years)"] = (med_df["Median Survival (months)"]/12).round(1)
    med_df = med_df.sort_values("Median Survival (months)", ascending=False)

    fig2 = px.bar(med_df, x="Group", y="Median Survival (months)",
                   color="Median Survival (months)", color_continuous_scale="RdYlGn",
                   title=f"Median Tenure by {group_col.replace('_',' ').title()}")
    fig2.update_layout(coloraxis_showscale=False, height=350)
    st.plotly_chart(fig2, use_container_width=True)
    st.dataframe(med_df, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3: COX PH MODEL
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔬 Cox PH Model":
    st.markdown("## 🔬 Cox Proportional Hazards Model")
    st.markdown(
        "The Cox model estimates the **hazard ratio (HR)** for each feature. "
        "HR > 1 means the feature increases the risk of leaving. "
        "HR < 1 means it's protective (reduces leaving risk)."
    )

    if cox_sum is not None:
        c_idx = concord.get("c_index","—")
        st.metric("C-Index (concordance)", f"{c_idx}", help="0.5 = random, 1.0 = perfect. >0.7 is strong.")

        # Clean column names
        disp = cox_sum.copy()
        if "covariate" in disp.columns:
            disp = disp.rename(columns={"covariate":"Feature"})
        elif disp.columns[0] != "Feature":
            disp = disp.rename(columns={disp.columns[0]:"Feature"})

        keep_cols = [c for c in ["Feature","coef","exp(coef)","se(coef)","p","exp(coef) lower 95%","exp(coef) upper 95%"] if c in disp.columns]
        disp = disp[keep_cols].copy()

        # Rename
        rename_map = {"coef":"Coefficient","exp(coef)":"Hazard Ratio",
                      "se(coef)":"Std Error","p":"P-Value",
                      "exp(coef) lower 95%":"HR Lower 95%","exp(coef) upper 95%":"HR Upper 95%"}
        disp = disp.rename(columns={k:v for k,v in rename_map.items() if k in disp.columns})

        if "P-Value" in disp.columns:
            disp["Significant"] = disp["P-Value"].apply(lambda x: "✅" if x < 0.05 else "❌")
            disp = disp.sort_values("Hazard Ratio", ascending=False)

        # Forest plot
        if "Hazard Ratio" in disp.columns and "HR Lower 95%" in disp.columns:
            fig = go.Figure()
            for _, row in disp.iterrows():
                color = "#ef4444" if row["Hazard Ratio"] > 1 else "#10b981"
                fig.add_trace(go.Scatter(
                    x=[row["HR Lower 95%"], row["Hazard Ratio"], row["HR Upper 95%"]],
                    y=[row["Feature"]]*3,
                    mode="lines+markers",
                    marker=dict(size=[4,10,4], color=color),
                    line=dict(color=color, width=1.5),
                    name=row["Feature"], showlegend=False,
                ))
            fig.add_vline(x=1, line_dash="dash", line_color="black",
                          annotation_text="HR = 1 (no effect)")
            fig.update_layout(
                title="Hazard Ratios with 95% Confidence Intervals",
                xaxis_title="Hazard Ratio (HR > 1 = higher leaving risk)",
                height=max(400, len(disp)*35),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Full Cox Model Summary")
        st.dataframe(disp.style.format({c:"{:.4f}" for c in disp.select_dtypes("float").columns}),
                     use_container_width=True)

        # Show plots
        col1, col2 = st.columns(2)
        with col1:
            p = os.path.join("models","plots","cox_hazard_ratios.png")
            if os.path.exists(p):
                st.markdown("#### Hazard Ratio Plot (matplotlib)")
                st.image(p, use_column_width=True)
    else:
        st.info("⚠️ Run `python src/train_model.py` first to fit the Cox model.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4: SEGMENT INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📊 Segment Insights":
    st.markdown("## 📊 Segment Insights")

    tab1, tab2, tab3 = st.tabs(["By Department","By Job Level","By Overtime & WLB"])

    with tab1:
        if med_dep is not None:
            fig = px.bar(med_dep.sort_values("median_survival_months"),
                          x="median_survival_months", y="department", orientation="h",
                          color="median_survival_months", color_continuous_scale="RdYlGn",
                          title="Median Employee Tenure by Department (months)")
            fig.update_layout(coloraxis_showscale=False, height=480)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(med_dep.sort_values("median_survival_months"), use_container_width=True)

    with tab2:
        level_order = ["IC1","IC2","IC3","IC4","IC5","M1","M2","M3","Director","VP","C-Suite"]
        rows = []
        for lvl in level_order:
            sub = df_f[df_f["job_level"]==lvl]
            if len(sub) < 5: continue
            kmf = KaplanMeierFitter()
            kmf.fit(sub["duration_months"], sub["event"])
            rows.append({"Job Level":lvl, "Median (months)":round(float(kmf.median_survival_time_),1),
                          "N":len(sub), "Event Rate %":round(sub["event"].mean()*100,1)})
        lvl_df = pd.DataFrame(rows)
        fig2 = px.bar(lvl_df, x="Job Level", y="Median (months)",
                       color="Median (months)", color_continuous_scale="RdYlGn",
                       title="Median Tenure by Job Level")
        fig2.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)
        st.dataframe(lvl_df, use_container_width=True)

    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            fig3 = px.box(df_f, x="overtime", y="duration_months",
                           color="overtime",
                           color_discrete_map={"Yes":"#ef4444","No":"#10b981"},
                           title="Tenure Distribution by Overtime",
                           labels={"duration_months":"Tenure (months)"})
            fig3.update_layout(showlegend=False)
            st.plotly_chart(fig3, use_container_width=True)
        with col2:
            fig4 = px.scatter(df_f.sample(min(2000,len(df_f)),random_state=42),
                               x="work_life_balance_score", y="duration_months",
                               color="event", opacity=0.5,
                               color_discrete_map={1:"#ef4444",0:"#10b981"},
                               title="WLB Score vs Tenure",
                               labels={"duration_months":"Tenure (months)",
                                       "work_life_balance_score":"WLB Score",
                                       "event":"Left"})
            st.plotly_chart(fig4, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5: WHAT-IF SIMULATOR
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🎛️ What-If Simulator":
    st.markdown("## 🎛️ Individual Survival Probability Simulator")
    st.markdown(
        "Enter an employee's attributes and see their predicted **survival curve** — "
        "the probability they'll still be at the company at each future month."
    )

    if cph is None:
        st.info("⚠️ Run `python src/train_model.py` first to load the Cox model.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Demographics & Role")
            age      = st.slider("Age", 21, 65, 32)
            is_mgr   = st.selectbox("Manager?", ["No","Yes"]) == "Yes"
            overtime = st.selectbox("Overtime", ["No","Yes"])
            married  = st.selectbox("Marital Status", ["Single","Married","Divorced","Widowed"]) == "Married"
            gender_f = st.selectbox("Gender", ["Male","Female","Non-Binary"]) == "Female"
            dist     = st.slider("Distance from Home (miles)", 1, 90, 15)

            st.markdown("#### Compensation")
            salary   = st.number_input("Salary ($)", 38000, 600000, 90000, step=5000)
            stock    = st.slider("Stock Options", 0, 5000, 500)
            bonus    = st.slider("Bonus %", 0.0, 40.0, 10.0)
            remote   = st.select_slider("Remote Work %", [0,25,50,75,100], value=50)

        with col2:
            st.markdown("#### Sentiment Scores")
            engage   = st.slider("Engagement Score", 0, 100, 68)
            job_sat  = st.slider("Job Satisfaction", 0, 100, 65)
            wlb      = st.slider("Work-Life Balance", 0, 100, 60)
            learning = st.slider("Learning Score", 0, 100, 72)
            nine_box = st.slider("9-Box Readiness (1–9)", 1, 9, 5)

            st.markdown("#### Work Patterns")
            monthly_h = st.slider("Monthly Hours", 100, 280, 175)
            training  = st.slider("Training Hours (last year)", 0, 120, 32)
            promotions= st.slider("Number of Promotions", 0, 4, 1)
            prev_cos  = st.slider("Companies Before", 0, 6, 2)

        row = pd.DataFrame([{
            "age":                      age,
            "salary":                   salary,
            "stock_options":            stock,
            "distance_from_home_miles": dist,
            "engagement_score":         engage,
            "job_satisfaction_score":   job_sat,
            "work_life_balance_score":  wlb,
            "learning_score":           learning,
            "nine_box_talent_readiness":nine_box,
            "monthly_hours_worked":     monthly_h,
            "training_hours_last_year": training,
            "num_promotions":           promotions,
            "num_companies_before":     prev_cos,
            "bonus_percentage":         bonus,
            "remote_work_percentage":   remote,
            "overtime_yn":              int(overtime=="Yes"),
            "is_married":               int(married),
            "is_manager_int":           int(is_mgr),
            "gender_female":            int(gender_f),
        }])

        try:
            sf_pred  = cph.predict_survival_function(row)
            timeline = sf_pred.index
            surv_vals= sf_pred.iloc[:,0].values

            # Key milestones
            def surv_at(t):
                idx = np.searchsorted(timeline, t)
                return surv_vals[min(idx, len(surv_vals)-1)]

            p12  = surv_at(12)
            p24  = surv_at(24)
            p36  = surv_at(36)
            p60  = surv_at(60)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("12-month survival", f"{p12:.1%}")
            m2.metric("24-month survival", f"{p24:.1%}")
            m3.metric("36-month survival", f"{p36:.1%}")
            m4.metric("60-month survival", f"{p60:.1%}")

            # Predicted median
            below_50 = np.where(surv_vals <= 0.5)[0]
            pred_med  = timeline[below_50[0]] if len(below_50) > 0 else ">120"

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=timeline, y=surv_vals,
                                      name="This Employee",
                                      line=dict(color="#667eea", width=3)))
            fig.add_hline(y=0.5, line_dash="dash", line_color="gray",
                          annotation_text=f"50% — median: {pred_med} months")
            fig.update_layout(
                title=f"Predicted Survival Curve — Median Tenure: {pred_med} months",
                xaxis_title="Months at Company",
                yaxis_title="P(Still Employed)",
                yaxis_tickformat=".0%",
                height=380,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Retention suggestions
            suggestions = []
            if overtime == "Yes":
                suggestions.append("📌 Reduce overtime — single largest driver of early departure")
            if engage < 55:
                suggestions.append("📌 Run an engagement pulse check — low engagement accelerates leaving")
            if job_sat < 55:
                suggestions.append("📌 Schedule a career development conversation")
            if stock == 0 and is_mgr:
                suggestions.append("📌 Offer equity — strong retention anchor for managers")
            if training < 20:
                suggestions.append("📌 Enrol in L&D programme — low learning score increases exit risk")
            if promotions == 0 and age > 30:
                suggestions.append("📌 Discuss promotion path — stagnation significantly shortens tenure")

            if suggestions:
                st.markdown("#### 💡 Retention Recommendations")
                for s in suggestions:
                    st.markdown(s)
            else:
                st.success("✅ This employee profile suggests strong retention. Keep it up!")

        except Exception as e:
            st.error(f"Prediction error: {e}")
