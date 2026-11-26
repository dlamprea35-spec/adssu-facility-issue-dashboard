"""ASSU Classroom Facility Issue Pattern Mining & Maintenance Prioritization Dashboard.

Run:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src import mining as mn

st.set_page_config(page_title="ASSU Facility Issue Dashboard", page_icon="🏫", layout="wide")

DATA_PATH = Path(__file__).parent / "data" / "assu_classroom_facility_issues.csv"


@st.cache_data
def get_data(path_or_buffer) -> pd.DataFrame:
    return mn.load_data(path_or_buffer)


@st.cache_resource
def get_text_models(df: pd.DataFrame):
    return mn.train_text_classifiers(df)


# ------------------------------------------------------------ sidebar ----
st.sidebar.title("🏫 Facility Issue DSS")
upload = st.sidebar.file_uploader("Load your own CSV (same columns)", type="csv")
df_all = get_data(upload if upload else DATA_PATH)
if not upload:
    st.sidebar.info("Using the bundled **synthetic sample dataset**. Replace it with real, "
                    "authorized ASSU records before drawing conclusions.")

st.sidebar.header("Filters")
dmin, dmax = df_all["report_date"].min().date(), df_all["report_date"].max().date()
date_range = st.sidebar.date_input("Report date range", (dmin, dmax), min_value=dmin, max_value=dmax)
buildings = st.sidebar.multiselect("Building", sorted(df_all["building"].unique()))
categories = st.sidebar.multiselect("Facility category", sorted(df_all["facility_category"].unique()))
severities = st.sidebar.multiselect("Severity", mn.SEVERITY_ORDER)
statuses = st.sidebar.multiselect("Status", sorted(df_all["status"].unique()))

df = df_all.copy()
if isinstance(date_range, tuple) and len(date_range) == 2:
    df = df[(df["report_date"].dt.date >= date_range[0]) & (df["report_date"].dt.date <= date_range[1])]
if buildings:
    df = df[df["building"].isin(buildings)]
if categories:
    df = df[df["facility_category"].isin(categories)]
if severities:
    df = df[df["severity"].isin(severities)]
if statuses:
    df = df[df["status"].isin(statuses)]

st.title("Classroom Facility Issue Pattern Mining and Maintenance Prioritization")
st.caption("Agusan del Sur State University · Text Classification + Association Rule Mining · "
           "Interactive Decision Support Dashboard")

if df.empty:
    st.warning("No records match the current filters.")
    st.stop()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Reports", f"{len(df):,}")
k2.metric("Unresolved", f"{df['status'].isin(mn.OPEN_STATUSES).sum():,}")
k3.metric("High/Critical", f"{df['severity'].isin(['High', 'Critical']).sum():,}")
k4.metric("Avg. resolution (days)", f"{df['resolution_days'].mean():.1f}")
k5.metric("Est. repair cost (PHP)", f"{df['estimated_cost_php'].sum():,.0f}")

tabs = st.tabs(["1 · Data Exploration", "2 · Data Mining", "3 · Visualization",
                "4 · Insights", "5 · Decision Support", "6 · Reports"])

# ------------------------------------------------ 1. data exploration ----
with tabs[0]:
    st.subheader("Dataset overview")
    c1, c2 = st.columns(2)
    c1.write(f"**Rows:** {len(df):,}  |  **Columns:** {df.shape[1]}  |  "
             f"**Period:** {df['report_date'].min().date()} to {df['report_date'].max().date()}")
    c1.dataframe(df.head(20), use_container_width=True, height=300)
    c2.write("**Missing-value analysis**")
    miss = mn.missing_report(df)
    c2.dataframe(miss, use_container_width=True) if len(miss) else c2.success("No missing values.")
    c2.caption("Blank resolution fields are expected for unresolved reports.")

    st.write("**Summary statistics (numeric)**")
    st.dataframe(df.describe().T.round(2), use_container_width=True)

    c3, c4 = st.columns(2)
    monthly = df.groupby("month").size().reset_index(name="reports")
    c3.plotly_chart(px.line(monthly, x="month", y="reports", markers=True, title="Reports per month"),
                    use_container_width=True)
    c4.plotly_chart(px.histogram(df, x="priority_score", nbins=20, title="Distribution of priority score"),
                    use_container_width=True)

# ---------------------------------------------------- 2. data mining ----
with tabs[1]:
    sub = st.radio("Technique", ["Text classification", "Association rule mining"], horizontal=True)

    if sub == "Text classification":
        st.subheader("Issue text classification: description → facility category")
        res = get_text_models(df_all)  # trained on the full dataset, not the filtered view
        st.write(f"Stratified split: {res['train_size']} training / {res['test_size']} test records. "
                 f"Best model by macro-F1: **{res['best_name']}**.")
        st.dataframe(res["comparison"].style.format({"accuracy": "{:.3f}", "macro_f1": "{:.3f}",
                                                     "weighted_f1": "{:.3f}"}), use_container_width=True)
        st.info("⚠️ Scores near 100% are expected with the synthetic sample, because its descriptions follow "
                "fixed templates. Real reports are noisier, so expect lower scores and report them honestly.")
        c1, c2 = st.columns(2)
        c1.write("**Confusion matrix (best model, test set)**")
        c1.plotly_chart(px.imshow(res["confusion"], text_auto=True, aspect="auto",
                                  color_continuous_scale="Blues"), use_container_width=True)
        c2.write("**Per-class precision / recall / F1**")
        c2.dataframe(res["report"].round(3), use_container_width=True, height=420)
        st.write("**Most influential words per category (Logistic Regression)**")
        st.dataframe(mn.top_terms(res["live_model"]), use_container_width=True)

        st.markdown("#### Try it: classify a new report")
        text = st.text_input("Issue description", "Naay tulo ang kisame sa Room 204 kung ulan")
        if text.strip():
            pred = mn.predict_category(res["live_model"], text)
            st.dataframe(pred.style.format({"probability": "{:.1%}"}), use_container_width=True)
    else:
        st.subheader("Association rule mining (Apriori)")
        cols = st.multiselect(
            "Attributes to include",
            ["facility_category", "room_type", "weather_condition", "severity", "affects_classes",
             "status", "reported_by_role", "assigned_unit", "building"],
            default=["facility_category", "room_type", "weather_condition", "severity", "affects_classes"])
        c1, c2, c3 = st.columns(3)
        sup = c1.slider("Min support", 0.005, 0.20, 0.02, 0.005)
        conf = c2.slider("Min confidence", 0.10, 0.95, 0.40, 0.05)
        lift = c3.slider("Min lift", 1.0, 5.0, 1.2, 0.1)
        if len(cols) >= 2:
            rules = mn.mine_rules(df, cols, sup, conf, lift)
            st.write(f"**{len(rules)} rules found** (on the currently filtered data)")
            st.dataframe(rules.head(100).style.format({"support": "{:.3f}", "confidence": "{:.2f}",
                                                       "lift": "{:.2f}"}), use_container_width=True)
            st.caption("Read as: IF antecedent THEN consequent. Lift > 1 means the pair occurs together more "
                       "often than expected by chance. Rules show association, not causation.")
            if len(rules):
                st.plotly_chart(px.scatter(rules, x="support", y="confidence", size="lift", color="lift",
                                           hover_data=["if", "then"], title="Rules: support vs confidence"),
                                use_container_width=True)
        else:
            st.warning("Select at least two attributes.")

# ------------------------------------------------- 3. visualization ----
with tabs[2]:
    st.subheader("Interactive visualization")
    c1, c2 = st.columns(2)
    cat_count = df["facility_category"].value_counts().reset_index()
    cat_count.columns = ["facility_category", "reports"]
    c1.plotly_chart(px.bar(cat_count, x="reports", y="facility_category", orientation="h",
                           title="Reports by facility category").update_yaxes(autorange="reversed"),
                    use_container_width=True)
    sev = df.groupby(["building", "severity"], observed=True).size().reset_index(name="reports")
    c2.plotly_chart(px.bar(sev, x="building", y="reports", color="severity", title="Severity by building",
                           category_orders={"severity": mn.SEVERITY_ORDER}), use_container_width=True)
    heat = df.pivot_table(index="building", columns="facility_category", values="report_id", aggfunc="count",
                          fill_value=0)
    st.plotly_chart(px.imshow(heat, text_auto=True, aspect="auto", color_continuous_scale="OrRd",
                              title="Heatmap: building × category"), use_container_width=True)
    c3, c4 = st.columns(2)
    wx = df.groupby(["weather_condition", "facility_category"]).size().reset_index(name="reports")
    c3.plotly_chart(px.bar(wx, x="weather_condition", y="reports", color="facility_category", barmode="stack",
                           title="Category by weather condition"), use_container_width=True)
    c4.plotly_chart(px.box(df.dropna(subset=["resolution_days"]), x="facility_category", y="resolution_days",
                           title="Resolution time by category"), use_container_width=True)
    st.write("**Drill-down:** choose a building to see its rooms")
    b = st.selectbox("Building", sorted(df["building"].unique()))
    room = df[df["building"] == b].groupby(["room_number", "facility_category"]).size().reset_index(name="reports")
    st.plotly_chart(px.bar(room, x="room_number", y="reports", color="facility_category",
                           title=f"Reports per room: {b}"), use_container_width=True)

# --------------------------------------------------- 4. insights ----
with tabs[3]:
    st.subheader("Interpretation and insights")
    st.caption("Generated automatically from the filtered records currently shown.")
    for line in mn.generate_insights(df):
        st.markdown(f"- {line}")
    st.warning("These findings describe the loaded dataset. With the bundled synthetic sample they only "
               "demonstrate how the system works and must not be reported as real findings.")

# ------------------------------------------------ 5. decision support ----
with tabs[4]:
    st.subheader("Maintenance prioritization")
    q = mn.priority_queue(df)
    t1, t2, t3, t4 = st.columns(4)
    for col, name in zip((t1, t2, t3, t4), ("Urgent", "High", "Moderate", "Routine")):
        col.metric(name, int((q["priority_tier"] == name).sum()))
    st.caption("Tiers use the priority score: Urgent ≥ 75, High 55–74, Moderate 35–54, Routine < 35. "
               "Score reflects severity, class disruption, repeat reports, maintenance gap and room capacity.")
    tier_pick = st.multiselect("Show tiers", ["Urgent", "High", "Moderate", "Routine"], default=["Urgent", "High"])
    st.dataframe(q[q["priority_tier"].isin(tier_pick)], use_container_width=True, height=380)
    st.subheader("Room hotspots (repeat-issue locations)")
    st.dataframe(mn.room_hotspots(df), use_container_width=True)
    st.subheader("Recommended management actions by category")
    top_cats = df["facility_category"].value_counts().head(5).index
    for c in top_cats:
        st.markdown(f"- **{c}** ({(df['facility_category'] == c).sum()} reports): {mn.ACTIONS[c]}")

# ---------------------------------------------------- 6. reports ----
with tabs[5]:
    st.subheader("Downloadable reports")
    q_all = mn.priority_queue(df)
    summary = ["# ASSU Facility Issue Summary Report",
               f"Records analysed: {len(df)} ({df['report_date'].min().date()} to {df['report_date'].max().date()})",
               "", "## Key findings"] + [f"- {x.replace('**', '')}" for x in mn.generate_insights(df)] + \
              ["", "## Recommended actions (top categories)"] + \
              [f"- {c}: {mn.ACTIONS[c]}" for c in df["facility_category"].value_counts().head(5).index]
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇ Filtered data (CSV)", df.drop(columns=["month"]).to_csv(index=False).encode("utf-8"),
                       "filtered_facility_issues.csv", "text/csv")
    c2.download_button("⬇ Priority queue (CSV)", q_all.to_csv(index=False).encode("utf-8"),
                       "priority_queue.csv", "text/csv")
    c3.download_button("⬇ Summary report (Markdown)", "\n".join(summary).encode("utf-8"),
                       "summary_report.md", "text/markdown")
    st.text("\n".join(summary))
