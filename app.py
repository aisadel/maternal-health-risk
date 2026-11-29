from __future__ import annotations

from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Maternal Health Insights", page_icon="✦", layout="wide")

NAVY = "#10102F"
ORANGE = "#F28C28"
TEAL = "#47B9A7"
RED = "#EB5B55"
GOLD = "#F5B52D"
RISK_ORDER = ["low risk", "mid risk", "high risk"]
FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
TARGET = "RiskLevel"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
.stApp { background: #F4F6FA; color: #171936; font-family: 'DM Sans', sans-serif; }
header[data-testid="stHeader"] { background: #10102F; }
[data-testid="stSidebar"] { background: #10102F; }
[data-testid="stSidebar"] * { color: #f5f5fb; }
h1,h2,h3 { font-family: 'Manrope',sans-serif !important; color:#151632; }
.hero { background:linear-gradient(110deg,#fff 0%,#fff 70%,#fff5eb 100%); border:1px solid #e8e9f0; border-radius:16px; padding:24px 28px; margin-bottom:14px; }
.eyebrow { color:#d97819; font-size:12px; font-weight:800; letter-spacing:1.6px; text-transform:uppercase; }
.hero-title { font:800 30px 'Manrope',sans-serif; color:#171735; line-height:1.2; margin:5px 0 8px; }
.hero-sub { color:#72758c; font-size:14px; }
.metric { background:white; border:1px solid #e6e8ef; border-radius:12px; padding:17px 20px; min-height:95px; }
.metric-label { color:#73778d; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.6px; }
.metric-value { color:#161735; font:800 27px 'Manrope',sans-serif; margin-top:5px; }
.metric-note { color:#9295a6; font-size:11px; margin-top:1px; }
.section-card { background:#fff; border:1px solid #e6e8ef; border-radius:12px; padding:18px 20px; }
.notice { background:#fff7ea; border-left:4px solid #f0a12c; padding:12px 15px; border-radius:5px; color:#68451b; font-size:13px; }
div[data-testid="stTabs"] button[aria-selected="true"] { color:#d97819; border-bottom-color:#f28c28; }
.stButton>button, .stDownloadButton>button { border-radius:8px; border:1px solid #e3e4ec; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def demo_data(n=600, seed=18):
    """Create illustrative, simulated records. These are not patient records."""
    rng = np.random.default_rng(seed)
    age = rng.integers(16, 46, n)
    sys = np.clip(rng.normal(118 + (age - 28) * .42, 17, n), 80, 190).round().astype(int)
    dia = np.clip(rng.normal(76 + (sys - 118) * .35, 11, n), 50, 125).round().astype(int)
    bs = np.clip(rng.normal(7.2 + (sys - 118) * .018, 1.6, n), 4.0, 19.0).round(1)
    temp = np.clip(rng.normal(98.2, .75, n), 96.0, 102.2).round(1)
    hr = np.clip(rng.normal(79 + (age - 28) * .12, 11, n), 55, 125).round().astype(int)
    score = ((sys >= 140).astype(int) * 2 + (dia >= 90).astype(int) * 1.8 +
             (bs >= 11).astype(int) * 1.7 + (age < 19).astype(int) * .6 +
             (age > 38).astype(int) * .8 + (temp >= 100.4).astype(int) * .9 +
             (hr >= 100).astype(int) * .5 + rng.normal(0, .8, n))
    risk = np.where(score >= 3.6, "high risk", np.where(score >= 1.6, "mid risk", "low risk"))
    weeks = rng.integers(1, 41, n)
    regions = rng.choice(["North", "Central", "South", "Coastal"], n, p=[.27,.31,.25,.17])
    df = pd.DataFrame({"RecordID": [f"SIM-{i:04d}" for i in range(1,n+1)],
                       "Age": age, "SystolicBP": sys, "DiastolicBP": dia,
                       "BS": bs, "BodyTemp": temp, "HeartRate": hr,
                       "GestationalWeek": weeks, "Region": regions, TARGET: risk})
    # Simulated missingness enables the data quality module to demonstrate its checks.
    for col, rate in [("BS", .025), ("HeartRate", .018), ("Region", .012)]:
        df.loc[rng.choice(df.index, int(n*rate), replace=False), col] = np.nan
    return df


def normalize_columns(df):
    df = df.copy()
    aliases = {"age":"Age", "systolicbp":"SystolicBP", "diastolicbp":"DiastolicBP",
               "bs":"BS", "bodytemp":"BodyTemp", "heartrate":"HeartRate",
               "risklevel":"RiskLevel", "risk_level":"RiskLevel",
               "gestationalweek":"GestationalWeek", "region":"Region"}
    df.columns = [aliases.get(str(c).strip().replace(" ", "").lower(), str(c).strip()) for c in df.columns]
    return df


def make_report(df, filtered, model_info, note):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    counts = filtered[TARGET].value_counts() if TARGET in filtered else pd.Series(dtype=int)
    rows = "".join(f"<tr><td>{label}</td><td>{count}</td></tr>" for label,count in counts.items())
    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>Maternal Health Dashboard Summary</title>
    <style>body{{font:15px Arial,sans-serif;color:#20213a;margin:42px}}h1{{color:#10102f}}th{{background:#10102f;color:white}}td,th{{padding:9px;border:1px solid #ddd}}table{{border-collapse:collapse}}</style></head><body>
    <h1>Maternal Health Insights</h1><p>Generated {now}</p><p><b>Data note:</b> {note}</p>
    <h2>Current filter summary</h2><p>{len(filtered)} records shown from {len(df)} available records.</p>
    <table><tr><th>Risk label</th><th>Records</th></tr>{rows}</table>
    <h2>Model demonstration</h2><p>{model_info}</p>
    <p><b>Interpretation:</b> Patterns in this report are descriptive of the selected dataset and are not medical advice or a diagnosis.</p>
    <p>For research or care decisions, validate the data, study methods, and recommendations with qualified advisers.</p></body></html>"""
    return html.encode("utf-8")


st.sidebar.markdown("### ✦ MATERNAL HEALTH")
st.sidebar.caption("Research dashboard starter")
uploaded = st.sidebar.file_uploader("Use your study dataset (CSV)", type=["csv"])
if uploaded:
    try:
        raw = normalize_columns(pd.read_csv(uploaded))
        missing = [c for c in FEATURES + [TARGET] if c not in raw.columns]
        if missing:
            st.sidebar.error("Missing required columns: " + ", ".join(missing))
            data, data_note = demo_data(), "SIMULATED DEMO DATA - not real patient records"
        else:
            data, data_note = raw, "Uploaded study dataset. Confirm de-identification and research approval before use."
    except Exception as exc:
        st.sidebar.error(f"Could not read CSV: {exc}")
        data, data_note = demo_data(), "SIMULATED DEMO DATA - not real patient records"
else:
    data, data_note = demo_data(), "SIMULATED DEMO DATA - not real patient records"

st.sidebar.markdown("---")
st.sidebar.caption("Filter the records")
if TARGET in data:
    risk_options = [x for x in RISK_ORDER if x in data[TARGET].dropna().astype(str).str.lower().unique()]
    chosen_risks = st.sidebar.multiselect("Risk category", risk_options, default=risk_options)
else:
    chosen_risks = []
if "Region" in data:
    regions = sorted(data["Region"].dropna().astype(str).unique())
    chosen_regions = st.sidebar.multiselect("Region", regions, default=regions)
else:
    chosen_regions = []
if "GestationalWeek" in data and data["GestationalWeek"].notna().any():
    minw, maxw = int(data.GestationalWeek.min()), int(data.GestationalWeek.max())
    weeks = st.sidebar.slider("Gestational week", minw, maxw, (minw,maxw))
else:
    weeks = None

filtered = data.copy()
if TARGET in filtered and chosen_risks:
    filtered = filtered[filtered[TARGET].astype(str).str.lower().isin(chosen_risks)]
if "Region" in filtered and chosen_regions:
    filtered = filtered[filtered.Region.astype(str).isin(chosen_regions)]
if weeks and "GestationalWeek" in filtered:
    filtered = filtered[filtered.GestationalWeek.between(*weeks)]

st.markdown(f"""<div class="hero"><div class="eyebrow">Maternal health · research analytics</div>
<div class="hero-title">MATERNAL HEALTH INSIGHTS</div><div class="hero-sub">Explore patterns, review risk group distributions, and prepare evidence for research discussion.</div></div>""", unsafe_allow_html=True)
st.markdown(f'<div class="notice"><b>Dataset status:</b> {data_note} &nbsp; | &nbsp; This educational dashboard is not a diagnostic or clinical decision tool.</div>', unsafe_allow_html=True)
st.write("")

tab_names = ["Overview", "Data Exploration", "Data Mining", "Visual Analysis", "Insights & Actions", "Reports"]
overview, explore, mining, visuals, insights, reports = st.tabs(tab_names)

with overview:
    st.subheader("Overview")
    total = len(filtered)
    risk_counts = filtered[TARGET].astype(str).str.lower().value_counts() if TARGET in filtered else pd.Series(dtype=int)
    high_n = int(risk_counts.get("high risk", 0)); med_n = int(risk_counts.get("mid risk", 0)); low_n = int(risk_counts.get("low risk", 0))
    metrics = [("RECORDS IN VIEW",f"{total:,}",f"of {len(data):,} available records"),
               ("LOWER RISK LABEL",f"{low_n:,}",f"{low_n/total:.0%} of view" if total else "No records"),
               ("MID RISK LABEL",f"{med_n:,}",f"{med_n/total:.0%} of view" if total else "No records"),
               ("HIGHER RISK LABEL",f"{high_n:,}",f"{high_n/total:.0%} of view" if total else "No records")]
    cols = st.columns(4)
    for col,(label,value,note) in zip(cols,metrics):
        col.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',unsafe_allow_html=True)
    st.write("")
    left,right = st.columns([1.5,1])
    with left:
        st.markdown("#### Maternal risk labels by gestational week")
        if "GestationalWeek" in filtered and TARGET in filtered and len(filtered):
            byweek = filtered.groupby(["GestationalWeek",TARGET],dropna=False).size().reset_index(name="Records")
            byweek[TARGET] = byweek[TARGET].astype(str).str.lower().str.title()
            fig = px.bar(byweek,x="GestationalWeek",y="Records",color=TARGET,barmode="group",
                         color_discrete_map={"Low Risk":TEAL,"Mid Risk":GOLD,"High Risk":RED},
                         labels={"GestationalWeek":"Gestational week","Records":"Records"})
            fig.update_layout(paper_bgcolor="white",plot_bgcolor="white",legend_title_text="",margin=dict(l=10,r=10,t=10,b=10),height=350)
            st.plotly_chart(fig,use_container_width=True)
        else: st.info("Add GestationalWeek and RiskLevel columns to view the weekly chart.")
    with right:
        st.markdown("#### Risk label share")
        if len(risk_counts):
            d = pd.DataFrame({"Risk label":[x.title() for x in risk_counts.index],"Records":risk_counts.values})
            fig = px.pie(d,values="Records",names="Risk label",hole=.62,color="Risk label",color_discrete_map={"Low Risk":TEAL,"Mid Risk":GOLD,"High Risk":RED})
            fig.update_layout(paper_bgcolor="white",margin=dict(l=0,r=0,t=10,b=0),height=350,legend_title_text="")
            st.plotly_chart(fig,use_container_width=True)
        else: st.info("RiskLevel labels are needed for this chart.")
    st.caption("Risk group names reflect dataset labels only; they are not an assessment of an individual.")

with explore:
    st.subheader("Data Exploration")
    st.caption("Dataset overview, descriptive statistics, distributions, trends, and missing-value analysis.")
    c1,c2,c3 = st.columns(3)
    c1.metric("Rows",f"{len(data):,}"); c2.metric("Columns",f"{data.shape[1]:,}"); c3.metric("Missing cells",f"{int(data.isna().sum().sum()):,}")
    a,b = st.columns(2)
    with a:
        st.markdown("#### Missing values by field")
        miss = data.isna().sum().rename("Missing").reset_index(names="Field")
        miss = miss[miss.Missing>0].sort_values("Missing",ascending=False)
        if len(miss): st.plotly_chart(px.bar(miss,x="Missing",y="Field",orientation="h",color_discrete_sequence=[ORANGE]),use_container_width=True)
        else: st.success("No missing values detected.")
    with b:
        st.markdown("#### Numeric distributions")
        numeric = [c for c in FEATURES if c in data.columns and pd.api.types.is_numeric_dtype(data[c])]
        if numeric:
            selected = st.selectbox("Choose a measure",numeric,key="hist_feature")
            fig = px.histogram(data,x=selected,color=TARGET if TARGET in data else None,barmode="overlay",opacity=.78,
                               color_discrete_map={"low risk":TEAL,"mid risk":GOLD,"high risk":RED})
            fig.update_layout(paper_bgcolor="white",plot_bgcolor="white",height=300,margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig,use_container_width=True)
    st.markdown("#### Summary statistics")
    st.dataframe(data.describe(include="all").transpose().round(2),use_container_width=True)
    st.markdown("#### Filtered records · drill down")
    st.dataframe(filtered,use_container_width=True,hide_index=True)

with mining:
    st.subheader("Data Mining Analysis")
    st.caption("Random Forest classification demonstration with a held-out evaluation split.")
    model_info = "Model not available: required feature/target columns are missing."
    if all(c in data.columns for c in FEATURES+[TARGET]):
        model_df = data[FEATURES+[TARGET]].copy().dropna()
        model_df[TARGET] = model_df[TARGET].astype(str).str.lower()
        model_df = model_df[model_df[TARGET].isin(RISK_ORDER)]
        if len(model_df)>=30 and model_df[TARGET].nunique()>1:
            X = model_df[FEATURES].apply(pd.to_numeric,errors="coerce")
            y = model_df[TARGET]
            valid = X.notna().all(axis=1); X=X[valid]; y=y[valid]
            le=LabelEncoder(); yenc=le.fit_transform(y)
            counts=pd.Series(yenc).value_counts()
            strat=yenc if counts.min()>=2 else None
            Xtr,Xte,ytr,yte=train_test_split(X,yenc,test_size=.25,random_state=42,stratify=strat)
            model=RandomForestClassifier(n_estimators=180,max_depth=7,min_samples_leaf=3,class_weight="balanced",random_state=42)
            model.fit(Xtr,ytr); pred=model.predict(Xte)
            acc=accuracy_score(yte,pred)
            model_info=f"Random Forest trained on {len(Xtr)} complete records and evaluated on {len(Xte)} held-out records; accuracy {acc:.1%}. Results describe this dataset only."
            m1,m2,m3=st.columns(3); m1.metric("Training records",f"{len(Xtr):,}"); m2.metric("Evaluation records",f"{len(Xte):,}"); m3.metric("Accuracy",f"{acc:.1%}")
            x,yc=st.columns(2)
            with x:
                cm=confusion_matrix(yte,pred,labels=np.arange(len(le.classes_)))
                fig=px.imshow(cm,x=le.classes_,y=le.classes_,text_auto=True,color_continuous_scale="Blues",labels=dict(x="Predicted label",y="Actual label",color="Records"))
                fig.update_layout(title="Confusion matrix",paper_bgcolor="white",height=350)
                st.plotly_chart(fig,use_container_width=True)
            with yc:
                imp=pd.DataFrame({"Feature":FEATURES,"Importance":model.feature_importances_}).sort_values("Importance")
                fig=px.bar(imp,x="Importance",y="Feature",orientation="h",color_discrete_sequence=[ORANGE])
                fig.update_layout(title="Feature importance",paper_bgcolor="white",height=350)
                st.plotly_chart(fig,use_container_width=True)
            with st.expander("Per-class evaluation details"):
                report=classification_report(yte,pred,labels=np.arange(len(le.classes_)),target_names=le.classes_,output_dict=True,zero_division=0)
                st.dataframe(pd.DataFrame(report).transpose().round(3),use_container_width=True)
            st.info("Model scores can be misleading when labels, records, or groups are imbalanced. A held-out split is a teaching demonstration, not proof of clinical performance.")
        else:
            st.warning("At least 30 complete records and 2 risk labels are needed to show the model demonstration.")
            model_info="Model not run: too few complete records or only one label is present."
    else:
        st.warning("Upload a CSV with these fields to run the model: " + ", ".join(FEATURES+[TARGET]))
    st.markdown("#### Model setup")
    st.write("Algorithm: Random Forest Classifier · 75/25 train/evaluation split · balanced class weights · 180 trees · fixed random seed for reproducibility.")

with visuals:
    st.subheader("Interactive Visualization")
    st.caption("Use the sidebar filters, choose measures, compare risk groups, and inspect filtered rows.")
    if len(filtered):
        numeric=[c for c in FEATURES if c in filtered.columns and pd.api.types.is_numeric_dtype(filtered[c])]
        if len(numeric)>=2:
            xcol,ycol=st.columns(2)
            with xcol: xfeature=st.selectbox("Horizontal measure",numeric,index=0,key="xfeature")
            with ycol: yfeature=st.selectbox("Vertical measure",numeric,index=min(1,len(numeric)-1),key="yfeature")
            color=TARGET if TARGET in filtered else None
            fig=px.scatter(filtered,x=xfeature,y=yfeature,color=color,hover_data=[c for c in ["RecordID","GestationalWeek","Region"] if c in filtered],opacity=.72,
                           color_discrete_map={"low risk":TEAL,"mid risk":GOLD,"high risk":RED},trendline=None)
            fig.update_layout(paper_bgcolor="white",plot_bgcolor="white",height=460)
            st.plotly_chart(fig,use_container_width=True)
        if "Region" in filtered and TARGET in filtered:
            comp=filtered.groupby(["Region",TARGET]).size().reset_index(name="Records")
            fig=px.bar(comp,x="Region",y="Records",color=TARGET,barmode="group",color_discrete_map={"low risk":TEAL,"mid risk":GOLD,"high risk":RED})
            fig.update_layout(title="Compare labels by region",paper_bgcolor="white",plot_bgcolor="white")
            st.plotly_chart(fig,use_container_width=True)
    else: st.info("No rows match the selected filters.")

with insights:
    st.subheader("Interpretation & Decision Support")
    st.caption("Describe observed patterns and suggest research follow-up for qualified review.")
    if len(filtered) and TARGET in filtered:
        dist=filtered[TARGET].astype(str).str.lower().value_counts(normalize=True)
        dominant=dist.index[0]; pct=dist.iloc[0]
        st.markdown(f"**Observed in current view:** the most frequent dataset label is **{dominant.title()}** ({pct:.0%}). This is a group-level description of the selected records.")
        if "GestationalWeek" in filtered and filtered.GestationalWeek.notna().any():
            weekly=filtered.groupby("GestationalWeek")[TARGET].apply(lambda s:(s.astype(str).str.lower()=="high risk").mean()).dropna()
            if len(weekly):
                peak=int(weekly.idxmax())
                st.write(f"The largest share of 'high risk' labels in any gestational week in this filtered view occurs at week {peak}. Review the number of records in each week before comparing percentages.")
    else:
        st.info("Add the RiskLevel label to enable category interpretations.")
    st.markdown("#### Suggested research and management follow-up")
    st.markdown("- Review records with missing values and document how they are handled.\n- Compare group sizes before interpreting differences; small groups can make percentages unstable.\n- Ask the research adviser or qualified maternal health staff to review any proposed thresholds and actions.\n- Use institution-approved protocols for any actual care decisions; this dashboard does not diagnose or recommend treatment.")
    st.markdown("#### Priority indicator")
    highshare=float((filtered[TARGET].astype(str).str.lower()=="high risk").mean()) if TARGET in filtered and len(filtered) else 0
    if highshare>=.25: st.error(f"Research review flag: high-risk labels make up {highshare:.0%} of the current view. Check data quality, group size, and local protocol with your adviser.")
    elif highshare>0: st.warning(f"Research review flag: {highshare:.0%} of the current view has a high-risk label. Check context and local protocol.")
    else: st.success("No high-risk labels appear in the current filtered view. This does not establish that any person is clinically low risk.")

with reports:
    st.subheader("Reporting")
    st.caption("Download a snapshot for decision-makers and research discussion.")
    st.write(model_info)
    st.download_button("Download filtered data (CSV)",filtered.to_csv(index=False).encode("utf-8"),"maternal_dashboard_filtered.csv","text/csv",use_container_width=True)
    st.download_button("Download summary report (HTML)",make_report(data,filtered,model_info,data_note),"maternal_health_summary.html","text/html",use_container_width=True)
    st.markdown("#### Data fields")
    st.dataframe(pd.DataFrame({"Field":data.columns,"Type":[str(t) for t in data.dtypes],"Missing":data.isna().sum().values}),hide_index=True,use_container_width=True)

with st.sidebar.expander("About this prototype"):
    st.write("Built as a capstone dashboard starter. Replace the sample data, align fields and analysis with the approved maternal research proposal, and have the model reviewed before presenting findings.")
    st.write("Demo records are generated in code and do not represent real patients.")
