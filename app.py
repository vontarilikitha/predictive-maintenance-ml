"""Local portfolio dashboard. No API keys, cloud services, or serialized models."""
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from maintenance.data import DATA, TARGET, NUMERIC, RAW_FEATURES, read_data, partition, sha256
from maintenance.models import fit_model, score_model, choose_threshold

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="Predictive Maintenance",page_icon="⚙️",layout="wide")

@st.cache_data
def load():
    df=read_data()
    report=json.loads((ROOT/"results/report.json").read_text())
    scores=pd.read_csv(ROOT/"results/metrics.csv")
    if sha256(DATA)!=report["data_sha256"]:
        raise ValueError("Dataset does not match bundled metrics.")
    if len(scores)!=8 or set(scores["split"])!={"stratified","ordered"}:
        raise ValueError("Incomplete evaluation results.")
    return df,report,scores

@st.cache_resource
def local_predictor(digest):
    """Train only on the fixed stratified training records; threshold on validation."""
    df=read_data()
    train,val,_=partition(df,"stratified")
    rf=fit_model("Random Forest",train)
    threshold=choose_threshold(val[TARGET],score_model("Random Forest",rf,val))
    return rf,threshold

st.title("Industrial Predictive Maintenance")
st.caption("AI4I 2020 · Sensor-based failure classification and anomaly detection")
try:
    df,report,scores=load()
except (ValueError,FileNotFoundError,KeyError) as exc:
    st.error(str(exc));st.stop()
page=st.sidebar.radio("Dashboard",["Overview","Model comparison","Sensor assessment","Data exploration","Methodology"])
st.sidebar.caption("Offline portfolio demonstration · Synthetic benchmark, not a live machine monitor")
mode=st.sidebar.selectbox("Evaluation split",["stratified","ordered"],format_func=lambda x:"Stratified 60/20/20" if x=="stratified" else "Row-order 60/20/20")
tab=scores.loc[scores["split"]==mode].copy()
details=report["splits"][mode]
best=tab.loc[tab.selected_by_validation].iloc[0]
percent=lambda x:f"{x:.1%}"

if page=="Overview":
    a,b,c,d=st.columns(4)
    a.metric("Machine observations",f"{len(df):,}")
    b.metric("Failure observations",f"{int(df[TARGET].sum()):,}",percent(df[TARGET].mean()))
    c.metric("Holdout average precision",f"{best.average_precision:.3f}")
    d.metric("Holdout F1",f"{best.f1:.3f}")
    st.caption(f"Selected on validation average precision: {best.model}. Scores reflect the selected holdout split.")
    left,right=st.columns([1,2])
    with left:
        counts=df[TARGET].map({0:"Normal",1:"Failure"}).value_counts().rename_axis("Class").reset_index(name="Records")
        st.plotly_chart(px.pie(counts,names="Class",values="Records",hole=.6,color_discrete_sequence=["#5A8FAD","#D97735"],title="Dataset class balance"),width="stretch")
    with right:
        split=pd.DataFrame(details["partition"]).T.reset_index(names="Partition")
        split["Normal"]=split.rows-split.failures
        st.plotly_chart(px.bar(split,x="Partition",y=["Normal","failures"],title="Train, validation and holdout",color_discrete_sequence=["#5A8FAD","#D97735"]),width="stretch")
    st.subheader("Operational interpretation")
    st.write(f"{best.model} flagged {int(best.tp)} actual failures and missed {int(best.fn)} failures; it raised {int(best.fp)} false alerts on {details['partition']['test']['rows']:,} holdout observations.")
    st.warning("AI4I is synthetic, and the labels describe machine state at the same observation. This benchmark is not a forecast of when a real machine will fail.")

elif page=="Model comparison":
    st.subheader("Rare-event detection")
    metrics=["precision","recall","f1","average_precision","roc_auc","accuracy"]
    long=tab.melt(id_vars="model",value_vars=metrics[:4],var_name="Metric",value_name="Score")
    st.plotly_chart(px.bar(long,x="model",y="Score",color="Metric",barmode="group",title="Minority-class metrics",range_y=[0,1],color_discrete_sequence=px.colors.qualitative.Safe),width="stretch")
    table=tab[["model",*metrics,"tp","fp","fn","tn"]].set_index("model")
    st.dataframe(table,hide_index=False,width="stretch")
    curve_type=st.radio("Curve",["Precision–recall","ROC"],horizontal=True)
    series=[]
    for name,item in details["models"].items():
        c=item["curves"]
        if curve_type=="Precision–recall": x,y=c["recall"],c["precision"]
        else: x,y=c["fpr"],c["tpr"]
        series.extend({"X":xx,"Y":yy,"Model":name} for xx,yy in zip(x,y))
    plot=px.line(pd.DataFrame(series),x="X",y="Y",color="Model",labels={"X":"Recall" if curve_type=="Precision–recall" else "False-positive rate","Y":"Precision" if curve_type=="Precision–recall" else "True-positive rate"})
    if curve_type=="Precision–recall": plot.add_hline(y=details["partition"]["test"]["prevalence"],line_dash="dot",annotation_text="No-skill AP")
    else: plot.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line_dash="dot")
    st.plotly_chart(plot,width="stretch")
    picked=st.selectbox("Confusion matrix",tab.model.tolist())
    r=tab.loc[tab.model==picked].iloc[0]
    matrix=pd.DataFrame([[r.tn,r.fp],[r.fn,r.tp]],index=["Actual normal","Actual failure"],columns=["Predicted normal","Predicted failure"])
    st.plotly_chart(px.imshow(matrix,text_auto=True,color_continuous_scale="Blues",aspect="auto"),width="stretch")
    st.caption("Thresholds chosen using validation F1; model choice uses validation AP. Isolation Forest training is unlabeled, but its threshold is label-assisted on validation.")

elif page=="Sensor assessment":
    st.subheader("Assess a sensor observation")
    st.caption("Fresh local Random Forest trained only on the fixed stratified training partition; threshold set on its validation partition. This page always uses the stratified split.")
    with st.form("assessment"):
        c1,c2,c3=st.columns(3)
        kind=c1.selectbox("Product type",["L","M","H"])
        air=c2.number_input("Air temperature (K)",min_value=1.0,max_value=1000.0,value=300.0,step=.1)
        process=c3.number_input("Process temperature (K)",min_value=1.0,max_value=1000.0,value=310.0,step=.1)
        speed=c1.number_input("Rotational speed (rpm)",min_value=1,value=1500,step=10)
        torque=c2.number_input("Torque (Nm)",min_value=0.0,value=40.0,step=.1)
        wear=c3.number_input("Tool wear (min)",min_value=0,value=120,step=5)
        submitted=st.form_submit_button("Assess observation")
    if submitted:
        item=pd.DataFrame([[kind,air,process,speed,torque,wear]],columns=RAW_FEATURES)
        outside=[c for c in NUMERIC if not df[c].min()<=item[c].iloc[0]<=df[c].max()]
        if outside: st.warning("Outside observed dataset ranges: "+", ".join(outside)+". Do not interpret as a reliable assessment.")
        model,threshold=local_predictor(report["data_sha256"])
        score=float(score_model("Random Forest",model,item)[0])
        if score>=threshold: st.warning("Model flags this observation for review.")
        else: st.info("Model does not flag this observation.")
        a,b=st.columns(2)
        a.metric("Model score",f"{score:.3f}");b.metric("Validation threshold",f"{threshold:.3f}")
        st.caption("The score is not a calibrated failure probability. Do not use this experimental model to make equipment safety decisions.")
    st.markdown("**Try a range of readings** — change torque, speed, or tool wear to see how the score varies.")
elif page=="Data exploration":
    st.subheader("Sensor distributions")
    picked=st.selectbox("Sensor",NUMERIC)
    view=df.assign(Class=df[TARGET].map({0:"Normal",1:"Failure"}))
    st.plotly_chart(px.histogram(view,x=picked,color="Class",barmode="overlay",histnorm="probability density",opacity=.65,color_discrete_sequence=["#5A8FAD","#D97735"]),width="stretch")
    st.plotly_chart(px.scatter(view.sample(3000,random_state=42),x=NUMERIC[2],y=NUMERIC[3],color="Class",opacity=.65,title="Rotational speed vs torque (3,000-row sample)"),width="stretch")
    st.dataframe(df[RAW_FEATURES+[TARGET]].describe(include="all").astype(str),width="stretch")
    st.caption("Outcome labels are used only for analysis, not features.")
else:
    st.subheader("Reproducible experiment")
    st.markdown("1. Validate the CSV.\n2. Separate train, validation and test before fitting.\n3. Use six measured predictors and three deterministic sensor-derived features.\n4. Fit preprocessing only on training.\n5. Tune alert thresholds using validation F1; select model by validation average precision.\n6. Evaluate once on the test split.")
    st.write("**Excluded leakage-prone columns:**",", ".join(report["excluded_columns"]))
    st.write("**Feature list:**",", ".join(report["features"]))
    st.json(details["partition"])
    st.warning("The ordered partition by UDI is a sensitivity check, not independent real-world chronological validation. The benchmark cannot prove future-failure prediction, safety, generalization or useful real-world maintenance scheduling.")
    st.download_button("Download evaluation CSV",(ROOT/"results/metrics.csv").read_bytes(),file_name="metrics.csv",mime="text/csv")
    st.caption("Data: AI4I 2020 Predictive Maintenance Dataset (2020), UCI Machine Learning Repository, CC BY 4.0. DOI: 10.24432/C5HS5C.")
