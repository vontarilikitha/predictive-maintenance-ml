"""Train and evaluate; never select a threshold or estimator on test data."""
import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import numpy as np
import sklearn
from maintenance.data import DATA, ROOT, TARGET, EXCLUDED, SEED, read_data, partition, split_summary, features, sha256
from maintenance.models import NAMES, fit_model, score_model, choose_threshold, metrics, curves

def experiment(df,mode):
    train,val,test=partition(df,mode)
    metrics_rows=[]
    detailed={}
    for name in NAMES:
        model=fit_model(name,train)
        vs=score_model(name,model,val)
        threshold=choose_threshold(val[TARGET],vs)
        va=metrics(val[TARGET],vs,threshold)
        ts=score_model(name,model,test)
        te=metrics(test[TARGET],ts,threshold)
        metrics_rows.append({"split":mode,"model":name,"threshold":threshold,"validation_f1":va["f1"],"validation_ap":va["average_precision"],**te})
        detailed[name]={"validation":va,"test":te,"threshold":threshold,"curves":curves(test[TARGET],ts)}
        print(f"{mode}: {name} AP={te['average_precision']:.4f} F1={te['f1']:.4f} recall={te['recall']:.4f}",flush=True)
    # Selection established by validation AP; test scores are diagnostic only.
    selected=max(metrics_rows,key=lambda row:row["validation_ap"])["model"]
    for row in metrics_rows: row["selected_by_validation"]=row["model"]==selected
    scores=np.zeros(len(test))
    baseline=metrics(test[TARGET],scores,1.0)
    metrics_rows.append({"split":mode,"model":"Always normal","threshold":1.0,"validation_f1":0.0,
                         "validation_ap":float(val[TARGET].mean()),**baseline,"selected_by_validation":False})
    return metrics_rows, {"partition":split_summary([train,val,test]),"selected_by_validation_ap":selected,"models":detailed}

def run(data=DATA,out=ROOT/"results"):
    import xgboost
    df=read_data(data)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[];details={}
    for mode in ["stratified","ordered"]:
        result,report=experiment(df,mode);rows.extend(result);details[mode]=report
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)
    report={"dataset":"AI4I 2020 Predictive Maintenance Dataset (UCI; synthetic)","data_sha256":sha256(data),"rows":len(df),"failures":int(df[TARGET].sum()),"seed":SEED,"features":list(features(df).columns),"excluded_columns":EXCLUDED,"created_at":datetime.now(timezone.utc).isoformat(),"versions":{"python":platform.python_version(),"pandas":pd.__version__,"numpy":np.__version__,"scikit_learn":sklearn.__version__,"xgboost":xgboost.__version__},"method":"60/20/20; training fit, validation threshold max F1, model selection by validation average precision; untouched test evaluation; ordered split by UDI is a sensitivity check, not a real temporal deployment","splits":details}
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"Saved evaluation to {out}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--out",type=Path,default=ROOT/"results")
    a=p.parse_args()
    run(a.data,a.out)
if __name__=="__main__": main()
