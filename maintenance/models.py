"""Preprocessing, estimators, score and validation-only threshold selection."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score
from maintenance.data import features, TARGET, SEED

NAMES=("Random Forest","XGBoost","Isolation Forest")

def build_model(name, x, y):
    pre=ColumnTransformer([("numeric",StandardScaler(),[c for c in x if c!="Type"]),("category",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["Type"])])
    if name=="Random Forest":
        model=RandomForestClassifier(n_estimators=250,min_samples_leaf=2,class_weight="balanced_subsample",random_state=SEED,n_jobs=2)
    elif name=="XGBoost":
        from xgboost import XGBClassifier
        model=XGBClassifier(n_estimators=220,max_depth=4,learning_rate=.06,subsample=.9,colsample_bytree=.9,scale_pos_weight=float((y==0).sum()/(y==1).sum()),eval_metric="logloss",random_state=SEED,n_jobs=2,tree_method="hist")
    elif name=="Isolation Forest":
        model=IsolationForest(n_estimators=200,contamination="auto",random_state=SEED,n_jobs=2)
    else: raise ValueError("Unknown model")
    return Pipeline([("preprocess",pre),("model",model)])

def fit_model(name, train):
    x,y=features(train),train[TARGET]
    model=build_model(name,x,y)
    if name=="Isolation Forest":
        model.fit(x) # unsupervised fit; thresholds below use labeled validation
    else: model.fit(x,y)
    return model

def score_model(name,model,df):
    x=features(df)
    score=-model.score_samples(x) if name=="Isolation Forest" else model.predict_proba(x)[:,1]
    return np.asarray(score)

def choose_threshold(y,score):
    """Maximize validation F1, breaking ties toward higher thresholds."""
    p,r,t=precision_recall_curve(y,score)
    if not len(t): raise ValueError("Empty validation scores")
    vals=np.divide(2*p[:-1]*r[:-1],p[:-1]+r[:-1],out=np.zeros_like(t,dtype=float),where=(p[:-1]+r[:-1])>0)
    idx=np.flatnonzero(np.isclose(vals,vals.max()))[-1]
    return float(t[idx])

def metrics(y,scores,threshold):
    pred=(np.array(scores)>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"accuracy":float(accuracy_score(y,pred)),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),"average_precision":float(average_precision_score(y,scores)),"roc_auc":float(roc_auc_score(y,scores)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}

def curves(y,scores):
    from sklearn.metrics import roc_curve
    p,r,_=precision_recall_curve(y,scores)
    fpr,tpr,_=roc_curve(y,scores)
    return {"precision":p.tolist(),"recall":r.tolist(),"fpr":fpr.tolist(),"tpr":tpr.tolist()}
