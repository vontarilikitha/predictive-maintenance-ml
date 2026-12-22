"""Validate AI4I inputs and construct strictly allowlisted sensor features."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ai4i2020.csv"
TARGET = "Machine failure"
RAW_FEATURES = ["Type","Air temperature [K]","Process temperature [K]","Rotational speed [rpm]","Torque [Nm]","Tool wear [min]"]
NUMERIC = RAW_FEATURES[1:]
EXCLUDED = ["UDI","Product ID",TARGET,"TWF","HDF","PWF","OSF","RNF"]
ENGINEERED = ["Temperature gap [K]","Estimated power [W]","Torque-wear index"]
SEED=42

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def features(df):
    """Pass only measured fields; ignore all targets and identifiers."""
    if not set(RAW_FEATURES).issubset(df.columns):
        raise ValueError("Missing required sensor fields")
    result = df[RAW_FEATURES].copy()
    if not result["Type"].isin(["L","M","H"]).all():
        raise ValueError("Type must be L, M or H")
    for c in NUMERIC:
        result[c] = pd.to_numeric(result[c], errors="raise").astype(float)
        if not np.isfinite(result[c]).all():
            raise ValueError(f"{c} must be finite")
    if (result[NUMERIC[:3]] <= 0).any().any() or (result[NUMERIC[3:]] < 0).any().any():
        raise ValueError("Temperatures and speed must be positive; torque/wear nonnegative")
    result[ENGINEERED[0]]=result[NUMERIC[1]]-result[NUMERIC[0]]
    result[ENGINEERED[1]]=result[NUMERIC[2]]*result[NUMERIC[3]]*2*np.pi/60
    result[ENGINEERED[2]]=result[NUMERIC[3]]*result[NUMERIC[4]]
    result = result.rename(columns={c:c.replace("[","(").replace("]",")") for c in result.columns})
    return result

def read_data(path=DATA):
    df=pd.read_csv(path)
    if not set(RAW_FEATURES+EXCLUDED).issubset(df.columns):
        raise ValueError("AI4I columns missing")
    if df.empty or df["UDI"].isna().any() or df["UDI"].duplicated().any():
        raise ValueError("Empty dataset or missing/duplicate UDI")
    if not df[TARGET].isin([0,1]).all() or df[TARGET].nunique()!=2:
        raise ValueError("Expected binary target with both classes")
    features(df)
    return df

def partition(df, mode="stratified"):
    """60/20/20; ordered sensitivity split never shuffles or fits to the test set."""
    if mode=="stratified":
        train,rest=train_test_split(df,test_size=.4,stratify=df[TARGET],random_state=SEED)
        val,test=train_test_split(rest,test_size=.5,stratify=rest[TARGET],random_state=SEED)
    elif mode=="ordered":
        df=df.sort_values("UDI")
        a,b=int(len(df)*.6),int(len(df)*.8)
        train,val,test=df.iloc[:a],df.iloc[a:b],df.iloc[b:]
    else: raise ValueError("Invalid split mode")
    parts=[train,val,test]
    if any(p[TARGET].nunique()!=2 for p in parts):
        raise ValueError("Each split must contain both classes")
    ids=[set(p["UDI"]) for p in parts]
    if any(ids[i]&ids[j] for i,j in [(0,1),(0,2),(1,2)]):
        raise RuntimeError("Overlapping identifiers")
    return parts

def split_summary(parts):
    return {name:{"rows":len(p),"failures":int(p[TARGET].sum()),"prevalence":float(p[TARGET].mean())}
            for name,p in zip(("train","validation","test"),parts)}
