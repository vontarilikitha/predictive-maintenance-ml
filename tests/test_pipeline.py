import json
import numpy as np
import pandas as pd
import pytest
from maintenance.data import DATA, ROOT, TARGET, RAW_FEATURES, EXCLUDED, read_data, features, partition, sha256
from maintenance.models import fit_model, score_model, choose_threshold, metrics

@pytest.fixture(scope="module")
def df(): return read_data()

def test_dataset(df):
    assert df.shape==(10000,14)
    assert df[TARGET].sum()==339
    assert sha256(DATA)==json.loads((ROOT/"results/report.json").read_text())["data_sha256"]

def test_leakage_exclusion(df):
    x=features(df)
    assert not set(EXCLUDED)&set(x.columns)
    copied=df.copy()
    for col in EXCLUDED:
        copied[col]="intentionally changed"
    pd.testing.assert_frame_equal(x,features(copied))

@pytest.mark.parametrize("mode",["stratified","ordered"])
def test_splits(df,mode):
    parts=partition(df,mode)
    assert [len(x) for x in parts]==[6000,2000,2000]
    assert len(set.union(*(set(x.UDI) for x in parts)))==len(df)
    assert sum(x[TARGET].sum() for x in parts)==339
    if mode=="ordered": assert parts[0].UDI.max()<parts[1].UDI.min()<parts[2].UDI.min()

@pytest.mark.parametrize("column,value",[("Type","X"),("Torque [Nm]",-1),("Tool wear [min]",float("inf")),("Air temperature [K]",0)])
def test_reject_bad_readings(df,column,value):
    x=df.iloc[:1][RAW_FEATURES].copy()
    x[column]=value
    with pytest.raises(ValueError): features(x)

def test_missing_field(df):
    with pytest.raises(ValueError): features(df.drop(columns=["Torque [Nm]"]))

def test_threshold():
    assert choose_threshold([0,0,1,1],[.1,.2,.8,.9])==pytest.approx(.8)

def test_metrics():
    m=metrics([0,0,1,1],[.1,.9,.8,.7],.75)
    assert (m["tn"],m["fp"],m["fn"],m["tp"])==(1,1,1,1)
    assert m["f1"]==.5

def test_real_rf_prediction(df):
    train,val,test=partition(df,"stratified")
    model=fit_model("Random Forest",train)
    threshold=choose_threshold(val[TARGET],score_model("Random Forest",model,val))
    scores=score_model("Random Forest",model,test)
    assert scores.shape==(2000,)
    assert np.isfinite(scores).all()
    report=json.loads((ROOT/"results/report.json").read_text())
    expected=report["splits"]["stratified"]["models"]["Random Forest"]
    assert 0 <= threshold <= 1
    assert metrics(test[TARGET],scores,threshold)["f1"]==pytest.approx(expected["test"]["f1"],abs=0.08)

def test_all_report_consistency():
    scores=pd.read_csv(ROOT/"results/metrics.csv")
    report=json.loads((ROOT/"results/report.json").read_text())
    assert len(scores)==8
    for split in report["splits"]:
        rows=scores[scores["split"]==split]
        assert rows.selected_by_validation.sum()==1
        assert rows.loc[rows.selected_by_validation,"model"].iloc[0]==report["splits"][split]["selected_by_validation_ap"]
        for _,r in rows.iterrows():
            assert r.tn+r.fp+r.fn+r.tp==2000
            assert r.fn+r.tp==report["splits"][split]["partition"]["test"]["failures"]
            assert r.recall==pytest.approx(r.tp/(r.tp+r.fn))
            assert r.precision==pytest.approx(r.tp/(r.tp+r.fp) if r.tp+r.fp else 0)
