"""Future-month hierarchy and within-parent child bootstrap sensitivity."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def blocked(months):
    months=np.asarray(months)
    unique=np.unique(months)
    if len(unique)<5:
        raise ValueError("at least five distinct months required")
    boundary=unique[int(.8*len(unique))]
    return months<boundary, months>=boundary, int(boundary)


def run(data,output):
    from .hierarchy import CONTINUOUS,DIRECTIONS,class_shap,digest,surrogate,sample_ids
    files=sorted(data.glob("PRSA_Data_*_20130301-20170228.csv"))
    if len(files)!=12: raise ValueError("expected the 12 station files")
    df=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    train,test,boundary=blocked(100*df.year+df.month)
    x=df[CONTINUOUS].to_numpy(dtype=float)
    med=np.nanmedian(x[train],axis=0)
    x=np.where(np.isnan(x),med,x)
    scaler=StandardScaler().fit(x[train])
    wind=df.wd.fillna("MISSING").to_numpy()
    if not np.isin(wind,DIRECTIONS).all(): raise ValueError("unknown wind direction")
    x=np.column_stack([scaler.transform(x),wind[:,None]==np.array(DIRECTIONS)])
    ti=np.flatnonzero(train);vi=np.flatnonzero(test)
    parent=KMeans(3,n_init=5,random_state=42).fit(x[sample_ids(ti,30000,42)])
    yp=parent.predict(x[ti]);yv=parent.predict(x[vi])
    pm,pfaith=surrogate(x[ti],yp,x[vi],yv)
    rows=[]
    for group in range(3):
        tr=ti[yp==group];ev=vi[yv==group]
        fit=sample_ids(tr,10000,42);probe=sample_ids(tr,1500,43)
        grid=[]
        for k in (2,3,4):
            model=KMeans(k,n_init=5,random_state=42).fit(x[fit])
            labels=model.predict(x[probe])
            if len(np.unique(labels))>1:
                grid.append((silhouette_score(x[probe],labels),k,model))
        _,k,child=max(grid,key=lambda r:r[0])
        truth=child.predict(x[ev])
        cm,faith=surrogate(x[tr],child.predict(x[tr]),x[ev],truth)
        audit=sample_ids(ev,1500,42)
        base_labels=child.predict(x[audit])
        ci=np.abs(class_shap(cm,x[audit],base_labels)).mean(0)
        pi=np.abs(class_shap(pm,x[audit],np.full(len(audit),group))).mean(0)
        reps=[]
        for seed in (43,44,45):
            sample=np.random.default_rng(seed).choice(tr,len(fit),replace=True)
            boot=KMeans(k,n_init=5,random_state=seed).fit(x[sample])
            yboot=boot.predict(x[tr])
            bm,bfaith=surrogate(x[tr],yboot,x[ev],boot.predict(x[ev]))
            counts=np.zeros((k,k),int)
            np.add.at(counts,(child.predict(x[tr]),yboot),1)
            old,new=linear_sum_assignment(-counts)
            mapping=dict(zip(old,new))
            classes=np.array([mapping[label] for label in base_labels])
            bi=np.abs(class_shap(bm,x[audit],classes)).mean(0)
            rho=spearmanr(ci,bi).statistic
            reps.append(dict(seed=seed,ari=adjusted_rand_score(truth,boot.predict(x[ev])),
                             attribution_rank_rho=float(rho) if np.isfinite(rho) else None,fidelity=bfaith))
        rows.append(dict(parent=group,train_n=len(tr),held_n=len(ev),child_k=k,
                         train_candidates=[(s,n) for s,n,_ in grid],held_fidelity=faith,
                         audit_rows=audit.tolist(),child_minus_parent_abs_shap=(ci-pi).tolist(),bootstrap=reps))
    report=dict(first_held_month=boundary,parent_held_fidelity=pfaith,children=rows,
                features=CONTINUOUS+["wd_"+w for w in DIRECTIONS],inputs={p.name:digest(p) for p in files},
                script=digest(__file__),nested_helpers=digest(Path(__file__).with_name("hierarchy.py")),
                scope="Future-month child stability conditional on the fitted parent partition")
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    with threadpool_limits(limits=2):run(a.data_dir,a.output)
