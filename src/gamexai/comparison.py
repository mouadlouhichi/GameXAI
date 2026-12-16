import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix, adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from .hierarchy import CONTINUOUS, DIRECTIONS, FEATURES, surrogate, class_shap, sample_ids, metrics, stage


def run(frame, out, b):
    from lime.lime_tabular import LimeTabularExplainer
    from scipy.stats import spearmanr
    from lightgbm import Booster
    from sklearn.base import clone
    from threadpoolctl import threadpool_limits
    import lightgbm as lgb
    a = out/'beijing_artifacts'
    p = np.load(a/'parent_assignments.npz')
    v = frame[CONTINUOUS].to_numpy(dtype=np.float32)
    v = (np.where(np.isnan(v),p['medians'],v)-p['scaler_mean'])/p['scaler_scale']
    wind = pd.Categorical(frame.wd.fillna('MISSING'), categories=DIRECTIONS).codes
    assert wind.min() >= 0
    bx = np.column_stack([v,wind])
    def expand(x, weather):
        return np.column_stack([x[:,:-1],x[:,-1,None]==np.arange(len(DIRECTIONS))]) if weather else x
    def tasks():
        from sklearn.metrics import pairwise_distances_argmin
        yield 'parent',bx,p['train_rows'],p['train_labels'],p['test_rows'],p['test_labels'],a/'parent_model.txt'
        for c in b['children']:
            i=c['parent']
            d=np.load(a/f'child_{i}_assignments_and_shap.npz')
            yield f'child_{i}',bx,d['train_rows'],d['train_labels'],d['test_rows'],d['test_labels'],a/f'child_{i}_model.txt'
    def sparse90(scores):
        s=np.sort(np.abs(scores))[::-1]
        return int(np.searchsorted(np.cumsum(s),.9*s.sum())+1) if s.sum() else 0
    def groups(attrs,weather):
        return np.column_stack([attrs[:,:10],attrs[:,10:].sum(axis=1)]) if weather else attrs
    local, stable, fidelity_rows = [], [], []
    for name,x,tr,yt,te,yv,path in tasks():
        rng=np.random.default_rng(42)
        weather=True
        names=list(CONTINUOUS)+['wd']
        rows=rng.choice(len(te),min(60,len(te)),replace=False)
        xx=x[te[rows]]
        targets=yv[rows]
        model=Booster(model_file=str(path))
        features=expand(xx,weather)
        predicted=model.predict(expand(x[te],weather)).argmax(axis=1)
        report=classification_report(yv,predicted,output_dict=True,zero_division=0)
        fidelity_rows.append(dict(task=name,macro_f1=report['macro avg']['f1-score'],by_class=report,confusion=confusion_matrix(yv,predicted).tolist()))
        attrs=groups(class_shap(model,features,targets),weather)
        base=np.median(x[tr],axis=0)
        if weather: base[-1]=np.bincount(x[tr,-1].astype(int)).argmax()
        background=x[rng.choice(tr,min(len(tr),5000),replace=False)]
        lime=LimeTabularExplainer(background,mode='regression',feature_names=names,
            categorical_features=[10] if weather else [],random_state=42)
        for i,(row,y) in enumerate(zip(xx,targets)):
            def score(batch):
                return model.predict(expand(batch,weather),raw_score=True,num_threads=2)[:,y]
            explanation=lime.explain_instance(row,score,num_features=len(names),num_samples=1000)
            coeff=np.zeros(len(names))
            for j,value in explanation.local_exp[1]: coeff[j]=value
            orders=[np.argsort(-abs(s))[:3] for s in (attrs[i],coeff)]
            rec=dict(task=name,row=int(te[rows[i]]),target=int(y),rho=spearmanr(abs(attrs[i]),abs(coeff)).statistic,
                     top3_overlap=len(set(orders[0]) & set(orders[1]))/3)
            for method,s,idx in zip(('tree','lime'),(attrs[i],coeff),orders):
                deleted=row.copy()
                deleted[idx]=base[idx]
                inserted=base.copy()
                inserted[idx]=row[idx]
                full,masked,restored,empty=score(np.array([row,deleted,inserted,base]))
                rec.update({method+'_delete_drop':full-masked,method+'_insert_gain':restored-empty,method+'_sparse90':sparse90(s)})
            random_scores=[]
            for _ in range(30):
                idx=rng.permutation(len(names))[:3]
                deleted=row.copy();deleted[idx]=base[idx]
                inserted=base.copy();inserted[idx]=row[idx]
                full,masked,restored,empty=score(np.array([row,deleted,inserted,base]))
                random_scores.append((full-masked,restored-empty))
            rd,ri=np.mean(random_scores,axis=0)
            rec.update(random_delete_drop=rd,random_insert_gain=ri)
            local.append(rec)
        for bootstrap in (False,True):
            for seed in (43,44,45):
                ids=np.random.default_rng(seed).choice(len(tr),len(tr),replace=True) if bootstrap else np.arange(len(tr))
                replica=lgb.LGBMClassifier(objective='multiclass',num_class=len(np.unique(yt)),deterministic=True,force_col_wise=True,n_estimators=80,learning_rate=.05,num_leaves=31,n_jobs=2,
                    random_state=seed,verbosity=-1).fit(expand(x[tr[ids]],weather),yt[ids])
                alt=groups(class_shap(replica,features,targets),weather)
                stable.append(dict(task=name,bootstrap=bootstrap,seed=seed,global_rank_rho=spearmanr(abs(attrs).mean(0),abs(alt).mean(0)).statistic))
        print(name,'complete',flush=True)
        pd.DataFrame(local).to_csv(out/'lime_tree_local.csv',index=False)
        pd.DataFrame(stable).to_csv(out/'surrogate_stability.csv',index=False)
        (out/'fidelity_diagnostics.json').write_text(json.dumps(fidelity_rows,indent=2))


    from sklearn.metrics import adjusted_rand_score
    from .hierarchy import sample_ids
    child_refits=[]
    for child in b['children']:
        pid=child['parent']
        d=np.load(a/f'child_{pid}_assignments_and_shap.npz')
        train_x=expand(bx[d['train_rows']],True).astype('float32')
        test_x=expand(bx[d['test_rows']],True).astype('float32')
        probe=expand(bx[d['shap_rows']],True).astype('float32')
        fit=sample_ids(np.arange(len(train_x)),15000,52+pid)
        reference=abs(groups(d['child_shap'],True)).mean(0)
        for bootstrap in (False,True):
            for seed in (43,44,45):
                ids=np.random.default_rng(seed).choice(fit,len(fit),replace=True) if bootstrap else fit
                with threadpool_limits(limits=2):
                    km=KMeans(n_clusters=child['selected_k'],random_state=seed,n_init=3,max_iter=100).fit(train_x[ids])
                    pred=km.predict(test_x)
                    replica,metrics=surrogate(train_x,km.predict(train_x),test_x,pred)
                    imp=abs(groups(class_shap(replica,probe,km.predict(probe)),True)).mean(0)
                child_refits.append(dict(parent=pid,seed=seed,bootstrap=bootstrap,assignment_ari=adjusted_rand_score(d['test_labels'],pred),
                    rank_rho=spearmanr(reference,imp).statistic,**metrics))
        pd.DataFrame(child_refits).to_csv(out/'child_clustering_stability.csv',index=False)

    return local, stable, fidelity_rows, child_refits
