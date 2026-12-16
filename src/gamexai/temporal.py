import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix, adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from .hierarchy import CONTINUOUS, DIRECTIONS, FEATURES, surrogate, class_shap, sample_ids, metrics, stage


def run(frame, out):
    from scipy.optimize import linear_sum_assignment
    from scipy.stats import spearmanr
    from .blocked import blocked as split_months
    from .hierarchy import metrics, stage
    months=(100*frame.year+frame.month).to_numpy()
    train_mask,test_mask,boundary=split_months(months)
    ti=np.flatnonzero(train_mask); vi=np.flatnonzero(test_mask)
    assert months[ti].max()<months[vi].min()
    raw=frame[CONTINUOUS].to_numpy(dtype=np.float32)
    wind=frame.wd.fillna('MISSING').to_numpy()
    assert np.isin(wind,DIRECTIONS).all()
    windhot=(wind[:,None]==np.array(DIRECTIONS)).astype(np.float32)
    def preprocess(ids):
        med=np.nanmedian(raw[ids],axis=0)
        assert np.isfinite(med).all()
        scaler=StandardScaler().fit(np.where(np.isnan(raw[ids]),med,raw[ids]))
        x=np.column_stack([scaler.transform(np.where(np.isnan(raw),med,raw)),windhot]).astype(np.float32)
        return x,med,scaler
    def align(ref,other,k):
        counts=np.zeros((k,k),dtype=np.int64)
        np.add.at(counts,(ref,other),1)
        old,new=linear_sum_assignment(-counts)
        out=np.empty(k,dtype=int);out[new]=old
        return out
    def fit_km(x,ids,k,seed,limit):
        return KMeans(n_clusters=k,n_init=3,max_iter=100,random_state=seed).fit(x[sample_ids(ids,limit,seed)])
    def grouping(attrs):
        return np.column_stack([attrs[:,:len(CONTINUOUS)],attrs[:,len(CONTINUOUS):].sum(1)])
    def rho(a,b):
        v=spearmanr(a,b).statistic
        return float(v) if np.isfinite(v) else None
    future=out/'future_artifacts';future.mkdir()
    x,med,scaler=preprocess(ti)
    parent=fit_km(x,ti,3,42,30000)
    pt=parent.predict(x[ti]);pv=parent.predict(x[vi])
    pm,pf=surrogate(x[ti],pt,x[vi],pv)
    pm.booster_.save_model(str(future/'parent_model.txt'))
    refs={}; refleaf_t=np.full(len(ti),-1);refleaf_v=np.full(len(vi),-1); offset=0
    future_fidelity=[dict(task='parent',**pf,confusion=confusion_matrix(pv,pm.predict(x[vi]),labels=range(3)).tolist(),
        by_class=classification_report(pv,pm.predict(x[vi]),labels=range(3),output_dict=True,zero_division=0))]
    future_residual=[]; parent_probes={}; additivity=[]
    import shap
    def check_additivity(model,xx,labels):
        ex=shap.TreeExplainer(model,feature_perturbation='tree_path_dependent',model_output='raw')
        vals=ex.shap_values(xx)
        if isinstance(vals,list): vals=np.stack(vals,axis=-1)
        vals=np.asarray(vals)
        attrs=vals[np.arange(len(xx)),:,labels]
        raw_margin=model.booster_.predict(xx,raw_score=True,num_threads=2)[np.arange(len(xx)),labels]
        err=float(np.max(np.abs(attrs.sum(1)+np.asarray(ex.expected_value)[labels]-raw_margin)))
        assert err<1e-5,err
        return attrs,err
    for g in range(3):
        tr=ti[pt==g]; ev=vi[pv==g]
        fit=sample_ids(tr,15000,42+g);sel=sample_ids(tr,1500,62+g)
        candidates=[]
        for k in (2,3,4):
            km=fit_km(x,fit,k,42+g,15000); labels=km.predict(x[sel])
            if 1<len(np.unique(labels))<len(labels): candidates.append((silhouette_score(x[sel],labels),k,km))
        score,k,cm=max(candidates,key=lambda z:(z[0],-z[1]))
        ct=cm.predict(x[tr]);cv=cm.predict(x[ev])
        sm,fid=surrogate(x[tr],ct,x[ev],cv)
        probe=sample_ids(ev,600,82+g); cl=cm.predict(x[probe])
        pa,pe=check_additivity(pm,x[probe],np.full(len(probe),g))
        ca,ce=check_additivity(sm,x[probe],cl)
        additivity.append(dict(parent=g,parent_error=pe,child_error=ce))
        same=sum(abs(pa[cl==j]).sum(0) for j in range(k))/len(probe)
        assert np.max(abs(abs(pa).mean(0)-same))<1e-10
        for name,pval,cval in zip(FEATURES,abs(pa).mean(0),abs(ca).mean(0)):
            future_residual.append(dict(parent=g,feature=name,parent_mean_abs=pval,child_mean_abs=cval,residual=pval-cval))
        parent_probes[g]=(probe,pa)
        refs[g]=dict(k=k,offset=offset,model=cm,probe=probe,probe_labels=cl,attrs=ca)
        refleaf_t[pt==g]=offset+ct;refleaf_v[pv==g]=offset+cv;offset+=k
        pred=sm.predict(x[ev])
        future_fidelity.append(dict(task=f'child_{g}',**fid,selected_k=k,train_n=len(tr),candidate_silhouette=[(float(s),kk) for s,kk,_ in candidates],
            child_test_sizes=np.bincount(cv,minlength=k).tolist(),confusion=confusion_matrix(cv,pred,labels=range(k)).tolist(),
            by_class=classification_report(cv,pred,labels=range(k),output_dict=True,zero_division=0)))
        sm.booster_.save_model(str(future/f'child_{g}_model.txt'))
        np.savez_compressed(future/f'child_{g}_reference.npz',train_rows=tr,test_rows=ev,train_labels=ct,test_labels=cv,
            centers=cm.cluster_centers_,probe_rows=probe,probe_labels=cl,parent_shap=pa,child_shap=ca)
    assert (refleaf_t>=0).all() and (refleaf_v>=0).all()
    np.savez_compressed(future/'reference.npz',train_rows=ti,test_rows=vi,parent_train=pt,parent_test=pv,leaf_train=refleaf_t,leaf_test=refleaf_v,
        medians=med,scaler_mean=scaler.mean_,scaler_scale=scaler.scale_,parent_centers=parent.cluster_centers_)
    (out/'future_fidelity.json').write_text(json.dumps(future_fidelity,indent=2,allow_nan=False))
    pd.DataFrame(future_residual).to_csv(out/'future_residuals.csv',index=False)
    pd.DataFrame(additivity).to_csv(out/'future_additivity.csv',index=False)
    joint=[];child_joint=[]
    unique=np.unique(months[ti])
    for seed in (43,44,45,46):
        rng=np.random.default_rng(seed)
        draw=rng.choice(unique,len(unique),replace=True)
        ids=np.concatenate([ti[months[ti]==mo] for mo in draw])
        xb,mb,sb=preprocess(ids)
        bp=fit_km(xb,ids,3,seed,30000)
        bt=bp.predict(xb[ti]);bv=bp.predict(xb[vi]); mp=align(pt,bt,3)
        bsm,bfid=surrogate(xb[ti],bt,xb[vi],bv)
        bl=np.full(len(vi),-1); parent_rank=[]
        for g,ref in refs.items():
            ng=int(np.flatnonzero(mp==g)[0]); k=ref['k']
            tr=ti[bt==ng];ev=vi[bv==ng]
            bootfit=ids[bp.predict(xb[ids])==ng]
            cm=fit_km(xb,bootfit,k,seed+g,15000)
            ctr=cm.predict(xb[tr]);cv=cm.predict(xb[ev])
            csm,cfid=surrogate(xb[tr],ctr,xb[ev],cv)
            # Align child IDs on common early parent members only.
            common=ti[(pt==g)&(bt==ng)]
            if len(common)==0: raise ValueError('no common early parent members')
            mc=align(ref['model'].predict(x[common]),cm.predict(xb[common]),k)
            bl[bv==ng]=ref['offset']+mc[cv]
            probe=ref['probe']; keep=bp.predict(xb[probe])==ng
            parent_attrs=class_shap(bsm,xb[probe],np.full(len(probe),ng))
            parent_rank.append(rho(abs(grouping(parent_probes[g][1])).mean(0),abs(grouping(parent_attrs)).mean(0)))
            rr=None
            if keep.any():
                inverse=np.argsort(mc)
                alt=class_shap(csm,xb[probe[keep]],inverse[ref['probe_labels'][keep]])
                rr=rho(abs(grouping(ref['attrs'][keep])).mean(0),abs(grouping(alt)).mean(0))
            child_joint.append(dict(seed=seed,parent=g,retained_probe_n=int(keep.sum()),probe_n=len(keep),aligned_rank_rho=rr,
                parent_rank_rho=parent_rank[-1],**cfid))
            csm.booster_.save_model(str(future/f'bootstrap_{seed}_child_{g}.txt'))
        assert (bl>=0).all()
        bsm.booster_.save_model(str(future/f'bootstrap_{seed}_parent.txt'))
        np.savez_compressed(future/f'bootstrap_{seed}.npz',month_draw=draw,parent_test=bv,parent_map=mp,
            aligned_leaf_test=bl,medians=mb,scaler_mean=sb.mean_,scaler_scale=sb.scale_)
        joint.append(dict(seed=seed,parent_ari=adjusted_rand_score(pv,bv),leaf_ari=adjusted_rand_score(refleaf_v,bl),
            aligned_leaf_agreement=float((refleaf_v==bl).mean()),parent_macro_f1=bfid['test_macro_f1']))
        print('Joint temporal bootstrap',seed,joint[-1],flush=True)
    pd.DataFrame(joint).to_csv(out/'joint_temporal_stability.csv',index=False)
    pd.DataFrame(child_joint).to_csv(out/'joint_child_attribution_stability.csv',index=False)
    # Station/month fidelity on later observations; stations represented in training are not external holdouts.
    pred=pm.predict(x[vi]); meta=frame.iloc[vi][['station','year','month']].copy()
    meta['correct']=pred==pv
    meta.groupby(['station','year','month']).correct.agg(['size','mean']).to_csv(out/'future_station_month_fidelity.csv')


    return dict(boundary=int(boundary), early_rows=len(ti), future_rows=len(vi), fidelity=future_fidelity, additivity=additivity, joint_stability=joint)
