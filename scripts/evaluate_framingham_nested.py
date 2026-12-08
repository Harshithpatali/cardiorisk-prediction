"""Nested CV evaluation of Framingham models, thresholds, calibration and wavelet ablation.

Wavelets are exploratory only: this is cross-sectional tabular data, not a
per-patient time series. DWT is applied across standardized feature columns;
coefficients are not temporal frequencies and can depend on column order.
"""
from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
import pywt
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
    log_loss, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/processed/framingham_clean.parquet"
OUT=ROOT/"reports"
SEED=20261209
TARGET="TenYearCHD"

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self,X,y=None): return self
    def transform(self,X):
        z=pd.DataFrame(X).copy()
        if {"sysBP","diaBP"}<=set(z):
            z["pulse_pressure"]=z.sysBP-z.diaBP
            z["mean_arterial_pressure"]=z.diaBP+z.pulse_pressure/3
        for a,b,n in [("age","sysBP","age_x_sysBP"),("age","currentSmoker","age_x_smoker"),
                      ("age","cigsPerDay","age_x_cigs"),("BMI","age","BMI_x_age"),
                      ("totChol","age","cholesterol_x_age")]:
            if {a,b}<=set(z): z[n]=z[a]*z[b]
        if {"cigsPerDay","currentSmoker"}<=set(z):
            z["cigs_per_day_active_smoker"]=z.cigsPerDay.fillna(0)*z.currentSmoker.fillna(0)
        return z.replace([np.inf,-np.inf],np.nan).to_numpy(float)

class WaveletDenoiser(BaseEstimator, TransformerMixin):
    def __init__(self,wavelet="db2",level=2,threshold_scale=1.0):
        self.wavelet=wavelet; self.level=level; self.threshold_scale=threshold_scale
    def fit(self,X,y=None): return self
    def transform(self,X):
        arr=np.asarray(X,float); out=np.empty_like(arr); w=pywt.Wavelet(self.wavelet)
        for i,row in enumerate(arr):
            lev=min(self.level,pywt.dwt_max_level(len(row),w.dec_len))
            coeff=pywt.wavedec(row,w,mode="symmetric",level=lev)
            if len(coeff)>1:
                d=coeff[-1]; sigma=np.median(np.abs(d-np.median(d)))/0.6745 if len(d) else 0.
                thr=self.threshold_scale*sigma*np.sqrt(2*np.log(max(len(row),2)))
                coeff=[coeff[0]]+[pywt.threshold(c,thr,mode="soft") for c in coeff[1:]]
            out[i]=pywt.waverec(coeff,w,mode="symmetric")[:len(row)]
        return out

def pipeline(kind,wavelet):
    steps=[("features",FeatureEngineer()),("imputer",SimpleImputer(strategy="median")),
           ("scale",StandardScaler()),("wavelet",WaveletDenoiser() if wavelet else "passthrough")]
    if kind=="elasticnet": model=LogisticRegression(solver="saga",penalty="elasticnet",max_iter=12000,random_state=SEED)
    elif kind=="random_forest": model=RandomForestClassifier(n_estimators=220,n_jobs=1,random_state=SEED)
    elif kind=="hist_gradient_boosting": model=HistGradientBoostingClassifier(random_state=SEED)
    elif kind=="lightgbm":
        from lightgbm import LGBMClassifier
        model=LGBMClassifier(random_state=SEED,verbosity=-1,n_jobs=1)
    else: raise ValueError(kind)
    return Pipeline(steps+[("model",model)])

def space(kind):
    if kind=="elasticnet":
        return {"model__C":loguniform(.003,30),"model__l1_ratio":[.1,.3,.5,.7,.9],
                "model__class_weight":[None,"balanced"]}
    if kind=="random_forest":
        return {"model__max_depth":[None,4,6,9],"model__min_samples_leaf":randint(5,25),
                "model__max_features":["sqrt",.7],"model__class_weight":[None,"balanced"]}
    if kind=="hist_gradient_boosting":
        return {"model__learning_rate":[.03,.06,.1],"model__max_leaf_nodes":[7,11,17],
                "model__l2_regularization":[1.,5.,15.],"model__max_iter":[120,200]}
    return {"model__n_estimators":[120,220,320],"model__learning_rate":[.02,.05,.08],
            "model__num_leaves":[7,11,17],"model__min_child_samples":[15,25,40],
            "model__class_weight":[None,"balanced"]}

def metric(y,p,t=.5):
    y=np.asarray(y,int); p=np.clip(np.asarray(p,float),1e-7,1-1e-7); pred=(p>=t).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"roc_auc":float(roc_auc_score(y,p)),"pr_auc":float(average_precision_score(y,p)),
        "brier":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,p,labels=[0,1])),
        "threshold":float(t),"recall":float(tp/(tp+fn)) if tp+fn else None,
        "specificity":float(tn/(tn+fp)) if tn+fp else None,
        "precision":float(tp/(tp+fp)) if tp+fp else None,
        "npv":float(tn/(tn+fn)) if tn+fn else None,"f1":float(f1_score(y,pred,zero_division=0)),
        "tp":int(tp),"fp":int(fp),"tn":int(tn),"fn":int(fn)}

def threshold_for_recall(y,p,target=.80):
    grid=np.unique(np.r_[np.linspace(.02,.9,90),np.quantile(p,np.linspace(.02,.98,97))])
    vals=[metric(y,p,t) for t in grid]
    valid=[m for m in vals if m["recall"] is not None and m["recall"]>=target]
    return max(valid,key=lambda m:(m["specificity"],m["precision"] or 0)) if valid else max(
        vals,key=lambda m:m["recall"]+m["specificity"]-1)

def cal_stats(y,p):
    from sklearn.linear_model import LogisticRegression as LR
    p=np.clip(np.asarray(p),1e-7,1-1e-7); z=np.log(p/(1-p)).reshape(-1,1)
    lr=LR(C=1e6,max_iter=3000).fit(z,y)
    return {"calibration_intercept":float(lr.intercept_[0]),"calibration_slope":float(lr.coef_[0,0])}

def bootstrap(y,p,t,n=1000):
    rng=np.random.default_rng(SEED+99); vals={k:[] for k in ["roc_auc","pr_auc","brier","recall","specificity","precision","f1"]}
    for _ in range(n):
        ix=rng.integers(0,len(y),len(y))
        if len(np.unique(y[ix]))<2: continue
        m=metric(y[ix],p[ix],t)
        for k in vals: vals[k].append(m[k])
    return {k:{"lower_95":float(np.percentile(v,2.5)),"upper_95":float(np.percentile(v,97.5))}
            for k,v in vals.items()}

def main():
    warnings.filterwarnings("ignore",category=FutureWarning)
    if not DATA.exists(): raise FileNotFoundError(DATA)
    OUT.mkdir(parents=True,exist_ok=True)
    df=pd.read_parquet(DATA); y=df[TARGET].astype(int).to_numpy()
    X=df.drop(columns=TARGET).select_dtypes(include="number")
    outer=StratifiedKFold(5,shuffle=True,random_state=SEED)
    inner=StratifiedKFold(3,shuffle=True,random_state=SEED+1)
    kinds=["elasticnet","random_forest","hist_gradient_boosting"]
    try:
        import lightgbm
        kinds.append("lightgbm")
    except ImportError: pass
    variants=[(k,w) for k in kinds for w in [False,True]]
    oof={f"{k}|wavelet={w}":np.full(len(y),np.nan) for k,w in variants}
    cal_oof={f"{k}|{m}":np.full(len(y),np.nan) for k in kinds for m in ["uncalibrated","sigmoid","isotonic"]}
    fold_rows=[]; thresholds=[]
    for fold,(tr,te) in enumerate(outer.split(X,y),1):
        Xtr,Xte=X.iloc[tr],X.iloc[te]; ytr,yte=y[tr],y[te]
        for kind,wave in variants:
            name=f"{kind}|wavelet={wave}"
            search=RandomizedSearchCV(pipeline(kind,wave),space(kind),n_iter=4,scoring="neg_brier_score",
                refit=True,cv=inner,random_state=SEED+fold,n_jobs=2,error_score="raise")
            search.fit(Xtr,ytr); best=search.best_estimator_
            prob=best.predict_proba(Xte)[:,1]; oof[name][te]=prob
            # Threshold selection uses only the outer training fold.
            inner_prob=cross_val_predict(clone(best),Xtr,ytr,cv=inner,method="predict_proba",n_jobs=2)[:,1]
            th=threshold_for_recall(ytr,inner_prob,.80)
            fold_rows.append({"fold":fold,"candidate":name,"inner_best_brier":float(-search.best_score_),
                              **metric(yte,prob,th["threshold"])})
            thresholds.append({"fold":fold,"candidate":name,"threshold":th["threshold"]})
            if not wave:
                cal_oof[f"{kind}|uncalibrated"][te]=prob
                for method in ["sigmoid","isotonic"]:
                    calibrated=CalibratedClassifierCV(estimator=clone(best),method=method,cv=inner,ensemble=False)
                    calibrated.fit(Xtr,ytr)
                    cal_oof[f"{kind}|{method}"][te]=calibrated.predict_proba(Xte)[:,1]
    rows=[]
    for name,p in oof.items():
        if np.isnan(p).any(): raise RuntimeError("Incomplete nested OOF predictions: "+name)
        ths=[r["threshold"] for r in thresholds if r["candidate"]==name]
        t=float(np.median(ths))
        rows.append({"candidate":name,**metric(y,p,t),**cal_stats(y,p),"median_fold_threshold":t})
    summary=pd.DataFrame(rows).sort_values(["brier","roc_auc"],ascending=[True,False])
    summary.to_csv(OUT/"framingham_nested_candidate_summary.csv",index=False)
    calrows=[]
    for name,p in cal_oof.items():
        if np.isnan(p).any(): raise RuntimeError("Incomplete calibration predictions: "+name)
        calrows.append({"candidate":name,**metric(y,p,.5),**cal_stats(y,p)})
    cals=pd.DataFrame(calrows).sort_values("brier")
    cals.to_csv(OUT/"framingham_nested_calibration_comparison.csv",index=False)
    folds=pd.DataFrame(fold_rows); folds.to_csv(OUT/"framingham_nested_fold_metrics.csv",index=False)
    pd.DataFrame(thresholds).to_csv(OUT/"framingham_nested_threshold_selection.csv",index=False)
    non=summary[summary.candidate.str.contains("wavelet=False")].iloc[0]
    wav=summary[summary.candidate.str.contains("wavelet=True")].iloc[0]
    best=summary.iloc[0]; label=str(best.candidate); p=oof[label]; t=float(best.median_fold_threshold)
    base=float(y.mean()*(1-y.mean()))
    report={"dataset":"Framingham public tabular cohort","target":TARGET,"n":int(len(y)),
        "events":int(y.sum()),"prevalence":float(y.mean()),
        "validation":"5-fold outer stratified CV with 3-fold inner hyperparameter tuning. Outer folds are excluded from model fitting and threshold selection.",
        "threshold_policy":"Within each outer training fold, select the highest-specificity threshold meeting 80% inner OOF recall; if unattainable, maximize Youden J.",
        "best_candidate":label,"best_metrics":metric(y,p,t),"calibration":cal_stats(y,p),
        "bootstrap_95pct_ci":bootstrap(y,p,t),"prevalence_only_brier_baseline":base,
        "brier_beats_prevalence_baseline":bool(best.brier<base),
        "wavelet_ablation":{"best_without_wavelet":str(non.candidate),"brier_without_wavelet":float(non.brier),
            "best_with_wavelet":str(wav.candidate),"brier_with_wavelet":float(wav.brier),
            "delta_wavelet_minus_non_wavelet":float(wav.brier-non.brier),
            "caveat":"DWT soft-threshold denoising is applied across standardized feature columns. There are no per-patient repeated time measurements; coefficients are not temporal frequencies and results are an exploratory ablation sensitive to feature order."},
        "calibration_comparison":cals.to_dict(orient="records"),
        "limitations":["Historical holdout was inspected in prior iterations and is not independent validation.",
            "Bootstrap intervals on pooled outer-fold predictions do not replace external validation.",
            "Thresholds are research scenarios, not clinical cutoffs.","Research only; no live model or production R2 key changed."]}
    (OUT/"framingham_nested_evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    pd.DataFrame({"y_true":y,"probability":p}).to_csv(OUT/"framingham_nested_best_oof_predictions.csv",index=False)
    cal_frame=pd.DataFrame({"y_true":y})
    for name,prob in cal_oof.items(): cal_frame[name.replace("|","__")]=prob
    cal_frame.to_csv(OUT/"framingham_nested_calibration_oof_predictions.csv",index=False)
    print(json.dumps({"best_candidate":label,"metrics":report["best_metrics"],"calibration":report["calibration"],
        "bootstrap_95pct_ci":report["bootstrap_95pct_ci"],"prevalence_brier_baseline":base,
        "wavelet_ablation":report["wavelet_ablation"],"live_model_modified":False},indent=2))
if __name__=="__main__": main()
