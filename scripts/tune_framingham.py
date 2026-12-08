"""Framingham model benchmark: fold-local preprocessing; development-only selection."""
from pathlib import Path
import json, warnings, joblib
import numpy as np, pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, StratifiedKFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.svm import SVC
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"data/processed/framingham_clean.parquet"; R=ROOT/"reports"; M=ROOT/"models"; TARGET="TenYearCHD"; SEED=20261208
def feat(X):
 z=X.copy()
 if {"sysBP","diaBP"}<=set(z):
  z["pulse_pressure"]=z.sysBP-z.diaBP; z["mean_arterial_pressure"]=z.diaBP+z.pulse_pressure/3
 for a,b,n in [("age","sysBP","age_x_sysBP"),("age","currentSmoker","age_x_smoker"),("age","cigsPerDay","age_x_cigs"),("BMI","age","BMI_x_age"),("totChol","age","cholesterol_x_age")]:
  if {a,b}<=set(z): z[n]=z[a]*z[b]
 if {"cigsPerDay","currentSmoker"}<=set(z): z["cigs_per_day_active_smoker"]=z.cigsPerDay.fillna(0)*z.currentSmoker.fillna(0)
 return z.replace([np.inf,-np.inf],np.nan)
def met(y,p):
 p=np.clip(np.asarray(p),1e-7,1-1e-7)
 return {"brier":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,p,labels=[0,1])),"roc_auc":float(roc_auc_score(y,p)),"average_precision":float(average_precision_score(y,p))}
def make(est,sc="tree"):
 s=[("imputer",SimpleImputer(strategy="median",add_indicator=False))]
 if sc!="tree": s.append(("scale",sc))
 s.append(("model",est)); return Pipeline(s)
def main():
 warnings.filterwarnings("ignore",category=FutureWarning)
 if not DATA.exists(): raise FileNotFoundError(DATA)
 R.mkdir(exist_ok=True); M.mkdir(exist_ok=True); df=pd.read_parquet(DATA); y=df[TARGET].astype(int).to_numpy()
 raw=df.drop(columns=TARGET).select_dtypes(include="number").copy()
 dev,audit,yd,ya=train_test_split(raw,y,test_size=.2,stratify=y,random_state=42); eng=feat(dev)
 cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=2,random_state=SEED); oof_cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED+1); scoring={"neg_brier":"neg_brier_score","roc_auc":"roc_auc","average_precision":"average_precision"}
 rows=[]; p=cross_val_predict(DummyClassifier(strategy="prior"),dev,yd,cv=oof_cv,method="predict_proba",n_jobs=2)[:,1]; rows.append({"model":"prior_dummy","features":"raw","scaler":"none",**met(yd,p)})
 linear=[
 ("logistic_l2",LogisticRegression(max_iter=5000),{"model__C":loguniform(.001,100),"model__class_weight":[None,"balanced"]}),
 ("logistic_elasticnet",LogisticRegression(max_iter=6000,solver="saga",penalty="elasticnet"),{"model__C":loguniform(.001,100),"model__l1_ratio":uniform(.05,.9),"model__class_weight":[None,"balanced"]}),
 ("rbf_svm",SVC(probability=True,random_state=SEED),{"model__C":loguniform(.01,100),"model__gamma":["scale","auto"],"model__class_weight":[None,"balanced"]})]
 scales=[("standard",StandardScaler()),("robust",RobustScaler()),("minmax",MinMaxScaler()),("none","passthrough")]; worker=[]
 for fs,X in [("raw",dev),("engineered",eng)]:
  for name,est,params in linear:
   for sn,sc in scales:
    q=RandomizedSearchCV(make(est,sc),params,n_iter=6,scoring=scoring,refit="neg_brier",cv=cv,random_state=SEED,n_jobs=2,error_score="raise")
    q.fit(X,yd); p=cross_val_predict(q.best_estimator_,X,yd,cv=oof_cv,method="predict_proba",n_jobs=2)[:,1]
    rows.append({"model":name,"features":fs,"scaler":sn,"search_brier":float(-q.best_score_),"params":q.best_params_,**met(yd,p)})
    if fs=="raw" and name.startswith("logistic") and sn=="standard": worker.append((met(yd,p)["brier"],{"model":q.best_estimator_,"feature_names":raw.columns.tolist(),"target":TARGET,"selected_model":name+"_"+sn,"best_params":q.best_params_,"validation":"Repeated stratified 5-fold x 2 CV; development partition only."}))
 trees=[
 ("random_forest",RandomForestClassifier(n_estimators=300,n_jobs=1,random_state=SEED),{"model__max_depth":[None,4,6,8,12],"model__min_samples_leaf":randint(3,25),"model__max_features":["sqrt",.7],"model__class_weight":[None,"balanced","balanced_subsample"]}),
 ("extra_trees",ExtraTreesClassifier(n_estimators=300,n_jobs=1,random_state=SEED),{"model__max_depth":[None,4,6,8,12],"model__min_samples_leaf":randint(3,25),"model__max_features":["sqrt",.7],"model__class_weight":[None,"balanced"]}),
 ("hist_gradient_boosting",HistGradientBoostingClassifier(random_state=SEED),{"model__learning_rate":loguniform(.02,.2),"model__max_leaf_nodes":randint(5,25),"model__l2_regularization":loguniform(.001,30),"model__max_iter":randint(100,350)})]
 try:
  from lightgbm import LGBMClassifier
  trees.append(("lightgbm",LGBMClassifier(random_state=SEED,verbosity=-1,n_jobs=1),{"model__n_estimators":randint(100,450),"model__learning_rate":loguniform(.01,.15),"model__num_leaves":randint(5,25),"model__max_depth":[-1,3,5,7],"model__min_child_samples":randint(10,60),"model__class_weight":[None,"balanced"]}))
 except ImportError: pass
 try:
  from xgboost import XGBClassifier
  trees.append(("xgboost",XGBClassifier(random_state=SEED,eval_metric="logloss",n_jobs=1,tree_method="hist"),{"model__n_estimators":randint(100,400),"model__max_depth":randint(2,6),"model__learning_rate":loguniform(.01,.15),"model__min_child_weight":randint(1,10),"model__subsample":uniform(.65,.35),"model__colsample_bytree":uniform(.65,.35),"model__reg_lambda":loguniform(.5,30)}))
 except ImportError: pass
 for fs,X in [("raw",dev),("engineered",eng)]:
  for name,est,params in trees:
   q=RandomizedSearchCV(make(est),params,n_iter=6,scoring=scoring,refit="neg_brier",cv=cv,random_state=SEED,n_jobs=2,error_score="raise")
   q.fit(X,yd); p=cross_val_predict(q.best_estimator_,X,yd,cv=oof_cv,method="predict_proba",n_jobs=2)[:,1]
   rows.append({"model":name,"features":fs,"scaler":"not_required","search_brier":float(-q.best_score_),"params":q.best_params_,**met(yd,p)})
 t=pd.DataFrame(rows).sort_values(["brier","log_loss","roc_auc"],ascending=[True,True,False]); t.to_csv(R/"framingham_model_experiments.csv",index=False)
 report={"target":TARGET,"rows":len(df),"development_rows":len(dev),"previously_inspected_audit_rows":len(audit),"cv":"RepeatedStratifiedKFold 5x2; development only","engineered_features":["pulse pressure","mean arterial pressure","age x sysBP","age x smoking","age x cigarettes/day","BMI x age","total cholesterol x age","cigs/day x smoker"],"scalers":["standard","robust","minmax","none"],"ranking":json.loads(t.to_json(orient="records")),"limitations":["Previously inspected holdout not used for tuning and is not pristine.","Repeated-CV selection estimates may be optimistic.","No external or clinical validation; engineered features need Worker schema support before deployment."]}
 (R/"framingham_model_experiments.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
 if not worker: raise RuntimeError("No raw logistic candidate available")
 _,artifact=min(worker,key=lambda x:x[0]); artifact["selection_note"]="Best raw-input logistic candidate by repeated development CV Brier; research leaderboard separate."
 joblib.dump(artifact,M/"framingham_tuned_candidate.joblib",compress=3)
 print(json.dumps({"experiments":len(rows),"top_research":t.iloc[0][["model","features","scaler","brier","roc_auc"]].to_dict(),"worker_logistic_candidate":artifact["selected_model"],"live_model_modified":False},default=str,indent=2))
if __name__=="__main__": main()
