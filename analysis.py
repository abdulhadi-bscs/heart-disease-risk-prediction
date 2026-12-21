"""Reproducible retrospective classification study. Not a clinical tool."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score,
                             recall_score, precision_score, confusion_matrix, roc_curve,
                             average_precision_score, brier_score_loss)
ROOT = Path(__file__).resolve().parent
SEED = 42
NUM = ["age","trestbps","chol","thalach","oldpeak"]
CAT = ["sex","cp","fbs","restecg","exang","slope","ca","thal"]
COLS = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal","num"]

def load_data():
    raw = pd.read_csv(ROOT/"data/processed.cleveland.data", names=COLS, na_values="?")
    assert len(raw) == 303 and raw.num.notna().all() and raw.num.between(0,4).all()
    y = (raw.num > 0).astype(int).rename("disease")
    return raw.drop(columns="num"), y

def holm(p):
    p=np.asarray(p); order=np.argsort(p); adjusted=np.empty(len(p))
    adjusted[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return adjusted

def bootstrap_auc(y, scores, n=2000):
    rng=np.random.default_rng(SEED)
    y=np.asarray(y); scores=np.asarray(scores)
    classes=[np.flatnonzero(y==i) for i in (0,1)]
    vals=[]
    for _ in range(n):
        idx=np.concatenate([rng.choice(c,size=len(c),replace=True) for c in classes])
        vals.append(roc_auc_score(y[idx],scores[idx]))
    return np.quantile(vals,[.025,.975])

def main():
    out=ROOT/"results"; out.mkdir(exist_ok=True)
    X,y=load_data()
    # The held-out data are not used for inference, preprocessing fit, or model selection.
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
    train=Xtr.assign(disease=ytr)
    study=[]
    for col in NUM:
        a=train.loc[train.disease==0,col].dropna(); b=train.loc[train.disease==1,col].dropna()
        test=stats.ttest_ind(b,a,equal_var=False)
        ci=test.confidence_interval()
        study.append(dict(feature=col,mean_absent=a.mean(),mean_present=b.mean(),
                          difference=b.mean()-a.mean(),ci_low=ci.low,ci_high=ci.high,p_value=test.pvalue))
    infer=pd.DataFrame(study); infer["p_holm"]=holm(infer.p_value)
    infer.to_csv(out/"welch_tests.csv",index=False)
    cat_results=[]
    for col in CAT:
        table=pd.crosstab(train[col],train.disease)
        chi,p,dof,expected=stats.chi2_contingency(table,correction=False)
        cat_results.append(dict(feature=col,chi_square=chi,p_value=p,min_expected=expected.min(),
                            cramers_v=np.sqrt(chi/(table.to_numpy().sum()*min(table.shape[0]-1,table.shape[1]-1)))))
    cat_tests=pd.DataFrame(cat_results)
    cat_tests["p_holm"]=holm(cat_tests.p_value)
    cat_tests.to_csv(out/"categorical_tests.csv",index=False)
    train.groupby("disease")[NUM].agg(["count","mean","std","median"]).to_csv(out/"descriptive_statistics.csv")
    Xtr.isna().sum().rename("missing_train").to_csv(out/"missingness_train.csv")
    pre=lambda: ColumnTransformer([
        ("numeric",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUM),
        ("category",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                             ("encode",OneHotEncoder(handle_unknown="ignore"))]),CAT)])
    estimators={
      "Majority baseline":DummyClassifier(strategy="prior"),
      "Logistic regression":LogisticRegression(max_iter=2000,random_state=SEED),
      "Random forest":RandomForestClassifier(n_estimators=400,min_samples_leaf=3,random_state=SEED,n_jobs=1),
      "RBF SVM":SVC(C=1,probability=True,random_state=SEED)}
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    scoring={"auc":"roc_auc","accuracy":"accuracy","balanced_accuracy":"balanced_accuracy","f1":"f1"}
    cv_rows=[]; fitted={}
    for name,model in estimators.items():
        pipe=Pipeline([("preprocess",pre()),("model",model)])
        scores=cross_validate(pipe,Xtr,ytr,cv=cv,scoring=scoring,n_jobs=1,error_score="raise")
        cv_rows.append({"model":name,**{f"cv_{k}_mean":scores["test_"+k].mean() for k in scoring},
                                      **{f"cv_{k}_sd":scores["test_"+k].std(ddof=1) for k in scoring}})
        fitted[name]=pipe
    cvs=pd.DataFrame(cv_rows).sort_values("cv_auc_mean",ascending=False)
    cvs.to_csv(out/"cross_validation.csv",index=False)
    selected=cvs.iloc[0].model
    rows=[]; sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7,5))
    selected_cm=None
    for name,pipe in fitted.items():
        pipe.fit(Xtr,ytr); pred=pipe.predict(Xte); scores=pipe.predict_proba(Xte)[:,1]
        tn,fp,fn,tp=confusion_matrix(yte,pred,labels=[0,1]).ravel()
        low,high=bootstrap_auc(yte,scores)
        rows.append(dict(model=name,accuracy=accuracy_score(yte,pred),balanced_accuracy=balanced_accuracy_score(yte,pred),
                         precision=precision_score(yte,pred,zero_division=0),recall=recall_score(yte,pred),
                         specificity=tn/(tn+fp),f1=f1_score(yte,pred),roc_auc=roc_auc_score(yte,scores),
                         auc_ci_low=low,auc_ci_high=high,average_precision=average_precision_score(yte,scores),
                         brier=brier_score_loss(yte,scores),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp)))
        fpr,tpr,_=roc_curve(yte,scores); plt.plot(fpr,tpr,label=f"{name} ({roc_auc_score(yte,scores):.2f})")
        if name==selected: selected_cm=np.array([[tn,fp],[fn,tp]])
    perf=pd.DataFrame(rows); perf.to_csv(out/"holdout_metrics.csv",index=False)
    plt.plot([0,1],[0,1],"--",color="gray"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("Holdout ROC curves"); plt.legend(loc="lower right",fontsize=8); plt.tight_layout()
    plt.savefig(out/"roc_curves.png",dpi=160); plt.close()
    plt.figure(figsize=(5,4)); sns.heatmap(selected_cm,annot=True,fmt="d",cmap="Blues",cbar=False,
        xticklabels=["Absent","Present"],yticklabels=["Absent","Present"])
    plt.xlabel("Predicted"); plt.ylabel("Observed"); plt.title(f"Holdout: {selected}"); plt.tight_layout()
    plt.savefig(out/"confusion_matrix.png",dpi=160); plt.close()
    fig,axes=plt.subplots(2,3,figsize=(11,7))
    for col,ax in zip(NUM,axes.flat):
        sns.boxplot(data=train,x="disease",y=col,ax=ax,color="#7aa9c7"); ax.set_xlabel("Disease label")
    axes.flat[-1].axis("off"); fig.suptitle("Training-set numerical distributions"); fig.tight_layout()
    fig.savefig(out/"distributions.png",dpi=160); plt.close(fig)
    plt.figure(figsize=(7,5)); sns.heatmap(train[NUM+["disease"]].corr(method="spearman"),vmin=-1,vmax=1,
        cmap="vlag",annot=True,fmt=".2f"); plt.title("Training-set Spearman correlations"); plt.tight_layout()
    plt.savefig(out/"correlations.png",dpi=160); plt.close()
    fig,ax=plt.subplots(figsize=(7,4)); ax.barh(cvs.model,cvs.cv_auc_mean,xerr=cvs.cv_auc_sd,color="#377d9a")
    ax.set_xlim(0,1); ax.set_xlabel("Mean cross-validation ROC AUC (± fold SD)"); ax.invert_yaxis(); fig.tight_layout()
    fig.savefig(out/"cv_comparison.png",dpi=160); plt.close(fig)
    info={"records":len(X),"features":X.shape[1],"train":len(Xtr),"test":len(Xte),
          "positive_train":int(ytr.sum()),"positive_test":int(yte.sum()),"missing_cells":int(X.isna().sum().sum()),
          "selected_model":selected,"seed":SEED}
    (out/"study_summary.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2)); print(perf[["model","roc_auc","accuracy","f1"]].to_string(index=False))

if __name__=="__main__": main()
