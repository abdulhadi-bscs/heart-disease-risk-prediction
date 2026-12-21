"""Additional sensitivity analysis and an interactive evaluation export.
Run only after analysis.py. No threshold optimization or new model selection on test data.
"""
from pathlib import Path
import json
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve, roc_auc_score, average_precision_score, brier_score_loss
from analysis import load_data, NUM, CAT, SEED
ROOT=Path(__file__).resolve().parent

def make_models():
    constructors={
        'Majority baseline': lambda: DummyClassifier(strategy='prior'),
        'Logistic regression': lambda: LogisticRegression(max_iter=2000,random_state=SEED),
        'Random forest': lambda: RandomForestClassifier(n_estimators=400,min_samples_leaf=3,random_state=SEED,n_jobs=1),
        'RBF SVM': lambda: SVC(C=1,probability=True,random_state=SEED)}
    return {name:Pipeline([('preprocess',ColumnTransformer([
        ('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),
        ('category',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),CAT)])),
        ('model',create())]) for name,create in constructors.items()}

def main():
    X,y=load_data()
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
    payload={'models':{},'test_labels':yte.tolist(),'sensitivity_seeds':[42,7,19,73,101],
             'train_positive':int(ytr.sum()),'train_negative':int((1-ytr).sum()),
             'score_note':'Fixed held-out predictions for educational threshold exploration; no tuning against these labels.'}
    for name,pipe in make_models().items():
        folds=[]
        for seed in payload['sensitivity_seeds']:
            cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
            folds.append(cross_val_score(pipe,Xtr,ytr,cv=cv,scoring='roc_auc',n_jobs=1,error_score='raise').tolist())
        pipe.fit(Xtr,ytr)
        scores=pipe.predict_proba(Xte)[:,1]
        fpr,tpr,_=roc_curve(yte,scores)
        precision,recall,_=precision_recall_curve(yte,scores)
        fraction,mean=calibration_curve(yte,scores,n_bins=5,strategy='quantile')
        payload['models'][name]={'scores':scores.tolist(),'roc':list(zip(fpr.tolist(),tpr.tolist())),
            'pr':list(zip(recall.tolist(),precision.tolist())),
            'calibration':list(zip(mean.tolist(),fraction.tolist())),
            'auc':float(roc_auc_score(yte,scores)), 'ap':float(average_precision_score(yte,scores)),
            'brier':float(brier_score_loss(yte,scores)),
            'folds':folds,'sensitivity_mean':float(np.mean(folds)),'sensitivity_sd':float(np.std(folds,ddof=1))}
        if name=='Logistic regression':
            features=pipe.named_steps['preprocess'].get_feature_names_out()
            coefs=pipe.named_steps['model'].coef_[0]
            payload['coefficients']=[{'feature':str(f).split('__')[-1],'coefficient':float(c)} for f,c in sorted(zip(features,coefs),key=lambda pair:abs(pair[1]),reverse=True)]
        print(name,round(payload['models'][name]['sensitivity_mean'],4))
    (ROOT/'results/evaluation.json').write_text(json.dumps(payload,indent=2,allow_nan=False))
if __name__=='__main__': main()
