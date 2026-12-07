"""Grouped development selection; previously inspected test cells are diagnostic only."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from battery_ml.data import load_cycles,eligible_cycles
from battery_ml.features import build_features
from battery_ml.history import history_features,quality_report,output_policy
from scripts.train_validated_models import estimators

def main():
    out=ROOT/'outputs/history';out.mkdir(exist_ok=True)
    full=load_cycles().sort_values(['battery_id','cycle']).reset_index(drop=True)
    quality_report(full).to_csv(out/'quality.csv',index=False)
    data=eligible_cycles(full).sort_values(['battery_id','cycle']).reset_index(drop=True)
    prior=json.loads((ROOT/'outputs/validated/evaluation.json').read_text())
    test=data.battery_id.isin(prior['split']['test'])
    dev=data[~test]
    results=[]; fitted={}
    folds=list(GroupKFold(5).split(dev,groups=dev.battery_id))
    fold_ids=[sorted(dev.iloc[b].battery_id.unique().tolist()) for _,b in folds]
    for variant,features in [('snapshot',build_features(data)),('history',history_features(data))]:
        for name,recipe in estimators().items():
            errors=[]
            for a,b in folds:
                trainidx=dev.index[a];valididx=dev.index[b]
                model=clone(recipe).fit(features.loc[trainidx],data.loc[trainidx,'rul'])
                p=output_policy(model.predict(features.loc[valididx]),data.loc[valididx])
                scores=pd.DataFrame({'battery':data.loc[valididx,'battery_id'].to_numpy(),'error':abs(p-data.loc[valididx,'rul'].to_numpy())})
                errors.extend(scores.groupby('battery').error.mean().tolist())
            model=clone(recipe).fit(features.loc[~test],data.loc[~test,'rul'])
            key=name+' / '+variant;fitted[key]=(model,variant)
            results.append(dict(model=key,grouped_macro_MAE=float(np.mean(errors)),battery_MAE_std=float(np.std(errors)),diagnostic_test_MAE=float(mean_absolute_error(data.loc[test,'rul'],output_policy(model.predict(features.loc[test]),data.loc[test])))))
    selected=min(results,key=lambda r:r['grouped_macro_MAE'])['model']
    rows=[]
    for key,(model,variant) in fitted.items():
        x=history_features(full) if variant=='history' else build_features(full)
        part=full[['battery_id','cycle','capacity','initial_capacity','rul','eol_observed']].copy()
        part['prediction']=output_policy(model.predict(x),part)  # same rule as validation and live API
        part['model']=key;part['diagnostic_holdout']=part.battery_id.isin(prior['split']['test']);rows.append(part)
    pd.concat(rows).to_csv(out/'playback.csv',index=False)
    manifest=dict(schema_version=4,seed=42,development_batteries=sorted(dev.battery_id.unique().tolist()),diagnostic_batteries=prior['split']['test'],source_sha256=__import__('hashlib').sha256((ROOT/'nasa_dataset/cleaned_dataset/metadata.csv').read_bytes()).hexdigest(),versions={m:__import__(m).__version__ for m in ['numpy','pandas','sklearn','xgboost']},selected=selected,results=results,validation_folds=fold_ids,hyperparameters={k:str(m) for k,m in estimators().items()},eol_rule='First discharge with capacity <= 80% of first valid discharge capacity; rows after EOL excluded from fitting; predictions clipped at 0 and set to 0 at/below 80%.',windows=[5,10,20],reproduce='python scripts/train_history_models.py (requires outputs/validated/evaluation.json from scripts/train_validated_models.py)',protocol='Five-fold battery-grouped selection on development batteries. Existing inspected test cells are diagnostic only. A fresh external holdout is still required.',features='Past-only windows of 5, 10 and 20 observations; no future trajectory normalization.')
    (out/'experiment.json').write_text(json.dumps(manifest,indent=2))
    joblib.dump(fitted,out/'models.joblib')
    print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__':main()
