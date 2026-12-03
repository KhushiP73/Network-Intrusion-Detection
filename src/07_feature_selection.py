from pathlib import Path
from time import perf_counter
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score,f1_score, confusion_matrix, balanced_accuracy_score, average_precision_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'
TABLE = ROOT / 'results/tables'
FIG = ROOT / 'results/figures'
MODELS = ROOT / 'models'

for folder in (TABLE, FIG, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
KS = (10, 20, 30)
RANK_SAMPLE = 30000
PERM_SAMPLE = 10000
CORR_THRESHOLD = .95

features = json.loads((DATA / 'feature_columns.json').read_text(encoding='utf-8'))

assert len(features) == len(set(features)) and len(features) >= max(KS)
assert not {f.lower() for f in features} & {'target','label','attack_type','source_file','feature_hash','flow id','source ip','destination ip','timestamp'}

train = pd.read_parquet(DATA / 'train.parquet', columns=features+['Target','Attack_Type']).reset_index(drop=True)
val = pd.read_parquet(DATA / 'validation.parquet', columns=features+['Target','Attack_Type']).reset_index(drop=True)

X = train[features].astype('float32') + np.float32(0)
V = val[features].astype('float32') + np.float32(0)
y = train.Target.to_numpy(); vy = val.Target.to_numpy()

assert set(y)==set(vy)=={0,1}
assert np.isfinite(X.to_numpy()).all() and np.isfinite(V.to_numpy()).all()
assert np.array_equal(y, (train.Attack_Type!='BENIGN').astype(int))
assert np.array_equal(vy, (val.Attack_Type!='BENIGN').astype(int))

def overlap(cols):
    th = pd.util.hash_pandas_object(X[cols], index=False)
    vh = pd.util.hash_pandas_object(V[cols], index=False)
    return vh.isin(th).to_numpy()

assert not overlap(features).any(), 'Correct full-feature overlap first.'
base = {name: clone(joblib.load(MODELS / file)) for name,file in [
    ('Decision Tree','decision_tree_tuned.joblib'),('Random Forest','random_forest_tuned.joblib')]}

for est in base.values():
    est.set_params(class_weight=None)
    
fit_idx, rank_idx = train_test_split(np.arange(len(X)), test_size=.25, stratify=y, random_state=SEED)

rng = np.random.default_rng(SEED)

mi_idx = rng.choice(fit_idx, size=min(RANK_SAMPLE,len(fit_idx)), replace=False)

perm_idx = rng.choice(rank_idx, size=min(PERM_SAMPLE,len(rank_idx)), replace=False)

ranker = clone(base['Random Forest']).fit(X.iloc[fit_idx],y[fit_idx])
mdi = pd.Series(ranker.feature_importances_,index=features)

discrete = np.array([X.iloc[mi_idx][c].nunique() <= 32 for c in features])
mi = pd.Series(mutual_info_classif(X.iloc[mi_idx],y[mi_idx],discrete_features=discrete,random_state=SEED),index=features)

perm = permutation_importance(ranker,X.iloc[perm_idx],y[perm_idx],scoring='f1',n_repeats=3,random_state=SEED,n_jobs=1)

pi = pd.Series(perm.importances_mean,index=features)
rankings = pd.DataFrame({'feature':features,'mdi':mdi.values,'mutual_information':mi.values,'permutation_f1_drop':pi.values,'permutation_std':perm.importances_std})

for c in ('mdi','mutual_information','permutation_f1_drop'):
    rankings[c+'_rank'] = rankings[c].rank(ascending=False,method='min').astype(int)

rankings.to_csv(TABLE/'feature_selection_rankings.csv',index=False)
sets={'Full':features}

for label,score in [('MDI',mdi),('MI',mi),('Permutation',pi)]:
    ordered=score.sort_values(ascending=False,kind='stable').index.tolist()
    for k in KS:
        sets[f'{label}_{k}']=ordered[:k]

corr=X.corr().abs(); kept=[]; removed=[]

for c in mdi.sort_values(ascending=False,kind='stable').index:
    redundant=next((a for a in kept if corr.loc[c,a]>=CORR_THRESHOLD),None)

    if redundant is None: kept.append(c)
    else: removed.append({'removed':c,'retained':redundant,'absolute_correlation':corr.loc[c,redundant]})

sets['Correlation']=kept
pd.DataFrame(removed,columns=['removed','retained','absolute_correlation']).to_csv(TABLE/'correlation_removed_features.csv',index=False)
(TABLE/'feature_subsets.json').write_text(json.dumps(sets,indent=2),encoding='utf-8')

masks={name:overlap(cols) for name,cols in sets.items()}
common=~np.logical_or.reduce(list(masks.values()))
assert common.any() and set(vy[common])=={0,1}, 'Common subset lacks both classes; report per-set exclusion instead.'
assert all(not mask[common].any() for mask in masks.values())
audit=pd.DataFrame([{'subset':name,'feature_count':len(sets[name]),'overlap_rows':int(mask.sum()),'overlap_percent':100*mask.mean(),'nonoverlap_rows':int((~mask).sum()),'common_rows':int(common.sum())} for name,mask in masks.items()])
audit.to_csv(TABLE/'feature_subset_overlap_audit.csv',index=False)
pop=pd.DataFrame({'attack_type':val.Attack_Type,'common':common})
pop.groupby('attack_type').common.agg(full_count='size',common_count='sum').assign(excluded_count=lambda d:d.full_count-d.common_count).to_csv(TABLE/'feature_common_support.csv')
print('\nOverlap audit:\n',audit.to_string(index=False),flush=True)
print('Common validation records:',common.sum(),'of',len(V),flush=True)