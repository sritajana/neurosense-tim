# =====================================================================================
# NeuroSense — 80:20 HOLD-OUT cell (paste into ONE Colab cell; CPU; ~5–8 min)
# Train on 80% of people, test ONCE on the other 20% (stratified, seed 42).
# Models: watch only, questions only, watch + questions (stacked)
#   A) PD vs healthy (355 people → 71 test)   B) PD vs similar disorders (390 → 78 test)
# Everything (stacking weights, cut-off) is learned on the 80% only.
# Uses the feature caches made by earlier cells. New output folder; nothing overwritten.
# =====================================================================================
import os, re, glob, json, time, warnings, subprocess, sys
warnings.filterwarnings('ignore')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'xgboost'])
from google.colab import drive
if not os.path.exists('/content/drive/MyDrive'): drive.mount('/content/drive')
import numpy as np, pandas as pd
from xgboost import XGBClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import roc_auc_score, confusion_matrix

SEED = 42; np.random.seed(SEED)
DR = '/content/drive/MyDrive'; ROOT = f'{DR}/NeuroSense'; BASE = f'{DR}/NeuroSense_BIOCLITE_Validation'
OUT = f'{BASE}/26_Holdout8020_{time.strftime("%Y%m%d_%H%M%S")}'; os.makedirs(OUT, exist_ok=True)

def pid_of(v):
    s = re.sub(r'\D', '', str(v)); return int(s) if s else None
pat, qs = {}, {}
for f in glob.glob(ROOT + '/**/*.json', recursive=True):
    try: d = json.load(open(f))
    except Exception: continue
    if not isinstance(d, dict): continue
    if 'item' in d and isinstance(d['item'], list):
        pid = pid_of(d.get('subject_id', d.get('id', os.path.basename(f)))); ans = {}
        for it in d['item']:
            k = str(it.get('link_id', it.get('linkId', ''))).zfill(2); a = it.get('answer')
            if isinstance(a, list): a = a[0] if a else None
            if isinstance(a, dict): a = a.get('valueBoolean', a.get('value'))
            ans['q_' + k] = 1.0 if a in (True, 'true', 'True', 1, '1', 'yes', 'Yes') else (0.0 if a is not None else np.nan)
        if pid is not None: qs[pid] = ans
    elif 'condition' in d and 'questionnaire' not in str(d.get('resource_type', '')).lower():
        pid = pid_of(d.get('id', d.get('subject_id', os.path.basename(f))))
        if pid is not None: pat[pid] = d
P = pd.DataFrame([{'pid': k, 'condition': str(v.get('condition', ''))} for k, v in pat.items()]).set_index('pid')
def grp(c):
    c = c.strip().lower()
    if c.startswith('healthy'): return 'HC'
    if c in ("parkinson's", 'parkinsons', "parkinson's disease", 'parkinson disease', 'pd'): return 'PD'
    return 'DD'
P['group'] = P.condition.map(grp); Q = pd.DataFrame.from_dict(qs, orient='index').sort_index(axis=1)

def load_rich():
    d = pd.read_csv(sorted(glob.glob(BASE + '/*/tables/participant_features_rich_v1.csv'))[-1])
    idc = [c for c in d.columns if c.lower() in ('pid', 'participant', 'participant_id', 'subject', 'subject_id', 'id')]
    d = d.set_index(idc[0] if idc else d.columns[0]); d.index = [pid_of(i) for i in d.index]
    bad = [c for c in d.columns if any(k in c.lower() for k in ('label', 'target', 'diagnos', 'condition', 'group'))
           or c.lower() in ('y', 'pd', 'is_pd', 'age', 'gender', 'sex')]
    return d.drop(columns=bad, errors='ignore').select_dtypes(include=[np.number])
RICH = load_rich()
OWN = pd.read_csv(sorted(glob.glob(BASE + '/*/tables/upgrade_move_features_v1.csv'))[-1], index_col=0)

class Move:
    def fit(self, X, y):
        spw = (y == 0).sum() / max((y == 1).sum(), 1)
        self.m = [make_pipeline(SimpleImputer(strategy='median'), ExtraTreesClassifier(400, min_samples_leaf=2, class_weight='balanced', random_state=SEED, n_jobs=-1)),
                  make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=0.05, class_weight='balanced', max_iter=4000)),
                  XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.3, scale_pos_weight=spw, random_state=SEED, n_jobs=-1, eval_metric='logloss')]
        for m in self.m: m.fit(X, y)
        return self
    def predict_proba(self, X): p = np.mean([m.predict_proba(X)[:, 1] for m in self.m], 0); return np.c_[1 - p, p]
class QLR:
    def fit(self, X, y):
        self.m = make_pipeline(SimpleImputer(strategy='most_frequent'), LogisticRegressionCV(Cs=10, cv=5, class_weight='balanced', scoring='roc_auc', max_iter=5000)).fit(X, y); return self
    def predict_proba(self, X): return self.m.predict_proba(X)

def best_thr(y, p):
    best, bt = -1, .5
    for t in np.unique(np.round(p, 4)):
        yh = p >= t; b = ((yh & (y == 1)).sum() / max((y == 1).sum(), 1) + (~yh & (y == 0)).sum() / max((y == 0).sum(), 1)) / 2
        if b > best: best, bt = b, t
    return bt
def report(name, y, p, t, neg='Healthy'):
    yh = (p >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    se, sp = tp / (tp + fn), tn / (tn + fp)
    r = dict(model=name, TN=tn, FP=fp, FN=fn, TP=tp, AUC=roc_auc_score(y, p), Accuracy=(tp + tn) / len(y), Sensitivity=se, Specificity=sp,
             Balanced=(se + sp) / 2, Precision=tp / max(tp + fp, 1), F1=2 * tp / max(2 * tp + fp + fn, 1))
    print(f'\n  {name}\n                 said {neg[:8]:8s}  said PD\n    {neg[:10]:10s} ({tn+fp:3d})   {tn:5d}     {fp:5d}\n    PD         ({fn+tp:3d})   {fn:5d}     {tp:5d}')
    print(f'    AUC {r["AUC"]:.3f} | Accuracy {r["Accuracy"]:.1%} | Sens {se:.1%} | Spec {sp:.1%} | Balanced {r["Balanced"]:.1%} | Precision {r["Precision"]:.1%} | F1 {r["F1"]:.1%}')
    return r

def holdout(tag, ids, y, Xm, Xq, neg):
    tr, te = train_test_split(np.arange(len(y)), test_size=0.20, random_state=SEED, stratify=y)
    print(f'\n=========== {tag}: train {len(tr)} people, test {len(te)} people (PD {y[te].sum()}, {neg} {(y[te]==0).sum()}) ===========')
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED); Z, T, rows = {}, {}, []
    for b, (X, M) in {'Watch only': (Xm, Move), 'Questions only': (Xq, QLR)}.items():
        zin = np.zeros(len(tr))
        for a, c in inner.split(np.zeros(len(tr)), y[tr]):
            zin[c] = M().fit(X.iloc[tr[a]], y[tr[a]]).predict_proba(X.iloc[tr[c]])[:, 1]
        Z[b] = zin; T[b] = M().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        rows.append(report(b, y[te], T[b], best_thr(y[tr], zin), neg))
    A = np.column_stack([Z['Watch only'], Z['Questions only']]); B = np.column_stack([T['Watch only'], T['Questions only']])
    meta = LogisticRegression(class_weight='balanced', max_iter=2000)
    pin = cross_val_predict(meta, A, y[tr], cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method='predict_proba')[:, 1]
    pte = meta.fit(A, y[tr]).predict_proba(B)[:, 1]
    rows.append(report('COMBINED: watch + questions', y[te], pte, best_thr(y[tr], pin), neg))
    print(f'    stacking weights (watch, questions): {np.round(meta.coef_[0], 3)}')
    df = pd.DataFrame(rows); df.to_csv(f'{OUT}/{tag}_8020.csv', index=False)
    pd.DataFrame({'pid': np.array(ids)[te], 'true': y[te], 'p_combined': pte}).to_csv(f'{OUT}/{tag}_test_predictions.csv', index=False)
    return df

idsA = sorted(set(P.index[P.group.isin(['PD', 'HC'])]) & set(Q.index) & set(RICH.index))
yA = (P.loc[idsA, 'group'] == 'PD').astype(int).values
dA = holdout('A_PD_vs_Healthy', idsA, yA, RICH.loc[idsA].reset_index(drop=True), Q.loc[idsA].reset_index(drop=True), 'Healthy')
idsB = sorted(set(P.index[P.group.isin(['PD', 'DD'])]) & set(Q.index) & set(OWN.index))
yB = (P.loc[idsB, 'group'] == 'PD').astype(int).values
dB = holdout('B_PD_vs_Similar', idsB, yB, OWN.loc[idsB].reset_index(drop=True), Q.loc[idsB].reset_index(drop=True), 'Similar')
print('\n' + '=' * 70 + '\nSUMMARY (80:20 hold-out, tested once)\n' + '=' * 70)
for tag, d in (('PD vs healthy', dA), ('PD vs similar disorders', dB)):
    print(f'\n{tag}'); print(d[['model', 'TN', 'FP', 'FN', 'TP', 'AUC', 'Accuracy', 'Sensitivity', 'Specificity', 'Balanced', 'F1']].round(3).to_string(index=False))
print('\nSaved to', OUT, '\n→ Screenshot from "SUMMARY" down.')
