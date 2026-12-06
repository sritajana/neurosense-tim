# =====================================================================================
# NeuroSense — UPGRADE cell (paste the whole thing into ONE Colab cell, CPU is fine)
#   A) PD vs Healthy: CatBoost questionnaire + re-stacking  (target: beat 89.79% / 91.16%)
#   B) Age check: age-only baseline + results on an age-matched subset
#   C) PD vs similar disorders (DD)                          (target: beat 72.42%)
# Rules kept: nested CV, participant-level, nothing tuned on test folds, fixed seeds,
# new output folder (nothing overwritten). Runtime ~15–30 min.
# =====================================================================================
import os, re, glob, json, time, warnings, subprocess, sys
warnings.filterwarnings('ignore')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'catboost', 'xgboost'])
from google.colab import drive
if not os.path.exists('/content/drive/MyDrive'):
    drive.mount('/content/drive')

import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
from scipy.signal import butter, filtfilt, welch
from joblib import Parallel, delayed

SEED = 42; np.random.seed(SEED)
DR   = '/content/drive/MyDrive'
ROOT = f'{DR}/NeuroSense'
RAW  = f'{ROOT}/raw_data'
BASE = f'{DR}/NeuroSense_BIOCLITE_Validation'
OUT  = f'{BASE}/25_Upgrade_{time.strftime("%Y%m%d_%H%M%S")}'
os.makedirs(OUT + '/tables', exist_ok=True); os.makedirs(OUT + '/figures', exist_ok=True)
OUTER_SPLITS, REPEATS, INNER_SPLITS = 5, 3, 5
print('Output folder:', OUT)

# ------------------------------------------------------------------ 1. patients + questionnaire
def pid_of(v):
    s = re.sub(r'\D', '', str(v)); return int(s) if s else None

pat, qs = {}, {}
for f in glob.glob(ROOT + '/**/*.json', recursive=True):
    try: d = json.load(open(f))
    except Exception: continue
    if not isinstance(d, dict): continue
    rt = str(d.get('resource_type', '')).lower()
    if 'item' in d and isinstance(d['item'], list):
        pid = pid_of(d.get('subject_id', d.get('id', os.path.basename(f))))
        ans = {}
        for it in d['item']:
            k = str(it.get('link_id', it.get('linkId', ''))).zfill(2)
            a = it.get('answer')
            if isinstance(a, list): a = a[0] if a else None
            if isinstance(a, dict): a = a.get('valueBoolean', a.get('value'))
            ans['q_' + k] = (1.0 if a in (True, 'true', 'True', 1, '1', 'yes', 'Yes')
                             else (0.0 if a is not None else np.nan))
        if pid is not None: qs[pid] = ans
    elif 'condition' in d and 'questionnaire' not in rt:
        pid = pid_of(d.get('id', d.get('subject_id', os.path.basename(f))))
        if pid is not None: pat[pid] = d

assert pat, f'No patient JSONs (with "condition") found under {ROOT}'
assert qs,  f'No questionnaire JSONs (with "item") found under {ROOT}'
P = pd.DataFrame([{'pid': k, 'condition': str(v.get('condition', '')),
                   'age': pd.to_numeric(v.get('age'), errors='coerce'),
                   'gender': str(v.get('gender', ''))} for k, v in pat.items()]).set_index('pid')
def grp(c):
    c = c.strip().lower()
    if c.startswith('healthy'): return 'HC'
    if c in ("parkinson's", 'parkinsons', "parkinson's disease", 'parkinson disease', 'pd'): return 'PD'
    return 'DD'
P['group'] = P['condition'].map(grp)
Q = pd.DataFrame.from_dict(qs, orient='index').sort_index(axis=1)
print('\nConditions found:\n', P['condition'].value_counts().to_string())
print('\nGroups:', P['group'].value_counts().to_dict(), '| questionnaires:', len(Q))

# ------------------------------------------------------------------ 2. movement features
FILE_RE = re.compile(r'(\d{3})_(.+)_(Left|Right)Wrist\.txt$')
files = [f for f in glob.glob(RAW + '/**/movement/timeseries/*.txt', recursive=True) if FILE_RE.search(os.path.basename(f))]
file_pids = {int(FILE_RE.search(os.path.basename(f)).group(1)) for f in files}
print('Movement files:', len(files), '| people with files:', len(file_pids))

bb, aa = butter(4, [0.3 / 50, 20 / 50], btype='band')
NAMES = ['mean', 'std', 'rms', 'range', 'p95', 'domfreq', 'logpow', 'tremshare', 'specent', 'logjerk']
def f10(m, fs=100):
    if len(m) < 100: return [np.nan] * 10
    x = filtfilt(bb, aa, m)
    fr, pw = welch(x, fs=fs, nperseg=min(256, len(x))); tot = pw.sum() + 1e-12; p = pw / tot
    return [float(np.mean(m)), x.std(), np.sqrt(np.mean(x ** 2)), np.ptp(x), np.percentile(np.abs(x), 95),
            fr[np.argmax(pw)], np.log(tot), pw[(fr >= 3.5) & (fr <= 7.5)].sum() / tot,
            -(p * np.log(p + 1e-12)).sum() / np.log(len(p)), np.log(np.mean(np.abs(np.diff(x))) * fs + 1e-9)]
def one_file(f):
    pid, task, side = FILE_RE.search(os.path.basename(f)).groups()
    try: a = np.loadtxt(f, delimiter=',')
    except Exception:
        try: a = np.loadtxt(f)
        except Exception: return int(pid), {}
    if a.ndim != 2: return int(pid), {}
    c0 = 1 if a.shape[1] in (4, 7) else 0                      # skip a time column if present
    out = {}
    for sig, cols in (('acc', slice(c0, c0 + 3)), ('gyr', slice(c0 + 3, c0 + 6))):
        if a.shape[1] >= cols.stop:
            v = f10(np.linalg.norm(a[:, cols], axis=1))
            out.update({f'{task}_{side}_{sig}_{n}': val for n, val in zip(NAMES, v)})
    return int(pid), out

OWN_CACHE = sorted(glob.glob(BASE + '/*/tables/upgrade_move_features_v1.csv'))
if OWN_CACHE:
    MOVE_OWN = pd.read_csv(OWN_CACHE[-1], index_col=0); print('Loaded own movement cache:', OWN_CACHE[-1])
else:
    t0 = time.time()
    res = Parallel(n_jobs=8, prefer='threads')(delayed(one_file)(f) for f in files)
    rows = {}
    for pid, d in res: rows.setdefault(pid, {}).update(d)
    MOVE_OWN = pd.DataFrame.from_dict(rows, orient='index').sort_index()
    # left/right asymmetry
    for c in [c for c in MOVE_OWN.columns if '_Left_' in c]:
        r = c.replace('_Left_', '_Right_')
        if r in MOVE_OWN: MOVE_OWN[c.replace('_Left_', '_Asym_')] = (MOVE_OWN[c] - MOVE_OWN[r]).abs() / (MOVE_OWN[c].abs() + MOVE_OWN[r].abs() + 1e-9)
    MOVE_OWN.to_csv(OUT + '/tables/upgrade_move_features_v1.csv')
    print(f'Computed movement features {MOVE_OWN.shape} in {time.time()-t0:.0f}s')

def load_rich():
    fs = sorted(glob.glob(BASE + '/*/tables/participant_features_rich_v1.csv'))
    if not fs: return None
    d = pd.read_csv(fs[-1])
    idc = [c for c in d.columns if c.lower() in ('pid', 'participant', 'participant_id', 'subject', 'subject_id', 'id')]
    d = d.set_index(idc[0] if idc else d.columns[0])
    d.index = [pid_of(i) for i in d.index]
    bad = [c for c in d.columns if any(k in c.lower() for k in ('label', 'target', 'diagnos', 'condition', 'group'))
           or c.lower() in ('y', 'pd', 'is_pd', 'age', 'gender', 'sex')]
    d = d.drop(columns=bad, errors='ignore').select_dtypes(include=[np.number])
    print('Loaded rich movement cache:', fs[-1], d.shape); return d
MOVE_RICH = load_rich()

def leak_guard(X, y):
    """Drop any single column that nearly equals the label (would be leakage)."""
    bad = []
    for c in X.columns:
        v = X[c].values; ok = ~np.isnan(v)
        if ok.sum() > 20 and np.nanstd(v[ok]) > 0:
            try:
                if roc_auc_score(y[ok], v[ok]) in (0.0, 1.0) or abs(roc_auc_score(y[ok], v[ok]) - .5) > .49: bad.append(c)
            except Exception: pass
    if bad: print('  leak_guard dropped:', bad[:10])
    return X.drop(columns=bad)

# ------------------------------------------------------------------ 3. models
def m_move(y):
    spw = (y == 0).sum() / max((y == 1).sum(), 1)
    return {'et': make_pipeline(SimpleImputer(strategy='median'),
                                ExtraTreesClassifier(400, min_samples_leaf=2, max_features='sqrt', class_weight='balanced', random_state=SEED, n_jobs=-1)),
            'lr': make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                LogisticRegression(C=0.05, class_weight='balanced', max_iter=4000)),
            'xg': XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.3,
                                scale_pos_weight=spw, random_state=SEED, n_jobs=-1, eval_metric='logloss')}
class Move:                                    # soft vote of ET + LR + XGB
    def fit(self, X, y): self.m = m_move(y); [m.fit(X, y) for m in self.m.values()]; return self
    def predict_proba(self, X): p = np.mean([m.predict_proba(X)[:, 1] for m in self.m.values()], 0); return np.c_[1 - p, p]
class QLR:
    def fit(self, X, y):
        self.m = make_pipeline(SimpleImputer(strategy='most_frequent'),
                               LogisticRegressionCV(Cs=10, cv=5, class_weight='balanced', scoring='roc_auc', max_iter=5000)).fit(X, y); return self
    def predict_proba(self, X): return self.m.predict_proba(X)
class QCB:
    def fit(self, X, y):
        self.m = CatBoostClassifier(iterations=500, depth=4, learning_rate=0.05, l2_leaf_reg=5,
                                    auto_class_weights='Balanced', random_seed=SEED, verbose=0).fit(X, y); return self
    def predict_proba(self, X): return self.m.predict_proba(X)
class AgeLR:
    def fit(self, X, y): self.m = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(class_weight='balanced')).fit(X, y); return self
    def predict_proba(self, X): return self.m.predict_proba(X)

def best_thr(y, p):
    ts = np.unique(np.round(p, 4)); best, bt = -1, .5
    for t in ts:
        yh = p >= t; se = (yh & (y == 1)).sum() / max((y == 1).sum(), 1); sp = (~yh & (y == 0)).sum() / max((y == 0).sum(), 1)
        if (se + sp) / 2 > best: best, bt = (se + sp) / 2, t
    return bt
def mets(y, p, yh):
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return dict(auc=roc_auc_score(y, p), bal=(se + sp) / 2, sens=se, spec=sp, acc=(tp + tn) / len(y),
                prec=tp / max(tp + fp, 1), f1=2 * tp / max(2 * tp + fp + fn, 1))

def run(name, y, blocks, stacks):
    """blocks: {base_name: (DataFrame, model_class)}; stacks: {stack_name: [base names]}"""
    n = len(y); models = list(blocks) + list(stacks)
    fold_m = {m: [] for m in models}
    oof_p = {m: np.zeros((REPEATS, n)) for m in models}; oof_h = {m: np.zeros((REPEATS, n), int) for m in models}
    for r in range(REPEATS):
        outer = StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=SEED + r)
        for k, (tr, te) in enumerate(outer.split(np.zeros(n), y)):
            ytr = y[tr]; Zin, Zte = {}, {}
            inner = StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=SEED + 100 + r * 10 + k)
            for b, (X, M) in blocks.items():
                Xtr, Xte = X.iloc[tr], X.iloc[te]
                zin = np.zeros(len(tr))
                for itr, ite in inner.split(np.zeros(len(tr)), ytr):
                    zin[ite] = M().fit(Xtr.iloc[itr], ytr[itr]).predict_proba(Xtr.iloc[ite])[:, 1]
                Zin[b] = zin; Zte[b] = M().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
                t = best_thr(ytr, zin)
                oof_p[b][r, te] = Zte[b]; oof_h[b][r, te] = (Zte[b] >= t).astype(int)
                fold_m[b].append(mets(y[te], Zte[b], Zte[b] >= t))
            for s, parts in stacks.items():
                A = np.column_stack([Zin[b] for b in parts]); B = np.column_stack([Zte[b] for b in parts])
                meta = LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000)
                pin = cross_val_predict(meta, A, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method='predict_proba')[:, 1]
                t = best_thr(ytr, pin); pte = meta.fit(A, ytr).predict_proba(B)[:, 1]
                oof_p[s][r, te] = pte; oof_h[s][r, te] = (pte >= t).astype(int)
                fold_m[s].append(mets(y[te], pte, pte >= t))
            print(f'  [{name}] repeat {r+1}/{REPEATS} fold {k+1}/{OUTER_SPLITS} done', end='\r')
    print()
    rows = []
    for m in models:
        d = pd.DataFrame(fold_m[m]); row = {'model': m}
        for c in d.columns: row[c] = d[c].mean(); row[c + '_sd'] = d[c].std()
        cms = [confusion_matrix(y, oof_h[m][r], labels=[0, 1]).ravel() for r in range(REPEATS)]
        row['CM_repeat1 [TN,FP,FN,TP]'] = list(map(int, cms[0])); row['CM_mean [TN,FP,FN,TP]'] = list(np.round(np.mean(cms, 0), 1))
        rows.append(row)
    T = pd.DataFrame(rows); T.to_csv(f'{OUT}/tables/{name}_results.csv', index=False)
    return T, oof_p, oof_h

def show(T, cols=('auc', 'bal', 'sens', 'spec', 'acc', 'f1')):
    s = T[['model'] + [c for c in cols]].copy()
    for c in cols: s[c] = [f'{m:.3f} ± {sd:.3f}' for m, sd in zip(T[c], T[c + '_sd'])]
    print(s.to_string(index=False)); print(T[['model', 'CM_repeat1 [TN,FP,FN,TP]', 'CM_mean [TN,FP,FN,TP]']].to_string(index=False))

summary = {}
# ====================================================================== A) PD vs HEALTHY
print('\n==================== A) PD vs HEALTHY ====================')
MOVE_A = MOVE_RICH if MOVE_RICH is not None else MOVE_OWN
ids = sorted(set(P.index[P.group.isin(['PD', 'HC'])]) & set(Q.index) & set(MOVE_A.index))
yA = (P.loc[ids, 'group'] == 'PD').astype(int).values
XmA = leak_guard(MOVE_A.loc[ids].reset_index(drop=True), yA); XqA = Q.loc[ids].reset_index(drop=True)
print(f'n = {len(ids)} (PD {yA.sum()}, HC {(yA==0).sum()}) | movement features {XmA.shape[1]} | questions {XqA.shape[1]}')
TA, pA, hA = run('A_PD_vs_HC', yA,
                 {'movement': (XmA, Move), 'quest_LR': (XqA, QLR), 'quest_CatBoost': (XqA, QCB)},
                 {'stack_move+LR': ['movement', 'quest_LR'], 'stack_move+CatBoost': ['movement', 'quest_CatBoost'],
                  'STACK_ALL (primary)': ['movement', 'quest_LR', 'quest_CatBoost']})
show(TA)
summary['A'] = TA.set_index('model')[['auc', 'bal', 'bal_sd', 'sens', 'spec']].round(4).to_dict('index')

# ROC figure
plt.figure(figsize=(6, 6))
for m in ['movement', 'quest_LR', 'quest_CatBoost', 'STACK_ALL (primary)']:
    fpr, tpr, _ = roc_curve(yA, pA[m].mean(0)); plt.plot(fpr, tpr, label=f'{m} (AUC {roc_auc_score(yA, pA[m].mean(0)):.3f})')
plt.plot([0, 1], [0, 1], 'k--', lw=.8); plt.xlabel('1 - specificity'); plt.ylabel('sensitivity'); plt.title('PD vs healthy — nested CV'); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT + '/figures/A_roc.png', dpi=200); plt.close()

# ====================================================================== B) AGE CHECK
print('\n==================== B) AGE CHECK ====================')
ageA = P.loc[ids, 'age'].values.astype(float)
print(f'Mean age: PD {np.nanmean(ageA[yA==1]):.1f}  HC {np.nanmean(ageA[yA==0]):.1f}')
TB, pB, _ = run('B_age_only', yA, {'age_only': (pd.DataFrame({'age': ageA}), AgeLR)}, {})
print(f"Age-only model: AUC {TB.auc[0]:.3f}, balanced acc {TB.bal[0]:.3f}  (if this is close to our model, age is a problem)")
# age-matched subset: each healthy person matched to the nearest-age unused PD person (within 5 years)
rng = np.random.RandomState(SEED); hc = np.where(yA == 0)[0]; pd_idx = list(np.where(yA == 1)[0]); keep = []
for i in rng.permutation(hc):
    if np.isnan(ageA[i]) or not pd_idx: continue
    j = min(pd_idx, key=lambda j: abs(ageA[j] - ageA[i]) if not np.isnan(ageA[j]) else 1e9)
    if abs(ageA[j] - ageA[i]) <= 5: keep += [i, j]; pd_idx.remove(j)
keep = np.array(sorted(keep)); ys = yA[keep]
print(f'Age-matched subset: {len(keep)} people (PD {ys.sum()}, HC {(ys==0).sum()}), mean age PD {ageA[keep][ys==1].mean():.1f} vs HC {ageA[keep][ys==0].mean():.1f}')
agem = {}
for m in ['movement', 'quest_CatBoost', 'STACK_ALL (primary)']:
    auc = roc_auc_score(ys, pA[m].mean(0)[keep])
    bal = np.mean([mets(ys, pA[m][r][keep], hA[m][r][keep])['bal'] for r in range(REPEATS)])
    agem[m] = dict(auc=round(auc, 4), bal=round(bal, 4)); print(f'  {m:22s} age-matched AUC {auc:.3f}  bal acc {bal:.3f}')
summary['B'] = dict(age_only_auc=round(TB.auc[0], 4), age_only_bal=round(TB.bal[0], 4), age_matched_n=int(len(keep)), age_matched=agem)

# ====================================================================== C) PD vs DD
print('\n==================== C) PD vs SIMILAR DISORDERS (DD) ====================')
idsC = sorted(set(P.index[P.group.isin(['PD', 'DD'])]) & set(Q.index))
n_dd = (P.loc[idsC, 'group'] == 'DD').sum()
if n_dd < 20:
    print(f'Only {n_dd} DD people found — skipping C. (Download the full PADS release incl. "Other" conditions to run it.)')
else:
    have_move = [i for i in idsC if i in MOVE_OWN.index]
    dd_with_move = sum(P.loc[have_move, 'group'] == 'DD')
    blocks = {}
    if dd_with_move >= 20:
        idsC = have_move
        yC = (P.loc[idsC, 'group'] == 'PD').astype(int).values
        blocks['movement'] = (leak_guard(MOVE_OWN.loc[idsC].reset_index(drop=True), yC), Move)
    else:
        print(f'DD people have no movement files in raw_data ({dd_with_move}) → questionnaire-only for C.')
        yC = (P.loc[idsC, 'group'] == 'PD').astype(int).values
    XqC = Q.loc[idsC].reset_index(drop=True)
    blocks.update({'quest_LR': (XqC, QLR), 'quest_CatBoost': (XqC, QCB)})
    stacks = {'STACK_ALL (primary)': list(blocks)}
    print(f'n = {len(idsC)} (PD {yC.sum()}, DD {(yC==0).sum()}) | blocks: {list(blocks)}')
    TC, pC, _ = run('C_PD_vs_DD', yC, blocks, stacks); show(TC)
    summary['C'] = TC.set_index('model')[['auc', 'bal', 'bal_sd', 'sens', 'spec']].round(4).to_dict('index')

# ====================================================================== SUMMARY
json.dump(summary, open(OUT + '/SUMMARY.json', 'w'), indent=1, default=float)
print('\n' + '=' * 70 + '\nSUMMARY  (balanced accuracy, mean over 15 outer folds)\n' + '=' * 70)
A = summary['A']
def pc(x): return f'{100*x:.2f}%'
print(f"Questionnaire  LR {pc(A['quest_LR']['bal'])} | CatBoost {pc(A['quest_CatBoost']['bal'])}   (PADS paper 89.79%)")
print(f"Movement            {pc(A['movement']['bal'])}                            (PADS paper 78.99%)")
print(f"STACK_ALL (primary) {pc(A['STACK_ALL (primary)']['bal'])} ± {pc(A['STACK_ALL (primary)']['bal_sd'])}, AUC {A['STACK_ALL (primary)']['auc']:.3f}   (PADS paper 91.16%)")
print(f"Age only: AUC {summary['B']['age_only_auc']:.3f} | age-matched STACK_ALL: AUC {summary['B']['age_matched']['STACK_ALL (primary)']['auc']:.3f}, bal {pc(summary['B']['age_matched']['STACK_ALL (primary)']['bal'])}")
if 'C' in summary:
    print(f"PD vs DD STACK_ALL  {pc(summary['C']['STACK_ALL (primary)']['bal'])}   (PADS paper 72.42%)")
print('\nSaved to', OUT, '\n→ Screenshot everything from "SUMMARY" down.')
