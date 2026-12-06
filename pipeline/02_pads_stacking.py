# =====================================================================================================
# NeuroSense · STACKED MODEL: smartwatch movement + 30-question non-motor questionnaire · ONE COLAB CELL
# -----------------------------------------------------------------------------------------------------
# Same idea and protocol as the official PADS project (Varghese et al. 2024, balanced accuracy 91.16% PD vs HC):
#   * nested cross-validation: 5 outer folds (scoring) x 5 inner folds (all choices), repeated 3 times
#   * a MOVEMENT model and a QUESTIONNAIRE model, combined by a META-CLASSIFIER that is trained only on
#     inner cross-validated predictions of the two (classifier stacking)
#   * results also on a GENDER-MATCHED, CLASS-BALANCED subset (their "stratified testing")
# Movement model = our 1,760 rich features (17_MaxPADS cache): ExtraTrees + XGBoost + logistic regression, averaged.
# Questionnaire model = logistic regression (C tuned by inner CV) on the 30 yes/no answers.
#
# RULES: participant-level folds · everything fitted inside training folds · test folds scored once ·
# reads earlier folders, writes NEW folder 22_Stacking_<timestamp>/ · research use only, not a diagnosis.
# Runtime: ~15-30 min on CPU (NS_REPEATS=1 for one nested 5-fold, like the paper, ~5-10 min).
# =====================================================================================================
import os, re, glob, json, datetime, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
try:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'): drive.mount('/content/drive')
except ImportError:
    pass
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
from sklearn.base import clone
import joblib
try:
    from xgboost import XGBClassifier; HAS_XGB = True
except ImportError:
    HAS_XGB = False

DRIVE = os.environ.get('NS_DRIVE', '/content/drive/MyDrive')
ROOT = f'{DRIVE}/NeuroSense_BIOCLITE_Validation'
SEED, REPEATS = 42, int(os.environ.get('NS_REPEATS', 3))
PAPER = {'PADS paper (Varghese 2024), balanced accuracy': 0.9116, 'MSF-CANet accuracy': 0.9239, 'MSF-CANet AUC': 0.9797}
OUT = f'{ROOT}/22_Stacking_{datetime.datetime.now():%Y%m%d_%H%M%S}'; os.makedirs(OUT, exist_ok=True)
def banner(t): print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100)
print('writes', OUT)

# =====================================================================================================
banner('STEP 1 · labels, movement features, questionnaire, sex')
# =====================================================================================================
lab = sorted(glob.glob(f'{DRIVE}/**/NeuroSense_Participant_Level_Dataset.csv', recursive=True))
if not lab: raise FileNotFoundError('NeuroSense_Participant_Level_Dataset.csv not found')
L = pd.read_csv(lab[0])
if 'target' not in L.columns: L['target'] = L['condition'].map({"Parkinson's": 1, 'Healthy': 0})
Y = L.set_index(L.participant.astype(int))['target'].astype(int)
feat = sorted(glob.glob(f'{ROOT}/17_MaxPADS_*/tables/participant_features_rich_v1.csv'))
if not feat: raise FileNotFoundError('Run NeuroSense_MAX_PADS_ONE_CELL.py first (it builds the movement feature table).')
XM = pd.read_csv(feat[-1], index_col=0); XM.index = XM.index.astype(int)

def to01(v):
    if isinstance(v, bool): return int(v)
    if isinstance(v, (int, float)) and not pd.isna(v): return int(v > 0)
    s = str(v).strip().lower()
    return 1 if s in ('true', 'yes', 'y', 'ja', '1') else 0 if s in ('false', 'no', 'n', 'nein', '0') else np.nan
def walk(o, found):
    if isinstance(o, dict):
        if 'answer' in o and ('link_id' in o or 'text' in o or 'question' in o):
            key = str(o.get('link_id', o.get('question', o.get('text'))))
            found[key] = (to01(o['answer']), str(o.get('text', o.get('question', key))))
        for v in o.values(): walk(v, found)
    elif isinstance(o, list):
        for v in o: walk(v, found)
def pid_of(j, f):
    for k in ('subject_id', 'id', 'participant'):
        if k in j and re.findall(r'\d+', str(j[k])): return int(re.findall(r'\d+', str(j[k]))[-1])
    return int(re.findall(r'\d+', os.path.basename(f))[-1])
QF = sorted(glob.glob(f'{DRIVE}/NeuroSense/raw_data/**/questionnaire/*.json', recursive=True))
if not QF: raise FileNotFoundError('PADS questionnaire files not found: expected MyDrive/NeuroSense/raw_data/**/questionnaire/*.json')
rows, QTEXT = {}, {}
for f in QF:
    try:
        j = json.load(open(f)); found = {}; walk(j, found)
        if found:
            rows[pid_of(j, f)] = {f'q_{k}': v[0] for k, v in found.items()}; QTEXT.update({f'q_{k}': v[1] for k, v in found.items()})
    except Exception:
        pass
if not rows:
    raise ValueError(f'could not read answers. First file keys: {list(json.load(open(QF[0])).keys())} -> check the format of one file')
XQ = pd.DataFrame.from_dict(rows, orient='index').sort_index(axis=1)
print(f'questionnaire: {len(XQ)} people x {XQ.shape[1]} questions (expected 30)')

SEX = {}
for f in glob.glob(f'{DRIVE}/NeuroSense/raw_data/**/patients/*.json', recursive=True):
    try:
        j = json.load(open(f)); SEX[pid_of(j, f)] = str(j.get('gender', j.get('sex', ''))).lower()
    except Exception:
        pass
IDS = np.array(sorted(set(Y.index) & set(XM.index) & set(XQ.index)))
y = Y.loc[IDS].to_numpy(); XM, XQ = XM.loc[IDS], XQ.loc[IDS]
print(f'people with all three: {len(IDS)} · PD {y.sum()} · healthy {(y == 0).sum()} · sex known for {sum(p in SEX for p in IDS)}')

# ---- gender-matched balanced subset (label-based sampling, used ONLY to choose which test people to also report on)
rng = np.random.default_rng(SEED); SUB = set()
hc = [p for p in IDS if Y[p] == 0]; SUB.update(hc)
for s in set(SEX.get(p, 'unknown') for p in hc):
    need = sum(SEX.get(p, 'unknown') == s for p in hc); pool = [p for p in IDS if Y[p] == 1 and SEX.get(p, 'unknown') == s]
    SUB.update(rng.choice(pool, min(need, len(pool)), replace=False).tolist())
print(f'gender-matched balanced subset: {len(SUB)} people ({sum(Y[p] for p in SUB)} PD, {sum(1 - Y[p] for p in SUB)} healthy)')

# =====================================================================================================
banner('STEP 2 · models')
# =====================================================================================================
def movement_model(seed):
    est = [('et', make_pipeline(SimpleImputer(strategy='median'),
                                ExtraTreesClassifier(600, max_features='sqrt', min_samples_leaf=2, class_weight='balanced_subsample',
                                                     n_jobs=-1, random_state=seed))),
           ('lr', make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), SelectKBest(f_classif, k=200),
                                LogisticRegression(C=0.05, class_weight='balanced', max_iter=5000)))]
    if HAS_XGB:
        est.append(('xgb', XGBClassifier(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.3,
                                         eval_metric='logloss', n_jobs=-1, random_state=seed, tree_method='hist')))
    return VotingClassifier(est, voting='soft')
def quest_model(seed):
    return make_pipeline(SimpleImputer(strategy='most_frequent'),
                         LogisticRegressionCV(Cs=[0.01, 0.03, 0.1, 0.3, 1, 3], cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                                              scoring='roc_auc', class_weight='balanced', max_iter=5000))
def bal_thr(yy, p):
    s = np.unique(p); cuts = np.r_[0.0, (s[:-1] + s[1:]) / 2, 1.0]
    ba = [(((p >= c) & (yy == 1)).sum() / max((yy == 1).sum(), 1) + ((p < c) & (yy == 0)).sum() / max((yy == 0).sum(), 1)) / 2 for c in cuts]
    b = np.flatnonzero(np.isclose(ba, max(ba))); return float(cuts[b[len(b) // 2]])
def mets(yy, p, thr):
    tn, fp, fn, tp = confusion_matrix(yy, (p >= thr).astype(int), labels=[0, 1]).ravel()
    se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {'AUC': roc_auc_score(yy, p) if len(set(yy)) == 2 else np.nan, 'balanced_acc': (se + sp) / 2,
            'accuracy': (tp + tn) / len(yy), 'sensitivity': se, 'specificity': sp}
def fit_stack(trM, trQ, ytr, seed):
    """inner CV -> out-of-fold predictions of both base models -> meta-classifier + threshold; then refit bases on all training rows"""
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    om = cross_val_predict(movement_model(seed), trM, ytr, cv=inner, method='predict_proba')[:, 1]
    oq = cross_val_predict(quest_model(seed), trQ, ytr, cv=inner, method='predict_proba')[:, 1]
    meta = LogisticRegression(class_weight='balanced', max_iter=5000).fit(np.c_[om, oq], ytr)
    pm = meta.predict_proba(np.c_[om, oq])[:, 1]
    return {'mov': movement_model(seed).fit(trM, ytr), 'quest': quest_model(seed).fit(trQ, ytr), 'meta': meta,
            'thr': {'movement': bal_thr(ytr, om), 'questionnaire': bal_thr(ytr, oq), 'stacked': bal_thr(ytr, pm)}}
def predict_stack(S, teM, teQ):
    pmv, pq = S['mov'].predict_proba(teM)[:, 1], S['quest'].predict_proba(teQ)[:, 1]
    return {'movement': pmv, 'questionnaire': pq, 'stacked': S['meta'].predict_proba(np.c_[pmv, pq])[:, 1]}

# =====================================================================================================
banner(f'STEP 3 · nested CV: 5 outer x 5 inner, {REPEATS} repeat(s)')
# =====================================================================================================
R, PRED = [], []
for r in range(REPEATS):
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(IDS, y)):
        S = fit_stack(XM.iloc[tr], XQ.iloc[tr], y[tr], SEED + r); P = predict_stack(S, XM.iloc[te], XQ.iloc[te])
        sub = np.isin(IDS[te], list(SUB))
        for name, p in P.items():
            R.append({'repeat': r + 1, 'fold': k + 1, 'model': name, 'test_set': 'full', **mets(y[te], p, S['thr'][name])})
            R.append({'repeat': r + 1, 'fold': k + 1, 'model': name, 'test_set': 'gender-matched balanced',
                      **mets(y[te][sub], p[sub], S['thr'][name])})
        PRED.append(pd.DataFrame({'repeat': r + 1, 'fold': k + 1, 'participant': IDS[te], 'y': y[te], 'in_subset': sub,
                                  **{f'p_{n}': v for n, v in P.items()}}))
        s_ = [x for x in R if x['repeat'] == r + 1 and x['fold'] == k + 1 and x['test_set'] == 'full']
        print(f'repeat {r + 1} fold {k + 1}: ' + ' · '.join(f'{x["model"]} AUC {x["AUC"]:.3f} bal.acc {x["balanced_acc"]:.3f}' for x in s_))
R = pd.DataFrame(R); PRED = pd.concat(PRED)
R.to_csv(f'{OUT}/outer_fold_results.csv', index=False); PRED.to_csv(f'{OUT}/outer_fold_predictions.csv', index=False)

# =====================================================================================================
banner('STEP 4 · RESULTS (mean ± SD over outer test folds)')
# =====================================================================================================
M = ['AUC', 'balanced_acc', 'accuracy', 'sensitivity', 'specificity']
SUMM = R.groupby(['test_set', 'model'])[M].agg(lambda s: f'{s.mean():.3f} ± {s.std():.3f}')
pd.set_option('display.width', 220); print(SUMM.to_string()); SUMM.to_csv(f'{OUT}/SUMMARY.csv')
print('\nPublished reference points:'); [print(f'  {k}: {v}') for k, v in PAPER.items()]
st = R[(R.model == 'stacked') & (R.test_set == 'full')]
print(f'\nOURS stacked (full test folds): balanced accuracy {st.balanced_acc.mean():.4f} · accuracy {st.accuracy.mean():.4f} · AUC {st.AUC.mean():.4f}')
print('VERDICT vs PADS paper balanced accuracy 91.16%:', 'BEATS IT' if st.balanced_acc.mean() > 0.9116 else 'does not beat it')
print('Note: same dataset and protocol type, our own folds and code. Report means over folds, never the best fold.')

fig, ax = plt.subplots(figsize=(7, 6))
for n, c in (('movement', '#7D879B'), ('questionnaire', '#18938F'), ('stacked', '#EE6352')):
    f_, t_, _ = roc_curve(PRED.y, PRED[f'p_{n}']); ax.plot(f_, t_, lw=2.5, color=c, label=f'{n}: AUC {roc_auc_score(PRED.y, PRED[f"p_{n}"]):.3f} (pooled)')
ax.plot([0, 1], [0, 1], 'k--', lw=1); ax.set_xlabel('1 - specificity'); ax.set_ylabel('sensitivity'); ax.legend()
ax.set_title('PADS PD vs healthy · nested CV outer test predictions'); plt.tight_layout(); plt.savefig(f'{OUT}/roc_stacking.png', dpi=200); plt.show()

# =====================================================================================================
banner('STEP 5 · final stacked model on ALL people (for the app) + which questions matter')
# =====================================================================================================
FINAL = fit_stack(XM, XQ, y, SEED)
lr = FINAL['quest'].named_steps['logisticregressioncv']
QW = pd.DataFrame({'question': [QTEXT.get(c, c) for c in XQ.columns], 'weight': lr.coef_[0],
                   'yes_PD_%': [XQ.loc[y == 1, c].mean() * 100 for c in XQ.columns],
                   'yes_healthy_%': [XQ.loc[y == 0, c].mean() * 100 for c in XQ.columns]}, index=XQ.columns).sort_values('weight', ascending=False)
print(QW.head(10).round(2).to_string()); QW.to_csv(f'{OUT}/questionnaire_weights.csv')
print('meta-classifier weights [movement, questionnaire]:', FINAL['meta'].coef_[0].round(3))
joblib.dump({'final': FINAL, 'movement_columns': list(XM.columns), 'question_columns': list(XQ.columns), 'question_text': QTEXT,
             'note': 'Research only. Not a diagnosis.'}, f'{OUT}/stacked_model.joblib')
json.dump({'summary': SUMM.reset_index().to_dict('records'), 'paper': PAPER, 'repeats': REPEATS, 'n': int(len(IDS))},
          open(f'{OUT}/model_card.json', 'w'), indent=1, default=str)
banner(f'DONE · screenshot STEP 4 · saved in {OUT}')
